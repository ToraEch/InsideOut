# SPDX-License-Identifier: GPL-3.0-or-later
# Imported from the original film tool scripts (scrubbed of story content).
"""NB strand groom from CC4 hair cards (close-up hair, H2).

Every card is a UV island; its UV v runs along the hair, u across. For each card we place strands at
spread-out u positions and sample K points from root to tip, binding each point to a triangle of the
card (vertex indices + barycentric weights). A GN modifier rebuilds the strand positions from the
EVALUATED card mesh every frame, so the groom follows the bones/spring rig exactly like the cards do.

    import nb_groom as G
    G.build(rig_name="HeroA", cards=("Hair_Base","Real_Hair","Bang","Bun"), brows="Female_Angled")
Shown only when rig["nb_lod"] == 2 (the cards hide then). Kit props on the rig:
    nb_hair_melanin (0..1), nb_hair_redness (0..1), nb_frizz (0..1), nb_flyaways (0..1)
"""
import bpy, bmesh, math
import numpy as np
from mathutils import Vector
import nb_lookdev as L

K = 16  # points per strand

def _islands(bm, skip_mats=()):
    bm.faces.ensure_lookup_table()
    uvl = bm.loops.layers.uv.active
    seen = set(); out = []
    for f in bm.faces:
        if f.index in seen or f.material_index in skip_mats:
            continue
        st = [f]; seen.add(f.index); comp = []
        while st:
            g = st.pop(); comp.append(g)
            for e in g.edges:
                for h in e.link_faces:
                    if h.index not in seen and h.material_index not in skip_mats:
                        # same island only if the shared edge has continuous UVs
                        seen.add(h.index); st.append(h)
        out.append(comp)
    return out, uvl

def _tri_data(faces, uvl):
    tv, tuv = [], []
    for f in faces:
        ls = f.loops
        for i in range(1, len(ls) - 1):
            tri = (ls[0], ls[i], ls[i + 1])
            tv.append([l.vert.index for l in tri]); tuv.append([l[uvl].uv[:] for l in tri])
    return np.array(tv, np.int32), np.array(tuv, np.float64)

def _locate(tuv, q):
    """For query uvs q (n,2) find the triangle + barycentric (inside or nearest)."""
    a, b, c = tuv[:, 0], tuv[:, 1], tuv[:, 2]
    v0 = b - a; v1 = c - a
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
    den = d00 * d11 - d01 * d01; den[np.abs(den) < 1e-14] = 1e-14
    v2 = q[:, None, :] - a[None]
    d20 = (v2 * v0[None]).sum(2); d21 = (v2 * v1[None]).sum(2)
    w1 = (d11[None] * d20 - d01[None] * d21) / den[None]; w2 = (d00[None] * d21 - d01[None] * d20) / den[None]
    w0 = 1 - w1 - w2
    outside = np.maximum(0, -np.minimum(np.minimum(w0, w1), w2))
    t = outside.argmin(1); r = np.arange(len(q))
    W = np.stack([w0[r, t], w1[r, t], w2[r, t]], 1)
    W = np.clip(W, 0, None); W /= W.sum(1, keepdims=True)
    return t, W

FLIPS = [0]
def bind(card_obj, head_center, per_cm=38.0, brows=False, seed=1):
    me = card_obj.data
    bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
    skip = tuple(i for i, s in enumerate(card_obj.material_slots) if s.material and ("Scalp" in s.material.name or "_Base_" in s.material.name))
    isl, uvl = _islands(bm, skip)
    co = np.array([v.co[:] for v in bm.verts])
    rng = np.random.default_rng(seed)
    I0, I1, I2, Wt, LIFT, FLY, SID, PAR = [], [], [], [], [], [], [], []
    J0, J1, J2, Wj, EXT = [], [], [], [], []
    sid = 0
    for faces in isl:
        if len(faces) < 2:
            continue
        tv, tuv = _tri_data(faces, uvl)
        uv_all = tuv.reshape(-1, 2)
        u0, u1 = uv_all[:, 0].min(), uv_all[:, 0].max(); v0, v1 = uv_all[:, 1].min(), uv_all[:, 1].max()
        if (v1 - v0) < 1e-4 or (u1 - u0) < 1e-4:
            continue
        # which v end is the root: the end closer to the head centre
        def endpos(vv):
            t, W = _locate(tuv, np.array([[(u0 + u1) / 2, vv]]))
            return (co[tv[t[0]]] * W[0][:, None]).sum(0)
        pa, pb = endpos(v0 + 0.02 * (v1 - v0)), endpos(v1 - 0.02 * (v1 - v0))
        root_low = np.linalg.norm(pa - head_center) < np.linalg.norm(pb - head_center)
        # v7: hanging locks (side hair by the ear) are often nearer the skull centre at their TIP, which
        # flipped them: roots at the bottom = the straight-cut edge. Hair hangs, so the higher end is the root
        # unless the card is nearly level (bun, crown).
        if not brows and abs(pa[2] - pb[2]) > 0.35 * np.linalg.norm(pa - pb):
            rl2 = pa[2] > pb[2]
            FLIPS[0] += int(rl2 != root_low); root_low = rl2
        clen = max(np.linalg.norm(pb - pa), 0.5)    # card length, cm
        # physical card width at mid length -> strand count
        tm, Wm = _locate(tuv, np.array([[u0 + 0.05 * (u1 - u0), (v0 + v1) / 2], [u1 - 0.05 * (u1 - u0), (v0 + v1) / 2]]))
        pm = [(co[tv[tm[i]]] * Wm[i][:, None]).sum(0) for i in range(2)]
        width = max(np.linalg.norm(pm[1] - pm[0]), 0.1)
        n = max(2, int(round(width * per_cm * (1.3 if brows else 1.0))))
        us = u0 + (np.arange(n) + rng.uniform(0.0, 1.0, n)) / n * (u1 - u0) * 0.98 + 0.01 * (u1 - u0)
        # v6: strands may grow up to 30% past the card tip (straight-cut card ends read as clumps)
        lens = (1.12 - 0.62 * rng.random(n) ** 1.4) if not brows else rng.uniform(0.55, 0.85, n)
        lift = rng.normal(0, 0.22, n) if not brows else np.abs(rng.normal(0, 0.004, n))
        fly = (rng.random(n) < (0.0 if brows else 0.03)).astype(np.float32)
        vst = rng.uniform(0.0, 0.45, n) if brows else np.zeros(n)
        ujit = rng.normal(0, 0.18, n) if brows else np.zeros(n)
        for k in range(n):
            tt = np.linspace(vst[k], vst[k] + lens[k] * (0.55 if brows else 1.0), K)
            ext = np.clip(tt - 0.985, 0, None) * clen; tt = np.minimum(tt, 0.985)
            if ext[-1] > 1.5:
                ext *= 1.5 / ext[-1]       # at most 1.5 cm past the card: longer straight runs read as streaks
            vv = (v0 + tt * (v1 - v0)) if root_low else (v1 - tt * (v1 - v0))
            uu = us[k] + ujit[k] * (u1 - u0) * np.linspace(0, 1, K)      # brows: hairs fan slightly
            q = np.stack([np.clip(uu, u0, u1), vv], 1)
            t, W = _locate(tuv, q)
            I0.append(tv[t, 0]); I1.append(tv[t, 1]); I2.append(tv[t, 2]); Wt.append(W)
            # second sample a little before the tip: gives the growth direction for the extension
            vb = (v0 + 0.9 * (v1 - v0)) if root_low else (v1 - 0.9 * (v1 - v0))
            tb, Wb = _locate(tuv, np.array([[np.clip(uu[-1], u0, u1), vb]]))
            J0.append(np.full(K, tv[tb[0], 0])); J1.append(np.full(K, tv[tb[0], 1])); J2.append(np.full(K, tv[tb[0], 2]))
            Wj.append(np.repeat(Wb, K, 0)); EXT.append(ext)
            LIFT.append(np.full(K, lift[k])); FLY.append(np.full(K, fly[k])); SID.append(np.full(K, sid)); PAR.append(np.linspace(0, 1, K))
            sid += 1
    bm.free()
    cat = lambda a: np.concatenate(a)
    return dict(i0=cat(I0), i1=cat(I1), i2=cat(I2), w=cat(Wt), lift=cat(LIFT), fly=cat(FLY), sid=cat(SID), par=cat(PAR), n=sid,
                j0=cat(J0), j1=cat(J1), j2=cat(J2), wj=cat(Wj), ext=cat(EXT))

def _curves_obj(name, rig, data):
    cv = bpy.data.hair_curves.get(name) or bpy.data.hair_curves.new(name)
    n = data["n"]
    if len(cv.curves) != n:
        cv.remove_curves() if hasattr(cv, "remove_curves") and len(cv.curves) else None
        cv.add_curves([K] * n)
    pos = np.zeros((n * K, 3), np.float32)
    cv.points.foreach_set("position", pos.ravel())
    def attr(nm, typ, vals):
        a = cv.attributes.get(nm) or cv.attributes.new(nm, typ, 'POINT')
        if typ == 'FLOAT_VECTOR':
            a.data.foreach_set("vector", vals.astype(np.float32).ravel())
        else:
            a.data.foreach_set("value", vals.astype(np.int32 if typ == 'INT' else np.float32))
    attr("nb_i0", 'INT', data["i0"]); attr("nb_i1", 'INT', data["i1"]); attr("nb_i2", 'INT', data["i2"])
    attr("nb_w", 'FLOAT_VECTOR', data["w"]); attr("nb_lift", 'FLOAT', data["lift"]); attr("nb_fly", 'FLOAT', data["fly"])
    attr("nb_par", 'FLOAT', data["par"]); attr("nb_sid", 'INT', data["sid"])
    if "ext" in data:
        attr("nb_j0", 'INT', data["j0"]); attr("nb_j1", 'INT', data["j1"]); attr("nb_j2", 'INT', data["j2"])
        attr("nb_wj", 'FLOAT_VECTOR', data["wj"]); attr("nb_ext", 'FLOAT', data["ext"])
    ob = bpy.data.objects.get(name) or bpy.data.objects.new(name, cv)
    coll = rig.users_collection[0]
    if ob.name not in coll.objects:
        coll.objects.link(ob)
    from mathutils import Matrix
    ob.parent = rig; ob.parent_type = 'OBJECT'; ob.matrix_parent_inverse = Matrix.Identity(4); ob.matrix_basis = Matrix.Identity(4)
    return ob

def _lin(hexs):
    c = [int(hexs[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)

def hair_mat(name, root="#5E2210", tip="#B4531F"):
    root, tip = _lin(root), _lin(tip)
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != 'OUTPUT_MATERIAL': nt.nodes.remove(n)
    h = nt.nodes.new('ShaderNodeBsdfHairPrincipled'); h.name = "Hair"
    if hasattr(h, "model"): h.model = 'HUANG'
    # direct colouring from the approved CC4 hair colours: dark root -> lighter end, per-strand variation
    h.parametrization = 'COLOR'
    info = nt.nodes.new('ShaderNodeHairInfo')
    ramp = nt.nodes.new('ShaderNodeValToRGB'); ramp.name = "RootTip"
    ramp.color_ramp.elements[0].color = (*root, 1); ramp.color_ramp.elements[1].color = (*tip, 1)
    ramp.color_ramp.elements[0].position = 0.0; ramp.color_ramp.elements[1].position = 0.75
    nt.links.new(info.outputs["Intercept"], ramp.inputs[0])
    hsv = nt.nodes.new('ShaderNodeHueSaturation')
    nt.links.new(ramp.outputs[0], hsv.inputs["Color"])
    var = nt.nodes.new('ShaderNodeMath'); var.operation = 'MULTIPLY_ADD'
    nt.links.new(info.outputs["Random"], var.inputs[0]); var.inputs[1].default_value = 0.35; var.inputs[2].default_value = 0.82
    nt.links.new(var.outputs[0], hsv.inputs["Value"])
    nt.links.new(hsv.outputs[0], h.inputs["Color"])
    h.inputs["Roughness"].default_value = 0.26
    if "Reflection" in h.inputs: h.inputs["Reflection"].default_value = 0.65
    if "Radial Roughness" in h.inputs: h.inputs["Radial Roughness"].default_value = 0.35
    if "Random Roughness" in h.inputs: h.inputs["Random Roughness"].default_value = 0.15
    nt.links.new(h.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m

def _fade_out(m, rig):
    nt = m.node_tree
    if nt.nodes.get("NB_CardFade"):
        return
    out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output)
    src = out.inputs["Surface"].links[0].from_socket
    tr = nt.nodes.new('ShaderNodeBsdfTransparent')
    mx = nt.nodes.new('ShaderNodeMixShader'); mx.name = "NB_CardFade"
    nt.links.new(src, mx.inputs[1]); nt.links.new(tr.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], out.inputs["Surface"])
    L.drive(nt, 'nodes["NB_CardFade"].inputs[0].default_value', rig, "nb_lod", L.SHOW_CLOSE)
    # shadows too: transparent everywhere means no card shadows either

def groom_group():
    ng = L._gn("NB_GroomFromCards"); b = L._B(ng)
    L.socket(ng, "Geometry", 'INPUT', 'NodeSocketGeometry'); L.socket(ng, "Geometry", 'OUTPUT', 'NodeSocketGeometry')
    L.socket(ng, "Cards", 'INPUT', 'NodeSocketObject')
    L.socket(ng, "Show", 'INPUT', 'NodeSocketBool', False)
    L.socket(ng, "Radius", 'INPUT', 'NodeSocketFloat', 0.0035)       # cm (35 micron radius, fine red hair)
    L.socket(ng, "Frizz", 'INPUT', 'NodeSocketFloat', 0.3)
    L.socket(ng, "Flyaways", 'INPUT', 'NodeSocketFloat', 0.5)
    L.socket(ng, "Spread", 'INPUT', 'NodeSocketFloat', 1.0)        # tip break-up of each card's clump (0 for brows)
    L.socket(ng, "Material", 'INPUT', 'NodeSocketMaterial')
    gi = b.n('NodeGroupInput'); go = b.n('NodeGroupOutput')
    oi = b.n('GeometryNodeObjectInfo', transform_space='RELATIVE'); b.link(gi.outputs["Cards"], oi.inputs["Object"])
    pos = b.n('GeometryNodeInputPosition').outputs[0]
    P = []
    for k in ("nb_i0", "nb_i1", "nb_i2"):
        s = b.n('GeometryNodeSampleIndex', data_type='FLOAT_VECTOR', domain='POINT')
        b.link(oi.outputs["Geometry"], s.inputs["Geometry"]); b.link(pos, s.inputs["Value"])
        b.link(b.named(k, 'INT'), s.inputs["Index"])
        P.append(s.outputs[0])
    w = b.named("nb_w", 'FLOAT_VECTOR'); ws = b.n('ShaderNodeSeparateXYZ'); b.link(w, ws.inputs[0])
    p = b.vmath('ADD', b.vmath('SCALE', P[0], None, ws.outputs[0]), b.vmath('SCALE', P[1], None, ws.outputs[1]))
    p = b.vmath('ADD', p, b.vmath('SCALE', P[2], None, ws.outputs[2]))
    nrm = b.vmath('NORMALIZE', b.vmath('CROSS_PRODUCT', b.vmath('SUBTRACT', P[1], P[0]), b.vmath('SUBTRACT', P[2], P[0])))
    par = b.named("nb_par")
    # v6: grow past the card tip along the card's own direction there (nb_ext cm, 0 on brows/old data)
    Q = []
    for k in ("nb_j0", "nb_j1", "nb_j2"):
        s = b.n('GeometryNodeSampleIndex', data_type='FLOAT_VECTOR', domain='POINT')
        b.link(oi.outputs["Geometry"], s.inputs["Geometry"]); b.link(pos, s.inputs["Value"])
        b.link(b.named(k, 'INT'), s.inputs["Index"])
        Q.append(s.outputs[0])
    wj = b.named("nb_wj", 'FLOAT_VECTOR'); wjs = b.n('ShaderNodeSeparateXYZ'); b.link(wj, wjs.inputs[0])
    q = b.vmath('ADD', b.vmath('SCALE', Q[0], None, wjs.outputs[0]), b.vmath('SCALE', Q[1], None, wjs.outputs[1]))
    q = b.vmath('ADD', q, b.vmath('SCALE', Q[2], None, wjs.outputs[2]))
    tipdir = b.vmath('NORMALIZE', b.vmath('SUBTRACT', p, q))
    p = b.vmath('ADD', p, b.vmath('SCALE', tipdir, None, b.named("nb_ext")))
    p = b.vmath('ADD', p, b.vmath('SCALE', nrm, None, b.named("nb_lift")))
    # frizz grows toward the tip; flyaway strands get a lot more
    noi = b.n('ShaderNodeTexNoise', noise_dimensions='3D'); b.link(p, noi.inputs["Vector"])
    noi.inputs["Scale"].default_value = 1.6; noi.inputs["Detail"].default_value = 3.0
    nz = b.vmath('SUBTRACT', noi.outputs["Color"], (0.5, 0.5, 0.5))
    amp = b.math('MULTIPLY', b.math('POWER', par, 1.6),
                 b.math('ADD', b.math('MULTIPLY', gi.outputs["Frizz"], 0.35), b.math('MULTIPLY', b.math('MULTIPLY', b.named("nb_fly"), gi.outputs["Flyaways"]), 2.5)))
    p = b.vmath('ADD', p, b.vmath('SCALE', nz, None, amp))
    # per-strand drift off the card plane (breaks the 'sheet' look): random per strand, grows to mid-length
    sidr = b.n('FunctionNodeRandomValue', data_type='FLOAT_VECTOR'); sidr.inputs[0].default_value = (-1, -1, -1); sidr.inputs[1].default_value = (1, 1, 1)
    b.link(b.named("nb_sid", 'INT'), sidr.inputs["ID"])
    # v4: strands spread most at the TIP (cards ended in straight-cut clumps), cm
    drift = b.math('ADD', b.math('MULTIPLY', b.math('SINE', b.math('MULTIPLY', par, 2.6)), 0.12), b.math('MULTIPLY', b.math('POWER', par, 2.0), 0.35))
    p = b.vmath('ADD', p, b.vmath('SCALE', sidr.outputs[0], None, b.math('MULTIPLY', drift, b.math('MULTIPLY', gi.outputs["Spread"], b.math('ADD', gi.outputs["Frizz"], 0.4)))))
    sp = b.n('GeometryNodeSetPosition'); b.link(gi.outputs["Geometry"], sp.inputs["Geometry"]); b.link(p, sp.inputs["Position"])
    typ = b.n('GeometryNodeCurveSplineType', spline_type='CATMULL_ROM'); b.link(sp.outputs[0], typ.inputs["Curve"])
    rad = b.n('GeometryNodeSetCurveRadius'); b.link(typ.outputs[0], rad.inputs["Curve"])
    b.link(b.math('MULTIPLY', b.math('SUBTRACT', 1.0, b.math('MULTIPLY', b.math('POWER', par, 2.5), 0.9)), gi.outputs["Radius"]), rad.inputs["Radius"])
    mat = b.n('GeometryNodeSetMaterial'); b.link(rad.outputs[0], mat.inputs["Geometry"]); b.link(gi.outputs["Material"], mat.inputs["Material"])
    sw = b.n('GeometryNodeSwitch', input_type='GEOMETRY'); b.link(gi.outputs["Show"], sw.inputs["Switch"]); b.link(mat.outputs[0], sw.inputs["True"])
    b.link(sw.outputs[0], go.inputs["Geometry"])
    return ng

def build(rig_name="HeroA", cards=("Hair_Base", "Real_Hair", "Bang", "Bun"), brows="Female_Angled",
          root="#5E2210", tip="#A5481B", brow_root="#552210", brow_tip="#9A4A22", per_cm=120.0, boost=None):
    boost = boost or {"Bun": 2.6, "Bang": 1.3}
    rig = bpy.data.objects[rig_name]; L.ensure_props(rig)
    for k, v in dict(nb_frizz=0.3, nb_flyaways=0.5).items():
        if k not in rig.keys(): rig[k] = v
    hc = Vector(rig.data.bones["CC_Base_Head"].head_local) + Vector((0, 0, 8.0))   # skull centre, cm
    ng = groom_group()
    mat = hair_mat(f"NB_Hair_{rig_name}", root, tip)
    brow_mat = hair_mat(f"NB_Brow_{rig_name}", brow_root, brow_tip)
    for m in (mat, brow_mat):
        pass
    rep = {}
    todo = [(c, False) for c in cards] + ([(brows, True)] if brows else [])
    for cname, is_brow in todo:
        co = bpy.data.objects.get(cname)
        if not co:
            continue
        data = bind(co, np.array(hc), per_cm=per_cm * boost.get(cname, 1.0), brows=is_brow, seed=hash(cname) % 1000)
        ob = _curves_obj(f"NB_Groom_{cname}", rig, data)
        md = ob.modifiers.get("NB") or ob.modifiers.new("NB", 'NODES'); md.node_group = ng
        ins = md.properties.inputs
        getattr(ins, L._ident(ng, "Cards")).value = co
        getattr(ins, L._ident(ng, "Material")).value = brow_mat if is_brow else mat
        getattr(ins, L._ident(ng, "Radius")).value = 0.0032 if is_brow else 0.0035
        if (brow_mat if is_brow else mat).name not in [m.name for m in ob.data.materials]:
            ob.data.materials.append(brow_mat if is_brow else mat)
        L.drive(ob, f'modifiers["NB"].properties.inputs.{L._ident(ng, "Show")}.value', rig, "nb_lod", L.SHOW_CLOSE)
        if is_brow:   # brows: groomed, no frizz or flyaways (2026-12-09: first pass looked frazzled)
            getattr(ins, L._ident(ng, "Frizz")).value = 0.0
            getattr(ins, L._ident(ng, "Flyaways")).value = 0.0
            getattr(ins, L._ident(ng, "Spread")).value = 0.0
        else:
            L.drive(ob, f'modifiers["NB"].properties.inputs.{L._ident(ng, "Frizz")}.value', rig, "nb_frizz")
            L.drive(ob, f'modifiers["NB"].properties.inputs.{L._ident(ng, "Flyaways")}.value', rig, "nb_flyaways")
        # the cards turn invisible in close-ups (they stay evaluated: the groom reads them); scalp stays
        for slot in co.material_slots:
            if slot.material and "Scalp" not in slot.material.name:
                _fade_out(slot.material, rig)
        rep[cname] = data["n"]; rep["flips"] = FLIPS[0]
    return rep

# ----------------------------------------------------------------- grown brows (v2)
def grow_brows(rig_name="HeroA", cards="Female_Angled", per_cm2=95.0, seed=11):
    """Brow hairs grown from the skin under the CC brow cards. Direction comes from the card's hair flow,
    hairs lie flat on the skin with a gentle arc; each point is bound to the nearest brow-card triangle
    (bary + signed offset) so they follow the brow bones exactly like the cards."""
    from mathutils.bvhtree import BVHTree
    rig = bpy.data.objects[rig_name]; body = L.body_of(rig); co_ob = bpy.data.objects[cards]
    rng = np.random.default_rng(seed)
    # brow card triangles (no Base layer) + per-triangle hair direction from the UV v gradient
    bm = bmesh.new(); bm.from_mesh(co_ob.data); bm.verts.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    uvl = bm.loops.layers.uv.active
    skip = {i for i, s in enumerate(co_ob.material_slots) if s.material and "_Base_" in s.material.name}
    tv, tuv = _tri_data([f for f in bm.faces if f.material_index not in skip], uvl)
    cco = np.array([v.co[:] for v in bm.verts]); bm.free()
    P = cco[tv]                                           # (T,3,3)
    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    du1, du2 = tuv[:, 1] - tuv[:, 0], tuv[:, 2] - tuv[:, 0]
    det = du1[:, 0] * du2[:, 1] - du2[:, 0] * du1[:, 1]; det[np.abs(det) < 1e-12] = 1e-12
    dPdv = (-du2[:, 0, None] * e1 + du1[:, 0, None] * e2) / det[:, None]
    dPdv /= np.linalg.norm(dPdv, axis=1, keepdims=True) + 1e-9
    cent = P.mean(1)
    # hairs point outward (away from the nose) and slightly up
    want = np.stack([np.sign(cent[:, 0]), np.zeros(len(cent)), np.full(len(cent), 0.5)], 1)
    dPdv *= np.sign((dPdv * want).sum(1))[:, None]
    card_bvh = BVHTree.FromPolygons([tuple(v) for v in cco.tolist()], [tuple(t) for t in tv.tolist()])
    # roots on the body skin under the cards
    me = body.data
    bco = np.array([v.co[:] for v in me.vertices])
    roots, norms = [], []
    for p in me.polygons:
        c = np.array(p.center[:])
        hit = card_bvh.find_nearest(Vector(c))
        if hit[0] is None or hit[3] > 0.25:
            continue
        vs = list(p.vertices)
        for i in range(1, len(vs) - 1):
            a, b, cc = bco[vs[0]], bco[vs[i]], bco[vs[i + 1]]
            area = np.linalg.norm(np.cross(b - a, cc - a)) / 2
            k = rng.poisson(area * per_cm2)
            r1, r2 = rng.random(k), rng.random(k); s = np.sqrt(r1)
            pts = (1 - s)[:, None] * a + (s * (1 - r2))[:, None] * b + (s * r2)[:, None] * cc
            # keep only roots actually under a card (brow shape)
            for q in pts:
                h = card_bvh.find_nearest(Vector(q))
                if h[0] is not None and h[3] < 0.10:   # v4: only roots well inside the brow shape
                    roots.append(q); norms.append(np.array(p.normal[:]))
    roots = np.array(roots); norms = np.array(norms)
    n = len(roots)
    # brow growth field (v3: hairs were fanning over the lids): u = 0 at the head of the brow (medial),
    # 1 at the tail. Head hairs stand up, body hairs run outward, tail hairs tip down; hairs above the brow's
    # centre line lean down and hairs below lean up, so the rows converge like a real brow.
    U = np.zeros(n); VN = np.zeros(n)
    for sgn in (-1, 1):
        m = np.sign(roots[:, 0]) == sgn
        if m.sum() < 10:
            continue
        ax = np.abs(roots[m, 0]); x0, x1 = np.percentile(ax, 1), np.percentile(ax, 99)
        U[m] = np.clip((ax - x0) / max(x1 - x0, 1e-6), 0, 1)
        cz = np.polyval(np.polyfit(ax, roots[m, 2], 2), ax)
        dz = roots[m, 2] - cz; hw = max(np.percentile(np.abs(dz), 90), 1e-3)
        VN[m] = np.clip(dz / hw, -1, 1)
    keep = U >= 0.03      # v5: the innermost roots splayed down toward the nose
    roots, norms, U, VN = roots[keep], norms[keep], U[keep], VN[keep]; n = len(roots)
    I0, I1, I2, W, LIFT, PAR, SID = [], [], [], [], [], [], []
    tri_of = {}
    for s_i in range(n):
        r, nn = roots[s_i], norms[s_i]
        h = card_bvh.find_nearest(Vector(r)); t = h[2]
        u, vn = U[s_i], VN[s_i]
        ox = np.interp(u, [0, 0.25, 0.6, 1], [0.25, 0.85, 1.0, 1.0])
        oz = np.interp(u, [0, 0.25, 0.6, 1], [1.0, 0.55, 0.12, -0.3]) - 0.3 * vn * min(1, u * 3)
        oz = max(oz, 0.35) if u < 0.3 else oz
        d = np.array([np.sign(r[0]) * ox, 0.0, oz])
        d = d - nn * d.dot(nn); d /= np.linalg.norm(d) + 1e-9
        ang = float(np.clip(rng.normal(0, 0.05), -0.12, 0.12))
        side = np.cross(nn, d); d = d * math.cos(ang) + side * math.sin(ang)
        ln = rng.uniform(0.3, 0.42) if u < 0.15 else rng.uniform(0.4, 0.62) if u < 0.8 else rng.uniform(0.32, 0.5)
        ts = np.linspace(0, 1, K)
        pts = r[None] + d[None] * (ln * ts)[:, None] + nn[None] * (0.012 + 0.045 * np.sin(np.pi * ts * 0.75))[:, None] * ln
        for j, q in enumerate(pts):
            hh = card_bvh.find_nearest(Vector(q)); ti = hh[2]
            a, b, cc = P[ti]
            # barycentric of the projection onto the card triangle + signed normal offset
            nrm = np.cross(b - a, cc - a); nrm /= np.linalg.norm(nrm) + 1e-12
            off = (q - a).dot(nrm); qp = q - nrm * off
            v0, v1, v2 = b - a, cc - a, qp - a
            d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
            den = d00 * d11 - d01 * d01 or 1e-12
            w1 = (d11 * d20 - d01 * d21) / den; w2 = (d00 * d21 - d01 * d20) / den
            I0.append(tv[ti, 0]); I1.append(tv[ti, 1]); I2.append(tv[ti, 2]); W.append((1 - w1 - w2, w1, w2))
            LIFT.append(off); PAR.append(ts[j]); SID.append(s_i)
    data = dict(i0=np.array(I0), i1=np.array(I1), i2=np.array(I2), w=np.array(W), lift=np.array(LIFT),
                fly=np.zeros(len(I0)), sid=np.array(SID), par=np.array(PAR), n=n)
    for nm in (f"NB_Groom_{cards}", f"NB_Brows_{rig_name}"):
        old = bpy.data.objects.get(nm)
        if old:
            bpy.data.objects.remove(old)
    old_m = bpy.data.materials.get(f"NB_Brow_{rig_name}")
    if old_m:      # colours changed in v3: rebuild the brow material
        bpy.data.materials.remove(old_m)
    ng = bpy.data.node_groups.get("NB_GroomFromCards") or groom_group()
    ob = _curves_obj(f"NB_Brows_{rig_name}", rig, data)
    md = ob.modifiers.get("NB") or ob.modifiers.new("NB", 'NODES'); md.node_group = ng
    ins = md.properties.inputs
    bm_ = hair_mat(f"NB_Brow_{rig_name}", "#552210", "#9A4A22")
    getattr(ins, L._ident(ng, "Cards")).value = co_ob
    getattr(ins, L._ident(ng, "Material")).value = bm_
    getattr(ins, L._ident(ng, "Radius")).value = 0.0030
    getattr(ins, L._ident(ng, "Frizz")).value = 0.0
    getattr(ins, L._ident(ng, "Flyaways")).value = 0.0
    getattr(ins, L._ident(ng, "Spread")).value = 0.0
    if bm_.name not in [m.name for m in ob.data.materials]:
        ob.data.materials.append(bm_)
    L.drive(ob, f'modifiers["NB"].properties.inputs.{L._ident(ng, "Show")}.value', rig, "nb_lod", L.SHOW_CLOSE)
    return n
