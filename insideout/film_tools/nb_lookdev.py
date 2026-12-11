# SPDX-License-Identifier: GPL-3.0-or-later
# Imported from the original film tool scripts (scrubbed of story content).
"""NB character lookdev kit.

Apply to any CC4 character imported with CC Blender Tools:
    import nb_lookdev as L
    L.apply(rig_name="HeroA")            # everything below
    rig["nb_lod"] = 2                       # 0 wide, 1 mid, 2 close-up

Controls (custom props on the rig object, all animatable, 0..1 unless noted):
    nb_lod (0/1/2), nb_wet, nb_sweat, nb_oil, nb_watery, nb_flush, nb_pale,
    nb_cold, nb_lip_moist, nb_tear_L, nb_tear_R (0 = no tear, 1 = drop at chin),
    nb_fuzz, nb_freckles, nb_pore (pore depth multiplier)

Pieces:
    zones()        per-vertex float attributes on the body (sweat/oil/rim/lip/fuzz/flush/tear)
    skin()         NB_SkinLayer group spliced between the CC skin group and its Principled BSDF
    eyes()         refractive cornea, wet tear line, watery controls
    tears()        tear path curves + drops
    sweat()        GN droplets on sweat zones
    fuzz()         GN vellus hair curves on the face (close-up LOD only)
Units: CC meshes are in cm inside a 0.01-scaled armature (world = metres). Front is -Y.
Headless-safe, no add-ons, numpy only.
"""
import bpy, math
import numpy as np
import re
from mathutils import Vector
from mathutils.bvhtree import BVHTree

PROPS = dict(nb_lod=1, nb_wet=0.0, nb_sweat=0.0, nb_oil=0.5, nb_watery=0.0, nb_flush=0.0,
             nb_pale=0.0, nb_cold=0.0, nb_lip_moist=0.35, nb_tear_L=0.0, nb_tear_R=0.0,
             nb_fuzz=1.0, nb_freckles=0.5, nb_pore=1.0,
             nb_realism=2)   # 2026-12-10: three looks. 0 Clean (stylised), 1 Realistic (game quality), 2 Photoreal (film)

# ----------------------------------------------------------------- helpers
def find(rig, startswith):
    for o in rig.children_recursive:
        if o.name.startswith(startswith):
            return o
    return None

def body_of(rig):
    return find(rig, "CC_Base_Body")

def ensure_props(rig):
    for k, v in PROPS.items():
        if k not in rig.keys():
            rig[k] = v
        ui = rig.id_properties_ui(k)
        if k in ("nb_lod", "nb_realism"):
            ui.update(min=0, max=2, soft_min=0, soft_max=2,
                      description="0 Clean / 1 Realistic / 2 Photoreal" if k == "nb_realism" else "0 wide / 1 mid / 2 close-up")
        else:
            ui.update(min=0.0, max=1.0 if k != "nb_pore" else 3.0)

def drive(id_owner, path, rig, prop, expr="v", index=-1):
    fc = id_owner.driver_add(path, index) if index >= 0 else id_owner.driver_add(path)
    d = fc.driver
    d.type = 'SCRIPTED'
    while d.variables:
        d.variables.remove(d.variables[0])
    v = d.variables.new(); v.name = "v"; v.type = 'SINGLE_PROP'
    v.targets[0].id_type = 'OBJECT'; v.targets[0].id = rig
    v.targets[0].data_path = f'["{prop}"]'
    if re.search(r"\br\b", expr):      # expression uses the realism toggle
        if "nb_realism" not in rig.keys():
            rig["nb_realism"] = 2
        r = d.variables.new(); r.name = "r"; r.type = 'SINGLE_PROP'
        r.targets[0].id_type = 'OBJECT'; r.targets[0].id = rig; r.targets[0].data_path = '["nb_realism"]'
    d.expression = expr
    return fc

# close-up photoreal extras exist only when nb_lod is close-up AND the realism toggle is past halfway
SHOW_CLOSE = "1 if v > 1.5 and r > 1.5 else 0"   # strand hair, fuzz strands, close subdiv: Photoreal only
REAL_SCALED = {"Fuzz", "Freckles", "Pore"}
REAL_EXPR = "v*(0.0 if r < 0.5 else 0.6 if r < 1.5 else 1.0)"   # Clean: none, Realistic: 60%, Photoreal: full

def socket(ng, name, io, stype, default=None, mn=None, mx=None):
    s = ng.interface.new_socket(name, in_out=io, socket_type=stype)
    if default is not None and hasattr(s, "default_value"):
        s.default_value = default
    if mn is not None and hasattr(s, "min_value"):
        s.min_value = mn
    if mx is not None and hasattr(s, "max_value"):
        s.max_value = mx
    return s

def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def gauss(x, s):
    return np.exp(-(x / s) ** 2)

# ----------------------------------------------------------------- zones
def _img_px(img):
    if img is None or img.size[0] == 0:
        return None
    a = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(img.size[1], img.size[0], 4)

def _sample(px, uv):
    h, w, _ = px.shape
    x = np.clip((uv[:, 0] % 1.0) * (w - 1), 0, w - 1).astype(int)
    y = np.clip((uv[:, 1] % 1.0) * (h - 1), 0, h - 1).astype(int)
    return px[y, x]

def _head_masks(body):
    """Per-vertex CC region masks from the head material images (None if images missing)."""
    head_mat = next((s.material for s in body.material_slots if s.material and s.material.name.startswith("Std_Skin_Head")), None)
    if head_mat is None:
        return None
    imgs = {}
    for n in head_mat.node_tree.nodes:
        if n.type == 'TEX_IMAGE' and n.image:
            for key in ("CFULC", "NMUIL", "ENMask", "MNAO"):
                if key in n.image.name:
                    imgs[key] = _img_px(n.image)
    if any(v is None for v in imgs.values()) or len(imgs) < 3:
        return None
    me = body.data
    head_idx = [i for i, s in enumerate(body.material_slots) if s.material == head_mat][0]
    nl = len(me.loops)
    uv = np.empty(nl * 2, np.float32); me.uv_layers[0].data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    lv = np.empty(nl, np.int32); me.loops.foreach_get("vertex_index", lv)
    pm = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("material_index", pm)
    ls = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_start", ls)
    lt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_total", lt)
    loop_mat = np.repeat(pm, lt)
    sel = loop_mat == head_idx
    nv = len(me.vertices)
    out = {}
    cnt = np.bincount(lv[sel], minlength=nv).astype(np.float32)
    for key, px in imgs.items():
        s = _sample(px, uv[sel])
        acc = np.zeros((nv, 4), np.float32)
        for c in range(4):
            acc[:, c] = np.bincount(lv[sel], weights=s[:, c], minlength=nv)
        out[key] = acc / np.maximum(cnt, 1)[:, None]
    out["is_head"] = cnt > 0
    return out

def _set_attr(me, name, vals):
    a = me.attributes.get(name)
    if a is None:
        a = me.attributes.new(name, 'FLOAT', 'POINT')
    a.data.foreach_set("value", vals.astype(np.float32))

def zones(rig):
    body = body_of(rig); eye = find(rig, "CC_Base_Eye")
    me = body.data; nv = len(me.vertices)
    co = np.empty(nv * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    x, y, z = co[:, 0], co[:, 1], co[:, 2]
    ec = np.empty(len(eye.data.vertices) * 3, np.float32); eye.data.vertices.foreach_get("co", ec); ec = ec.reshape(-1, 3)
    eL = ec[ec[:, 0] > 0].mean(0); eR = ec[ec[:, 0] < 0].mean(0)
    ez = (eL[2] + eR[2]) / 2; ey = (eL[1] + eR[1]) / 2; eyesep = eL[0] - eR[0]
    s = eyesep / 6.15                       # scale factor vs HeroA (6.15 cm between eyes)
    B = rig.data.bones
    neck_z = B["CC_Base_NeckTwist01"].head_local[2]
    head_z = B["CC_Base_Head"].head_local[2]
    front = smooth(-(y - ey), -3.5 * s, 0.5 * s)        # 1 at the face plane and forward
    M = _head_masks(body)
    if M is not None:
        cf, nm, en = M["CFULC"], M["NMUIL"], M["ENMask"]
        cheek, forehead, ulip, chin = cf[:, 0], cf[:, 1], cf[:, 2], cf[:, 3]
        nose, mouth, ulid, ilid = nm[:, 0], nm[:, 1], nm[:, 2], nm[:, 3]
        ear, neckm = en[:, 0], en[:, 1]
        is_head = M["is_head"].astype(np.float32)
        src = "CC masks"
    else:   # geometric fallback (no textures)
        forehead = gauss(z - (ez + 3.6 * s), 2.0 * s) * gauss(x, 5.0 * s) * front
        cheek = gauss(z - (ez - 2.8 * s), 1.8 * s) * gauss(np.abs(x) - 3.6 * s, 1.6 * s) * front
        nose = gauss(z - (ez - 2.6 * s), 2.0 * s) * gauss(x, 1.2 * s) * front
        mouth = gauss(z - (ez - 7.0 * s), 0.9 * s) * gauss(x, 2.6 * s) * front
        ulip = gauss(z - (ez - 5.6 * s), 0.6 * s) * gauss(x, 1.8 * s) * front
        chin = gauss(z - (ez - 9.5 * s), 1.4 * s) * gauss(x, 2.4 * s) * front
        ear = gauss(np.abs(x) - 7.3 * s, 0.9 * s) * gauss(z - ez, 3.0 * s)
        ulid = ilid = np.zeros(nv, np.float32)
        neckm = smooth(z, neck_z - 4 * s, neck_z) * (1 - smooth(z, head_z, head_z + 2 * s))
        is_head = (z > neck_z).astype(np.float32)
        src = "geometric"
    # distance to the eyeball surface -> eye rim
    bvh = BVHTree.FromPolygons([tuple(v) for v in ec.tolist()], [tuple(p.vertices) for p in eye.data.polygons])
    # only test vertices near the eyes
    d = np.full(nv, 99.0, np.float32)
    near = np.where((np.abs(z - ez) < 3 * s) & (np.abs(x) < 6 * s) & (y < ey + 2 * s))[0]
    for i in near:
        r = bvh.find_nearest(Vector(co[i]))
        if r[0] is not None:
            d[i] = r[3]
    rim = (1 - smooth(d, 0.08 * s, 0.45 * s)) * is_head
    # body zones (geometric, all characters)
    chin_z = ez - 11.0 * s
    neck_band = smooth(z, neck_z - 5 * s, neck_z - 1 * s) * (1 - smooth(z, chin_z - 1.5 * s, chin_z + 0.5 * s))
    chest = gauss(z - (neck_z - 12 * s), 5 * s) * gauss(x, 7 * s) * smooth(-(y - B["CC_Base_Spine02"].head_local[1]), 2 * s, 8 * s)
    uaL = Vector(B["CC_Base_L_Upperarm"].head_local); uaR = Vector(B["CC_Base_R_Upperarm"].head_local)
    pit = np.minimum(np.linalg.norm(co - np.array(uaL) + np.array([1.5, 0, 4]) * s, axis=1),
                     np.linalg.norm(co - np.array(uaR) - np.array([1.5, 0, -4]) * s, axis=1))
    underarm = 1 - smooth(pit, 3 * s, 7 * s)
    temples = gauss(z - (ez + 1.2 * s), 1.8 * s) * gauss(np.abs(x) - 6.0 * s, 1.3 * s) * is_head
    sweat = np.clip(forehead * 1.0 + temples * 0.9 + ulip * 0.9 + nose * 0.5 + chin * 0.3
                    + neck_band * 0.8 + chest * 0.7 + underarm * 1.0, 0, 1)
    oil = np.clip(forehead * 0.8 + nose * 1.0 + chin * 0.6 + ulip * 0.3, 0, 1)
    # lips: mouth mask minus the skin around (CC 'mouth' covers lips + a margin)
    lip = np.clip((mouth - 0.35) / 0.65, 0, 1) if M is not None else mouth
    fuzz = np.clip(cheek * 1.0 + chin * 0.9 + ulip * 0.9 + forehead * 0.6 + nose * 0.45 + ear * 0.6
                   + neckm * 0.5 + is_head * 0.35, 0, 1) * (1 - lip) * (1 - np.clip(ulid + ilid, 0, 1) * 0.8) * (1 - rim * 0.7)
    flush = np.clip(cheek * 1.0 + nose * 0.7 + ear * 0.6 + chin * 0.3 + forehead * 0.2 + neck_band * 0.25, 0, 1)
    cold = np.clip(lip * 1.0 + nose * 0.5 + ear * 0.6, 0, 1)
    for n, v in dict(nb_sweat_zone=sweat, nb_oil_zone=oil, nb_rim_zone=rim, nb_lip_zone=lip,
                     nb_fuzz_zone=fuzz, nb_flush_zone=flush, nb_cold_zone=cold, nb_nose_zone=nose).items():
        _set_attr(me, n, v)
    body.add_rest_position_attribute = True
    return src

# ----------------------------------------------------------------- tears (paths, trail attrs)
def tears(rig, length=6.5, step=0.15):
    body = body_of(rig); eye = find(rig, "CC_Base_Eye")
    me = body.data
    co = np.array([v.co[:] for v in me.vertices], np.float32)
    bvh = BVHTree.FromPolygons([tuple(v) for v in co.tolist()], [tuple(p.vertices) for p in me.polygons])
    ec = np.array([v.co[:] for v in eye.data.vertices], np.float32)
    coll = rig.users_collection[0]
    out = {}
    for side, sgn in (("L", 1), ("R", -1)):
        e = ec[ec[:, 0] * sgn > 0]
        c = e.mean(0); r = (e.max(0) - e.min(0)).max() / 2
        # start: lower lid, a little toward the nose, in front of the eye
        p = Vector((c[0] - sgn * 0.25 * r, c[1] - 0.9 * r, c[2] - 0.95 * r))
        hit = bvh.find_nearest(p); p = hit[0]
        pts = [p.copy()]
        g = Vector((0, 0, -1)); travelled = 0
        while travelled < length:
            loc, nrm, _, _ = bvh.find_nearest(p)
            t = g - nrm * g.dot(nrm)
            if t.length < 1e-4:
                break
            t.normalize()
            # cheeks push the stream slightly outward, like real tears
            t = (t + Vector((sgn * 0.12, 0, 0))).normalized()
            p = bvh.find_nearest(p + t * step)[0]
            p = p + bvh.find_nearest(p)[1] * 0.02
            pts.append(p.copy()); travelled += step
        P = np.array([q[:] for q in pts], np.float32)
        seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; tpar = seg / seg[-1]
        # trail attributes on the body: weight + path parameter of the nearest path point
        near = np.where(np.linalg.norm(co - P.mean(0), axis=1) < length)[0]
        dd = np.linalg.norm(co[near, None, :] - P[None, :, :], axis=2)
        j = dd.argmin(1); dist = dd[np.arange(len(near)), j]
        width = 0.22 + 0.16 * tpar[j]
        w = np.zeros(len(co), np.float32); tt = np.zeros(len(co), np.float32)
        w[near] = 1 - smooth(dist, width * 0.4, width * 1.6); tt[near] = tpar[j]
        _set_attr(me, f"nb_tear{side}", w); _set_attr(me, f"nb_tear{side}_t", tt)
        # path curve, bone-parented to the head so it follows the face
        name = f"NB_TearPath_{side}"
        cu = bpy.data.curves.get(name) or bpy.data.curves.new(name, 'CURVE')
        cu.splines.clear(); cu.dimensions = '3D'
        sp = cu.splines.new('POLY'); sp.points.add(len(P) - 1)
        for i, q in enumerate(P):
            sp.points[i].co = (*q, 1)
        ob = bpy.data.objects.get(name) or bpy.data.objects.new(name, cu)
        if ob.name not in coll.objects:
            coll.objects.link(ob)
        _bone_parent(ob, rig, "CC_Base_Head")
        ob.hide_render = True
        out[side] = ob
    return out

def _bone_parent(ob, rig, bone):
    ob.parent = rig; ob.parent_type = 'BONE'; ob.parent_bone = bone
    b = rig.data.bones[bone]
    # keep the object's coordinates = armature space at rest: inverse of the bone tail matrix
    from mathutils import Matrix
    tail = b.matrix_local.copy(); tail.translation = b.tail_local
    ob.matrix_parent_inverse = tail.inverted()
    ob.matrix_basis = Matrix.Identity(4)

# ----------------------------------------------------------------- materials
def _water_mat(name="NB_Water"):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != 'OUTPUT_MATERIAL': nt.nodes.remove(n)
    # v9: thin water film on skin. Real refraction through the tiny domes (no caustics, SSS underneath)
    # rendered as milky white discs, so: see-through body + fresnel mirror + a faint darker rim where
    # the bead's edge bends the view (what makes a bead read as a raised drop).
    tr = nt.nodes.new('ShaderNodeBsdfTransparent')
    gl = nt.nodes.new('ShaderNodeBsdfGlossy'); gl.inputs["Roughness"].default_value = 0.03
    fr = nt.nodes.new('ShaderNodeFresnel'); fr.inputs["IOR"].default_value = 1.333
    lw = nt.nodes.new('ShaderNodeLayerWeight'); lw.inputs["Blend"].default_value = 0.35
    tint = nt.nodes.new('ShaderNodeMix'); tint.data_type = 'RGBA'
    tint.inputs[6].default_value = (1, 1, 1, 1); tint.inputs[7].default_value = (0.55, 0.45, 0.42, 1)
    nt.links.new(lw.outputs["Facing"], tint.inputs[0]); nt.links.new(tint.outputs[2], tr.inputs["Color"])
    mx = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(fr.outputs[0], mx.inputs[0]); nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(gl.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m

def skin_group():
    ng = bpy.data.node_groups.get("NB_SkinLayer")
    if ng:
        return ng
    ng = bpy.data.node_groups.new("NB_SkinLayer", 'ShaderNodeTree')
    for n, t, dv in (("Base Color", 'NodeSocketColor', (0.8, 0.6, 0.5, 1)), ("Roughness", 'NodeSocketFloat', 0.5),
                     ("Normal", 'NodeSocketVector', None), ("Subsurface", 'NodeSocketFloat', 1.0),
                     ("Specular", 'NodeSocketFloat', 0.5)):
        socket(ng, n, 'INPUT', t, dv)
    for n, dv in (("LOD", 1.0), ("Wet", 0.0), ("Sweat", 0.0), ("Oil", 0.5), ("Watery", 0.0), ("Flush", 0.0),
                  ("Pale", 0.0), ("Cold", 0.0), ("Lip Moist", 0.35), ("Tear L", 0.0), ("Tear R", 0.0),
                  ("Fuzz", 1.0), ("Freckles", 0.0), ("Pore", 1.0), ("Pore Scale", 1.0), ("SSS Scale", 1.0), ("Detail", 1.0)):
        socket(ng, n, 'INPUT', 'NodeSocketFloat', dv)
    for n, t in (("Base Color", 'NodeSocketColor'), ("Roughness", 'NodeSocketFloat'), ("Normal", 'NodeSocketVector'),
                 ("Subsurface Weight", 'NodeSocketFloat'), ("Subsurface Radius", 'NodeSocketVector'), ("Subsurface Scale", 'NodeSocketFloat'),
                 ("Specular", 'NodeSocketFloat'), ("Coat Weight", 'NodeSocketFloat'), ("Coat Roughness", 'NodeSocketFloat'),
                 ("Coat Normal", 'NodeSocketVector'), ("Sheen Weight", 'NodeSocketFloat'), ("Sheen Roughness", 'NodeSocketFloat'),
                 ("Sheen Tint", 'NodeSocketColor'), ("Displacement", 'NodeSocketVector')):
        socket(ng, n, 'OUTPUT', t)
    N = ng.nodes; Lk = ng.links
    gi = N.new('NodeGroupInput'); go = N.new('NodeGroupOutput')
    X = [0]
    def node(t, **kw):
        n = N.new(t); X[0] += 1; n.location = (X[0] * 40, -X[0] * 25)
        for k, v in kw.items():
            setattr(n, k, v)
        return n
    def attr(name):
        a = node('ShaderNodeAttribute', attribute_type='GEOMETRY', attribute_name=name); return a.outputs["Fac"]
    def math_(op, a, b=None, clamp=False):
        n = node('ShaderNodeMath', operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b)):
            if v is None: continue
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: Lk.new(v, n.inputs[i])
        return n.outputs[0]
    def mixc(fac, a, b, blend='MIX'):
        n = node('ShaderNodeMix', data_type='RGBA', blend_type=blend, clamp_result=True)
        for sock, v in ((n.inputs[0], fac), (n.inputs[6], a), (n.inputs[7], b)):
            if isinstance(v, (int, float)): sock.default_value = v
            elif isinstance(v, tuple): sock.default_value = v
            else: Lk.new(v, sock)
        return n.outputs[2]
    def mixf(fac, a, b):
        n = node('ShaderNodeMix', data_type='FLOAT', clamp_factor=True)
        for sock, v in ((n.inputs[0], fac), (n.inputs[2], a), (n.inputs[3], b)):
            if isinstance(v, (int, float)): sock.default_value = v
            else: Lk.new(v, sock)
        return n.outputs[0]
    I = gi.outputs
    # realism: "Detail" fades the CC normal map toward the smooth surface normal (Clean look)
    geo = node('ShaderNodeNewGeometry')
    nmix = node('ShaderNodeMix', data_type='VECTOR', clamp_factor=True)
    Lk.new(I["Detail"], nmix.inputs[0]); Lk.new(geo.outputs["Normal"], nmix.inputs[4]); Lk.new(I["Normal"], nmix.inputs[5])
    NRM = node('ShaderNodeVectorMath', operation='NORMALIZE'); Lk.new(nmix.outputs[1], NRM.inputs[0]); NRM = NRM.outputs[0]
    sweat_z, oil_z, rim_z, lip_z = attr("nb_sweat_zone"), attr("nb_oil_zone"), attr("nb_rim_zone"), attr("nb_lip_zone")
    fuzz_z, flush_z, cold_z, nose_z = attr("nb_fuzz_zone"), attr("nb_flush_zone"), attr("nb_cold_zone"), attr("nb_nose_zone")
    # tear trails: wet where the drop has already passed (t < progress)
    def trail(side):
        w = attr(f"nb_tear{side}"); t = attr(f"nb_tear{side}_t")
        passed = math_('SUBTRACT', I[f"Tear {side}"], t); passed = math_('MULTIPLY', passed, 25.0, clamp=True)
        on = math_('GREATER_THAN', I[f"Tear {side}"], 0.001)
        return math_('MULTIPLY', math_('MULTIPLY', w, passed), on)
    tears_w = math_('MAXIMUM', trail("L"), trail("R"))
    # ---- wetness mask
    wet = math_('ADD', I["Wet"], math_('MULTIPLY', I["Sweat"], sweat_z))
    wet = math_('ADD', wet, math_('MULTIPLY', math_('MULTIPLY', I["Watery"], rim_z), 0.6))
    wet = math_('ADD', wet, math_('MULTIPLY', I["Lip Moist"], lip_z))
    wet = math_('MAXIMUM', wet, math_('MULTIPLY', tears_w, 0.9))
    wet = math_('MINIMUM', wet, 1.0)
    # ---- pores + fine lines (rest-position space, cm), strength by LOD
    rp = node('ShaderNodeAttribute', attribute_type='GEOMETRY', attribute_name="rest_position").outputs["Vector"]
    sc = math_('MULTIPLY', I["Pore Scale"], 1.0)
    vor = node('ShaderNodeTexVoronoi', feature='SMOOTH_F1', voronoi_dimensions='3D')
    Lk.new(rp, vor.inputs["Vector"]); Lk.new(math_('MULTIPLY', sc, 13.0), vor.inputs["Scale"])
    vor.inputs["Smoothness"].default_value = 0.6; vor.inputs["Randomness"].default_value = 0.85
    pit = math_('POWER', vor.outputs["Distance"], 0.6)                    # 0 in the pore, 1 between
    vor2 = node('ShaderNodeTexVoronoi', feature='F1', voronoi_dimensions='3D')
    Lk.new(rp, vor2.inputs["Vector"]); Lk.new(math_('MULTIPLY', sc, 5.0), vor2.inputs["Scale"])
    vor2.inputs["Randomness"].default_value = 1.0
    cells = node('ShaderNodeTexVoronoi', feature='DISTANCE_TO_EDGE', voronoi_dimensions='3D')   # cross-hatch "skin plates"
    Lk.new(rp, cells.inputs["Vector"]); Lk.new(math_('MULTIPLY', sc, 6.0), cells.inputs["Scale"])
    lines = math_('MULTIPLY', math_('SUBTRACT', 1.0, math_('MULTIPLY', cells.outputs["Distance"], 14.0, clamp=True)), -0.2)
    noi = node('ShaderNodeTexNoise', noise_dimensions='3D'); Lk.new(rp, noi.inputs["Vector"])
    noi.inputs["Scale"].default_value = 30.0; noi.inputs["Detail"].default_value = 6.0
    h = math_('ADD', math_('MULTIPLY', pit, 1.0), lines)
    h = math_('ADD', h, math_('MULTIPLY', noi.outputs["Fac"], 0.35))
    # bigger pores on the nose (nose zone) by blending in the coarser voronoi
    h = mixf(math_('MULTIPLY', nose_z, 0.7), h, math_('POWER', vor2.outputs["Distance"], 0.5))
    lod_bump = math_('MULTIPLY', math_('MULTIPLY', I["LOD"], 0.5, clamp=True), I["Pore"])     # 0 wide, .5 mid, 1 close
    bump = node('ShaderNodeBump'); bump.inputs["Distance"].default_value = 0.00006
    Lk.new(h, bump.inputs["Height"]); Lk.new(NRM, bump.inputs["Normal"])
    Lk.new(math_('MULTIPLY', lod_bump, mixf(wet, 0.6, 0.3)), bump.inputs["Strength"])   # water fills the pores a little
    Lk.new(bump.outputs["Normal"], go.inputs["Normal"])
    # true displacement only in close-up (needs adaptive subdivision on the body)
    close = math_('GREATER_THAN', I["LOD"], 1.5)
    dsp = node('ShaderNodeDisplacement', space='OBJECT')
    Lk.new(math_('SUBTRACT', pit, 0.5), dsp.inputs["Height"])   # pores only: the fine-line cells read as crackle when displaced; dsp.inputs["Midlevel"].default_value = 0.0
    Lk.new(math_('MULTIPLY', math_('MULTIPLY', close, I["Pore"]), 0.004), dsp.inputs["Scale"])
    Lk.new(NRM, dsp.inputs["Normal"])
    Lk.new(dsp.outputs[0], go.inputs["Displacement"])
    # ---- colour: cavity darkening, freckles, flush/pale/cold, rim redness, wet darkening
    col = I["Base Color"]
    cav = math_('SUBTRACT', 1.0, math_('MULTIPLY', math_('SUBTRACT', 1.0, pit), math_('MULTIPLY', lod_bump, 0.10)))
    col = mixc(1.0, col, cav, 'MULTIPLY')
    # freckles: 3 sizes, flush zone (cheeks/nose) + everywhere faint
    fr = None
    for scl, thr, amt in ((3.0, 0.82, 1.0), (7.5, 0.86, 0.8), (16.0, 0.9, 0.6)):
        v = node('ShaderNodeTexVoronoi', feature='F1', voronoi_dimensions='3D'); Lk.new(rp, v.inputs["Vector"])
        v.inputs["Scale"].default_value = scl
        spot = math_('MULTIPLY', math_('SUBTRACT', 1.0, math_('MULTIPLY', v.outputs["Distance"], 2.6, clamp=True)), 1.0)
        cr = node('ShaderNodeSeparateColor'); Lk.new(v.outputs["Color"], cr.inputs[0])
        keep = math_('GREATER_THAN', cr.outputs[0], thr)
        s_ = math_('MULTIPLY', math_('MULTIPLY', spot, keep), amt)
        fr = s_ if fr is None else math_('MAXIMUM', fr, s_)
    fr = math_('MULTIPLY', fr, math_('MULTIPLY', I["Freckles"], math_('ADD', math_('MULTIPLY', flush_z, 0.8), 0.2)))
    col = mixc(math_('MULTIPLY', fr, 0.55), col, (0.55, 0.28, 0.16, 1), 'MULTIPLY')
    col = mixc(math_('MULTIPLY', math_('MULTIPLY', I["Flush"], flush_z), 0.45), col, (0.95, 0.42, 0.40, 1), 'MULTIPLY')
    col = mixc(math_('MULTIPLY', math_('MULTIPLY', I["Watery"], rim_z), 0.5), col, (0.95, 0.45, 0.45, 1), 'MULTIPLY')
    pale = node('ShaderNodeHueSaturation'); Lk.new(col, pale.inputs["Color"])
    Lk.new(math_('SUBTRACT', 1.03, math_('MULTIPLY', I["Pale"], 0.5)), pale.inputs["Saturation"])   # v3: CC diffuse reads pale/waxy under Cycles
    Lk.new(math_('ADD', 0.9, math_('MULTIPLY', I["Pale"], 0.15)), pale.inputs["Value"])
    col = pale.outputs[0]
    col = mixc(math_('MULTIPLY', math_('MULTIPLY', I["Cold"], cold_z), 0.4), col, (0.62, 0.62, 0.85, 1), 'MULTIPLY')
    col = mixc(math_('MULTIPLY', wet, 0.18), col, (0.75, 0.68, 0.66, 1), 'MULTIPLY')
    Lk.new(col, go.inputs["Base Color"])
    # ---- roughness / coat
    rough = mixf(math_('MULTIPLY', math_('MULTIPLY', I["Oil"], oil_z), 0.35), I["Roughness"], 0.32)
    rough = mixf(wet, rough, 0.16)
    Lk.new(rough, go.inputs["Roughness"])
    coat = math_('MAXIMUM', math_('MULTIPLY', math_('MULTIPLY', I["Oil"], oil_z), 0.12), math_('MULTIPLY', wet, 0.6))
    Lk.new(coat, go.inputs["Coat Weight"])
    Lk.new(mixf(wet, 0.30, 0.09), go.inputs["Coat Roughness"])   # v8: 0.035 mirrored the key as a white smear
    Lk.new(NRM, go.inputs["Coat Normal"])
    Lk.new(I["Specular"], go.inputs["Specular"])
    # ---- subsurface (Random Walk Skin): red travels far, blue barely
    Lk.new(I["Subsurface"], go.inputs["Subsurface Weight"])
    rad = node('ShaderNodeCombineXYZ'); rad.inputs[0].default_value = 1.0; rad.inputs[1].default_value = 0.38; rad.inputs[2].default_value = 0.2
    Lk.new(rad.outputs[0], go.inputs["Subsurface Radius"])
    Lk.new(math_('MULTIPLY', I["SSS Scale"], 0.0024), go.inputs["Subsurface Scale"])   # metres (world)
    # ---- peach fuzz sheen (strands take over in close-up)
    sh = math_('MULTIPLY', math_('MULTIPLY', fuzz_z, I["Fuzz"]), mixf(close, 0.35, 0.06))
    Lk.new(math_('MULTIPLY', sh, math_('SUBTRACT', 1.0, wet)), go.inputs["Sheen Weight"])
    go.inputs["Sheen Roughness"].default_value = 0.35
    go.inputs["Sheen Tint"].default_value = (1.0, 0.92, 0.85, 1)
    return ng

GROUP_DRIVE = {"LOD": "nb_lod", "Wet": "nb_wet", "Sweat": "nb_sweat", "Oil": "nb_oil", "Watery": "nb_watery",
               "Flush": "nb_flush", "Pale": "nb_pale", "Cold": "nb_cold", "Lip Moist": "nb_lip_moist",
               "Tear L": "nb_tear_L", "Tear R": "nb_tear_R", "Fuzz": "nb_fuzz", "Freckles": "nb_freckles", "Pore": "nb_pore"}

def skin(rig):
    """Splice NB_SkinLayer into every CC skin material of the body (head, body, arm, leg)."""
    body = body_of(rig); ng = skin_group(); done = []
    for slot in body.material_slots:
        m = slot.material
        if not m or not m.name.startswith("Std_Skin_"):
            continue
        nt = m.node_tree
        cc = next(n for n in nt.nodes if n.type == 'GROUP' and n.node_tree and n.node_tree.name.startswith(("rl_head_shader", "rl_skin_shader")))
        bs = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
        out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
        g = nt.nodes.get("NB_SkinLayer") or nt.nodes.new('ShaderNodeGroup')
        g.node_tree = ng; g.name = "NB_SkinLayer"; g.location = (bs.location.x - 250, bs.location.y - 300)
        if "Micro Normal Strength" in cc.inputs:            # CC import wired the TONGUE micro normal: turn it off
            cc.inputs["Micro Normal Strength"].default_value = 0.0
        L = nt.links
        L.new(cc.outputs["Base Color"], g.inputs["Base Color"])
        L.new(cc.outputs["Roughness"], g.inputs["Roughness"])
        L.new(cc.outputs["Normal"], g.inputs["Normal"])
        L.new(cc.outputs["Subsurface"], g.inputs["Subsurface"])
        L.new(cc.outputs["Specular"], g.inputs["Specular"])
        for o in ("Base Color", "Roughness", "Normal", "Subsurface Weight", "Subsurface Radius", "Subsurface Scale",
                  "Coat Weight", "Coat Roughness", "Coat Normal", "Sheen Weight", "Sheen Roughness", "Sheen Tint"):
            L.new(g.outputs[o], bs.inputs[o])
        L.new(g.outputs["Specular"], bs.inputs["Specular IOR Level"])
        bs.inputs["Coat IOR"].default_value = 1.33
        bs.inputs["Subsurface IOR"].default_value = 1.4
        bs.inputs["Subsurface Anisotropy"].default_value = 0.8
        bs.subsurface_method = 'RANDOM_WALK_SKIN'
        L.new(g.outputs["Displacement"], out.inputs["Displacement"])
        m.displacement_method = 'BOTH'
        if hasattr(m, "surface_render_method"):
            m.surface_render_method = 'DITHERED'
        for sock, prop in GROUP_DRIVE.items():
            drive(m.node_tree, f'nodes["NB_SkinLayer"].inputs["{sock}"].default_value', rig, prop,
                  REAL_EXPR if sock in REAL_SCALED else "v")
        drive(m.node_tree, 'nodes["NB_SkinLayer"].inputs["Detail"].default_value', rig, "nb_realism",
              "0.2 if v < 0.5 else 0.75 if v < 1.5 else 1.0")
        done.append(m.name)
    # close-up detail: adaptive subdivision, only when nb_lod == 2
    sub = body.modifiers.get("NB_CloseSubd") or body.modifiers.new("NB_CloseSubd", 'SUBSURF')
    sub.levels = 0; sub.render_levels = 2
    if hasattr(sub, "use_adaptive_subdivision"):
        sub.use_adaptive_subdivision = True
        sub.adaptive_pixel_size = 1.0
    drive(sub, "show_render", rig, "nb_lod", SHOW_CLOSE)
    tri = body.modifiers.get("NB_Triangulate")
    if tri:   # triangles subdivide badly; triangulate is only for the cloth/collision guides
        drive(tri, "show_render", rig, "nb_lod", "0 if v > 1.5 else 1")
    return done

# ----------------------------------------------------------------- eyes
def eyes(rig):
    eye = find(rig, "CC_Base_Eye"); tl = find(rig, "CC_Base_TearLine"); occ = find(rig, "CC_Base_EyeOcclusion")
    done = []
    # cornea: real refraction, perfectly smooth wet surface
    for slot in eye.material_slots:
        m = slot.material
        if not m: continue
        bs = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if "Cornea" in m.name and bs:
            bs.inputs["IOR"].default_value = 1.376
            for k in ("Coat Weight",):
                bs.inputs[k].default_value = 0.0
            done.append(m.name)
        if "Std_Eye_" in m.name and bs:
            # sclera gets a faint wet coat; Watery makes it glossier and pinker
            bs.inputs["Coat Weight"].default_value = 0.3
            bs.inputs["Coat Roughness"].default_value = 0.02
            mix = m.node_tree.nodes.get("NB_EyeRed") or m.node_tree.nodes.new('ShaderNodeMix')
            mix.name = "NB_EyeRed"; mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'
            src = bs.inputs["Base Color"].links[0].from_socket if bs.inputs["Base Color"].links else None
            if src and src.node != mix:
                m.node_tree.links.new(src, mix.inputs[6]); m.node_tree.links.new(mix.outputs[2], bs.inputs["Base Color"])
            mix.inputs[7].default_value = (1.0, 0.78, 0.76, 1)
            drive(m.node_tree, 'nodes["NB_EyeRed"].inputs[0].default_value', rig, "nb_watery", "v*0.6")
            done.append(m.name)
    # tear line: a real water meniscus; Watery swells it
    if tl:
        wm = _water_mat("NB_TearLine")
        for slot in tl.material_slots:
            slot.material = wm
        for side in ("L", "R"):
            md = tl.modifiers.get(f"NB_Watery_{side}") or tl.modifiers.new(f"NB_Watery_{side}", 'DISPLACE')
            md.direction = 'NORMAL'; md.vertex_group = f"CC_Tearline_All_{side}"; md.mid_level = 0
            drive(md, "strength", rig, "nb_watery", "0.01 + v*0.06")
        # keep armature last
        arm = next((md for md in tl.modifiers if md.type == 'ARMATURE'), None)
        if arm:
            while tl.modifiers[-1] != arm:
                bpy.context.view_layer.objects.active = tl
                with bpy.context.temp_override(object=tl):
                    bpy.ops.object.modifier_move_down(modifier=arm.name)
        done.append("TearLine")
    return done

# ----------------------------------------------------------------- GN builders
def _gn(name):
    ng = bpy.data.node_groups.get(name)
    if ng:
        bpy.data.node_groups.remove(ng)
    return bpy.data.node_groups.new(name, 'GeometryNodeTree')

class _B:
    def __init__(s, ng):
        s.ng = ng; s.N = ng.nodes; s.L = ng.links; s.i = 0
    def n(s, t, **kw):
        nd = s.N.new(t); s.i += 1; nd.location = (s.i * 60, -s.i * 30)
        for k, v in kw.items():
            setattr(nd, k, v)
        return nd
    def link(s, a, b):
        s.L.new(a, b)
    def set(s, sock, v):
        if isinstance(v, (int, float, tuple)) and not hasattr(v, "node"):
            sock.default_value = v
        else:
            s.L.new(v, sock)
    def math(s, op, a, b=None):
        nd = s.n('ShaderNodeMath', operation=op)
        s.set(nd.inputs[0], a)
        if b is not None: s.set(nd.inputs[1], b)
        return nd.outputs[0]
    def vmath(s, op, a, b=None, fl=None):
        nd = s.n('ShaderNodeVectorMath', operation=op)
        s.set(nd.inputs[0], a)
        if b is not None: s.set(nd.inputs[1], b)
        if fl is not None: s.set(nd.inputs["Scale"], fl)
        out = nd.outputs[1] if op in ('LENGTH', 'DOT_PRODUCT', 'DISTANCE') else nd.outputs[0]
        return out
    def named(s, name, dt='FLOAT'):
        nd = s.n('GeometryNodeInputNamedAttribute', data_type=dt); nd.inputs["Name"].default_value = name
        return nd.outputs["Attribute"]

def _gn_object(name, rig, ng, mat=None):
    me = bpy.data.meshes.get(name + "_mesh") or bpy.data.meshes.new(name + "_mesh")
    ob = bpy.data.objects.get(name) or bpy.data.objects.new(name, me)
    coll = rig.users_collection[0]
    if ob.name not in coll.objects:
        coll.objects.link(ob)
    ob.parent = rig; ob.parent_type = 'OBJECT'
    from mathutils import Matrix
    ob.matrix_parent_inverse = Matrix.Identity(4); ob.matrix_basis = Matrix.Identity(4)   # = armature space (cm)
    md = ob.modifiers.get("NB") or ob.modifiers.new("NB", 'NODES')
    md.node_group = ng
    if mat and mat.name not in [m.name for m in me.materials]:
        me.materials.append(mat)
    return ob, md

def _ident(ng, name):
    for it in ng.interface.items_tree:
        if getattr(it, "name", None) == name and it.in_out == 'INPUT':
            return it.identifier

def sweat(rig):
    body = body_of(rig); ng = _gn("NB_SweatDrops"); b = _B(ng)
    socket(ng, "Geometry", 'INPUT', 'NodeSocketGeometry'); socket(ng, "Geometry", 'OUTPUT', 'NodeSocketGeometry')
    socket(ng, "Body", 'INPUT', 'NodeSocketObject')
    socket(ng, "Sweat", 'INPUT', 'NodeSocketFloat', 0.0, 0, 1)
    socket(ng, "Wet", 'INPUT', 'NodeSocketFloat', 0.0, 0, 1)
    socket(ng, "Density", 'INPUT', 'NodeSocketFloat', 3.5)       # drops per cm2 at full sweat
    gi = b.n('NodeGroupInput'); go = b.n('NodeGroupOutput')
    oi = b.n('GeometryNodeObjectInfo', transform_space='RELATIVE'); b.link(gi.outputs["Body"], oi.inputs["Object"])
    zone = b.named("nb_sweat_zone")
    amt = b.math('MAXIMUM', b.math('MULTIPLY', gi.outputs["Sweat"], zone), b.math('MULTIPLY', gi.outputs["Wet"], 0.6))
    dens = b.math('MULTIPLY', amt, amt)
    dist = b.n('GeometryNodeDistributePointsOnFaces', distribute_method='POISSON')   # v8: no overlapping drops (read as white smears)
    b.link(oi.outputs["Geometry"], dist.inputs["Mesh"]); b.link(dens, dist.inputs["Density Factor"])
    dist.inputs["Distance Min"].default_value = 0.35; b.link(gi.outputs["Density"], dist.inputs["Density Max"]); dist.inputs["Seed"].default_value = 7
    # drop: flattened sphere, size grows with sweat, random spread
    sph = b.n('GeometryNodeMeshUVSphere'); sph.inputs["Segments"].default_value = 16; sph.inputs["Rings"].default_value = 10
    sph.inputs["Radius"].default_value = 1.0
    # v9: a bead is a plano-convex dome sitting ON the skin. A full ellipsoid floating above it is a
    # biconvex lens that focuses the key light into a milky white disc.
    zpos = b.n('ShaderNodeSeparateXYZ'); b.link(b.n('GeometryNodeInputPosition').outputs[0], zpos.inputs[0])
    cut = b.n('GeometryNodeDeleteGeometry', domain='POINT'); b.link(sph.outputs["Mesh"], cut.inputs["Geometry"])
    b.link(b.math('LESS_THAN', zpos.outputs[2], -0.01), cut.inputs["Selection"])
    sm0 = b.n('GeometryNodeSetShadeSmooth'); b.link(cut.outputs[0], sm0.inputs["Geometry"])
    # v9: the material must sit on the instanced MESH; Set Material on an Instances stream does nothing,
    # so the beads rendered with the default white diffuse (the "white specks")
    sm = b.n('GeometryNodeSetMaterial'); b.link(sm0.outputs[0], sm.inputs["Geometry"]); sm.inputs["Material"].default_value = _water_mat()
    rnd = b.n('FunctionNodeRandomValue', data_type='FLOAT'); rnd.inputs[0].default_value = 0.55; rnd.inputs[1].default_value = 1.0   # v8: no sub-0.5 mm specks
    size = b.math('MULTIPLY', b.math('MULTIPLY', b.math('POWER', rnd.outputs[0], 2.0), b.math('ADD', 0.35, b.math('MULTIPLY', gi.outputs["Sweat"], 0.65))), 0.16)  # cm radius: few big beads, many small (v5: uniform specks read as glitter)
    sc = b.n('ShaderNodeCombineXYZ'); b.link(size, sc.inputs[0]); b.link(size, sc.inputs[1]); b.link(b.math('MULTIPLY', size, 0.5), sc.inputs[2])
    inst = b.n('GeometryNodeInstanceOnPoints')
    b.link(dist.outputs["Points"], inst.inputs["Points"]); b.link(sm.outputs["Geometry"], inst.inputs["Instance"])
    b.link(dist.outputs["Rotation"], inst.inputs["Rotation"]); b.link(sc.outputs[0], inst.inputs["Scale"])
    # sit the drop on the skin (centre a little above the surface)
    tr = b.n('GeometryNodeTranslateInstances'); b.link(inst.outputs["Instances"], tr.inputs["Instances"])
    off = b.n('ShaderNodeCombineXYZ'); b.link(b.math('MULTIPLY', size, -0.03), off.inputs[2])   # v9: bottom just above the skin; embedded drops refracted the SSS interior = milky discs; b.link(off.outputs[0], tr.inputs["Translation"])
    tr.inputs["Local Space"].default_value = True
    # v9: realize, then one material for every face (the instanced dome kept an empty slot 0 = default white)
    rl = b.n('GeometryNodeRealizeInstances'); b.link(tr.outputs["Instances"], rl.inputs["Geometry"])
    mat = b.n('GeometryNodeSetMaterial'); b.link(rl.outputs[0], mat.inputs["Geometry"]); mat.inputs["Material"].default_value = _water_mat()
    b.link(mat.outputs["Geometry"], go.inputs["Geometry"])
    ob, md = _gn_object("NB_SweatDrops", rig, ng, _water_mat())
    ob.visible_shadow = False
    setattr(getattr(md.properties.inputs, _ident(ng, "Body")), "value", body)
    for sock, prop in (("Sweat", "nb_sweat"), ("Wet", "nb_wet")):
        drive(ob, f'modifiers["NB"].properties.inputs.{_ident(ng, sock)}.value', rig, prop)
    return ob

def tear_drops(rig, paths):
    ng = _gn("NB_TearDrop"); b = _B(ng)
    socket(ng, "Geometry", 'INPUT', 'NodeSocketGeometry'); socket(ng, "Geometry", 'OUTPUT', 'NodeSocketGeometry')
    socket(ng, "Path", 'INPUT', 'NodeSocketObject'); socket(ng, "Progress", 'INPUT', 'NodeSocketFloat', 0.0, 0, 1)
    gi = b.n('NodeGroupInput'); go = b.n('NodeGroupOutput')
    oi = b.n('GeometryNodeObjectInfo', transform_space='RELATIVE'); b.link(gi.outputs["Path"], oi.inputs["Object"])
    smp = b.n('GeometryNodeSampleCurve', mode='FACTOR'); b.link(oi.outputs["Geometry"], smp.inputs["Curves"])
    b.link(gi.outputs["Progress"], smp.inputs["Factor"])
    sph = b.n('GeometryNodeMeshUVSphere'); sph.inputs["Segments"].default_value = 16; sph.inputs["Rings"].default_value = 8
    sm = b.n('GeometryNodeSetShadeSmooth'); b.link(sph.outputs["Mesh"], sm.inputs["Geometry"])
    # teardrop: elongated along the path, flat against the skin; grows a little as it runs
    r = b.math('MULTIPLY', b.math('ADD', 0.6, b.math('MULTIPLY', gi.outputs["Progress"], 0.5)), 0.16)
    sc = b.n('ShaderNodeCombineXYZ'); b.link(r, sc.inputs[0]); b.link(b.math('MULTIPLY', r, 1.6), sc.inputs[1]); b.link(b.math('MULTIPLY', r, 0.45), sc.inputs[2])
    al = b.n('FunctionNodeAlignRotationToVector', axis='Y'); b.link(smp.outputs["Tangent"], al.inputs["Vector"])
    al2 = b.n('FunctionNodeAlignRotationToVector', axis='Z', pivot_axis='Y'); b.link(al.outputs[0], al2.inputs["Rotation"])
    b.link(smp.outputs["Normal"], al2.inputs["Vector"])
    tf = b.n('GeometryNodeTransform'); b.link(sm.outputs["Geometry"], tf.inputs["Geometry"])
    b.link(smp.outputs["Position"], tf.inputs["Translation"]); b.link(al2.outputs[0], tf.inputs["Rotation"]); b.link(sc.outputs[0], tf.inputs["Scale"])
    show = b.n('GeometryNodeSwitch', input_type='GEOMETRY')
    b.link(b.math('GREATER_THAN', gi.outputs["Progress"], 0.001), show.inputs["Switch"]); b.link(tf.outputs["Geometry"], show.inputs["True"])
    mat = b.n('GeometryNodeSetMaterial'); b.link(show.outputs[0], mat.inputs["Geometry"]); mat.inputs["Material"].default_value = _water_mat()
    b.link(mat.outputs["Geometry"], go.inputs["Geometry"])
    obs = []
    for side, path in paths.items():
        ob, md = _gn_object(f"NB_TearDrop_{side}", rig, ng, _water_mat())
        ob.visible_shadow = False
        setattr(getattr(md.properties.inputs, _ident(ng, "Path")), "value", path)
        drive(ob, f'modifiers["NB"].properties.inputs.{_ident(ng, "Progress")}.value', rig, f"nb_tear_{side}")
        obs.append(ob)
    return obs

def fuzz_mat(name="NB_Vellus"):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != 'OUTPUT_MATERIAL': nt.nodes.remove(n)
    h = nt.nodes.new('ShaderNodeBsdfHairPrincipled')
    if hasattr(h, "model"): h.model = 'HUANG'
    h.parametrization = 'MELANIN'
    h.inputs["Melanin"].default_value = 0.12          # vellus is almost unpigmented
    h.inputs["Melanin Redness"].default_value = 0.7
    h.inputs["Roughness"].default_value = 0.35
    nt.links.new(h.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m

def fuzz(rig, density=140.0):
    """Vellus hair curves on the face. density = strands per cm2 at zone 1. Shown only at nb_lod 2."""
    body = body_of(rig); ng = _gn("NB_Fuzz"); b = _B(ng)
    socket(ng, "Geometry", 'INPUT', 'NodeSocketGeometry'); socket(ng, "Geometry", 'OUTPUT', 'NodeSocketGeometry')
    socket(ng, "Body", 'INPUT', 'NodeSocketObject')
    socket(ng, "Show", 'INPUT', 'NodeSocketBool', False)
    socket(ng, "Amount", 'INPUT', 'NodeSocketFloat', 1.0, 0, 1)
    socket(ng, "Density", 'INPUT', 'NodeSocketFloat', density)
    socket(ng, "Length", 'INPUT', 'NodeSocketFloat', 0.22)      # cm
    socket(ng, "Radius", 'INPUT', 'NodeSocketFloat', 0.0012)    # cm (12 microns)
    gi = b.n('NodeGroupInput'); go = b.n('NodeGroupOutput')
    oi = b.n('GeometryNodeObjectInfo', transform_space='RELATIVE'); b.link(gi.outputs["Body"], oi.inputs["Object"])
    zone = b.named("nb_fuzz_zone")
    dist = b.n('GeometryNodeDistributePointsOnFaces', distribute_method='RANDOM')
    b.link(oi.outputs["Geometry"], dist.inputs["Mesh"]); dist.inputs["Seed"].default_value = 3
    b.link(b.math('MULTIPLY', b.math('MULTIPLY', zone, gi.outputs["Amount"]), gi.outputs["Density"]), dist.inputs["Density"])
    nrm = dist.outputs["Normal"]
    # flow: down the face and away from the centre line, mostly lying on the skin
    pos = b.n('GeometryNodeInputPosition').outputs[0]
    sep = b.n('ShaderNodeSeparateXYZ'); b.link(pos, sep.inputs[0])
    sx = b.n('ShaderNodeMath', operation='SIGN'); b.link(sep.outputs[0], sx.inputs[0])
    g = b.n('ShaderNodeCombineXYZ'); b.link(b.math('MULTIPLY', sx.outputs[0], 0.45), g.inputs[0]); g.inputs[2].default_value = -1.0
    gd = b.vmath('DOT_PRODUCT', g.outputs[0], nrm)
    tang = b.vmath('SUBTRACT', g.outputs[0], b.vmath('SCALE', nrm, None, gd))
    tang = b.vmath('NORMALIZE', tang)
    jit = b.n('FunctionNodeRandomValue', data_type='FLOAT_VECTOR'); jit.inputs[0].default_value = (-1, -1, -1); jit.inputs[1].default_value = (1, 1, 1)
    d = b.vmath('ADD', b.vmath('SCALE', tang, None, 0.85), b.vmath('SCALE', nrm, None, 0.42))
    d = b.vmath('NORMALIZE', b.vmath('ADD', d, b.vmath('SCALE', jit.outputs[0], None, 0.25)))
    rl = b.n('FunctionNodeRandomValue', data_type='FLOAT'); rl.inputs[0].default_value = 0.45; rl.inputs[1].default_value = 1.3
    ln = b.math('MULTIPLY', rl.outputs[0], gi.outputs["Length"])
    # strand template: 4-point line along +Z, unit length
    line = b.n('GeometryNodeCurvePrimitiveLine'); line.inputs["End"].default_value = (0, 0, 1)
    rs = b.n('GeometryNodeResampleCurve'); b.link(line.outputs[0], rs.inputs["Curve"]); rs.inputs["Count"].default_value = 4
    al = b.n('FunctionNodeAlignRotationToVector', axis='Z'); b.link(d, al.inputs["Vector"])
    inst = b.n('GeometryNodeInstanceOnPoints'); b.link(dist.outputs["Points"], inst.inputs["Points"]); b.link(rs.outputs[0], inst.inputs["Instance"])
    b.link(al.outputs[0], inst.inputs["Rotation"]); b.link(ln, inst.inputs["Scale"])
    real = b.n('GeometryNodeRealizeInstances'); b.link(inst.outputs[0], real.inputs[0])
    # tip droops toward the skin a little (curvature), taper the radius
    par = b.n('GeometryNodeSplineParameter')
    sp = b.n('GeometryNodeSetPosition'); b.link(real.outputs[0], sp.inputs["Geometry"])
    droop = b.n('ShaderNodeCombineXYZ'); b.link(b.math('MULTIPLY', b.math('POWER', par.outputs["Factor"], 2.0), -0.04), droop.inputs[2])
    b.link(droop.outputs[0], sp.inputs["Offset"])
    rad = b.n('GeometryNodeSetCurveRadius'); b.link(sp.outputs[0], rad.inputs["Curve"])
    b.link(b.math('MULTIPLY', b.math('SUBTRACT', 1.0, b.math('MULTIPLY', par.outputs["Factor"], 0.85)), gi.outputs["Radius"]), rad.inputs["Radius"])
    mat = b.n('GeometryNodeSetMaterial'); b.link(rad.outputs[0], mat.inputs["Geometry"]); mat.inputs["Material"].default_value = fuzz_mat()
    sw = b.n('GeometryNodeSwitch', input_type='GEOMETRY'); b.link(gi.outputs["Show"], sw.inputs["Switch"]); b.link(mat.outputs[0], sw.inputs["True"])
    b.link(sw.outputs[0], go.inputs["Geometry"])
    ob, md = _gn_object("NB_Fuzz", rig, ng, fuzz_mat())
    setattr(getattr(md.properties.inputs, _ident(ng, "Body")), "value", body)
    drive(ob, f'modifiers["NB"].properties.inputs.{_ident(ng, "Show")}.value', rig, "nb_lod", SHOW_CLOSE)
    drive(ob, f'modifiers["NB"].properties.inputs.{_ident(ng, "Amount")}.value', rig, "nb_fuzz")
    return ob

# ----------------------------------------------------------------- all
def apply(rig_name="HeroA", parts=("zones", "skin", "eyes", "tears", "sweat", "fuzz")):
    rig = bpy.data.objects[rig_name]
    ensure_props(rig)
    rep = {}
    # faded hair cards are Transparent BSDF layers: with Cycles' default 8 transparent bounces the
    # stacked bang + brow cards still rendered as dark slabs. Every scene with the kit needs headroom.
    for sc in bpy.data.scenes:
        sc.cycles.transparent_max_bounces = max(sc.cycles.transparent_max_bounces, 64)
    if "zones" in parts: rep["zones"] = zones(rig)
    if "skin" in parts: rep["skin"] = skin(rig)
    if "eyes" in parts: rep["eyes"] = eyes(rig)
    if "tears" in parts:
        paths = tears(rig); rep["tears"] = [o.name for o in tear_drops(rig, paths)]
    if "sweat" in parts: rep["sweat"] = sweat(rig).name
    if "fuzz" in parts: rep["fuzz"] = fuzz(rig).name
    return rep
