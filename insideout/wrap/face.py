# SPDX-License-Identifier: GPL-3.0-or-later
"""Face shapes and inner face parts on an InsideOut character (ICT-FaceKit, MIT).

``build(rig)`` fits ICT's face onto the character's head (core.face_transfer),
writes the 53 ARKit-named expressions as shape keys on the body, and adds one
"face parts" mesh (eyeballs, teeth, gums and tongue, eyelashes) fitted into the
head. The parts carry the same shape keys, driven by the body's, so jawOpen
opens the jaw with its teeth and eyeLook turns the eyes. The base body's own
simple eyes and teeth are hidden with a Mask modifier.

Audio2Face, ARKit capture and the face editor all key these names."""
import bpy
import numpy as np

from ..base import builder
from ..core import face_transfer as ft
from ..core import udim

PARTS_SUFFIX = "_FaceParts"
INNER_GROUP = "IO_BaseInner"   # the base mesh's own eyes and teeth, hidden once ICT parts exist
MASK_NAME = "IO_HideBaseInner"
# ICT's eyelashes are cards made for an alpha texture it does not ship; drawn solid they read
# as grey shells round the eyes, so lashes come from the groom instead.
PART_SET = ("eyeball_l", "eyeball_r", "teeth", "gums_tongue", "mouth_socket")
PART_LOOK = {
    "eyeball_l": ((0.92, 0.9, 0.88, 1), 0.08), "eyeball_r": ((0.92, 0.9, 0.88, 1), 0.08),
    "teeth": ((0.86, 0.82, 0.72, 1), 0.25), "gums_tongue": ((0.62, 0.25, 0.27, 1), 0.35),
    "mouth_socket": ((0.30, 0.07, 0.08, 1), 0.3),
}
EYE_UV = "IO_Eye"
IRIS_COLOUR = (0.16, 0.24, 0.30, 1.0)   # blue-grey; set per character on the material
SEAM_MATERIAL = "IO_MouthSeam"
PART_BONE = {"eyeball_l": "eye.L", "eyeball_r": "eye.R"}  # everything else follows "head"

def head(verts):
    """The character's head surface and anchors (core.face_transfer.find_head)."""
    faces = builder.base().faces()
    uv = builder.udim_face_uvs().reshape(-1, 4, 2).mean(1)
    on_head = np.array([udim.tile_of(u, v) == udim.TILES["head"] for u, v in uv])
    return ft.find_head(verts, faces, on_head)


# ---- Blender objects -----------------------------------------------------------------


def _basis(obj):
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    return obj.data.shape_keys.key_blocks["Basis"]


def _set_key(obj, name, co):
    kb = obj.data.shape_keys.key_blocks.get(name) if obj.data.shape_keys else None
    new = kb is None
    if new:
        kb = obj.shape_key_add(name=name, from_mix=False)
    kb.data.foreach_set("co", co.astype(np.float32).ravel())
    kb.slider_min, kb.slider_max = 0.0, 1.0
    if new:
        kb.value = 0.0     # Blender 5 starts a new key at 1: a fresh face must be neutral
    return kb


def _material(name, colour, rough):
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = colour
            bsdf.inputs["Roughness"].default_value = rough
        m.diffuse_color = colour
    return m


def _eye_material(name):
    """Sclera, limbus, iris and pupil from the IO_Eye projection (radius 0.5 = the eye's equator)."""
    m = bpy.data.materials.get(name)
    if m is not None and m.get("io_eye") == 2:
        return m
    m = m or bpy.data.materials.new(name)
    m["io_eye"] = 2      # version: rebuilt when older
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = EYE_UV
    sub_ = nt.nodes.new("ShaderNodeVectorMath")
    sub_.operation = 'SUBTRACT'
    sub_.inputs[1].default_value = (0.5, 0.5, 0.0)
    ln = nt.nodes.new("ShaderNodeVectorMath")
    ln.operation = 'LENGTH'
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, (0.005, 0.005, 0.005, 1)          # pupil
    els[1].position, els[1].color = 0.07, (0.005, 0.005, 0.005, 1)
    for pos, col in ((0.08, IRIS_COLOUR), (0.19, tuple(c * 0.6 for c in IRIS_COLOUR[:3]) + (1,)),
                     (0.215, (0.05, 0.05, 0.06, 1)), (0.24, (0.86, 0.82, 0.78, 1)), (0.5, (0.80, 0.70, 0.66, 1))):
        e = els.new(pos)
        e.color = col
    # radial fibres in the iris
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 60.0
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'
    mix.inputs[0].default_value = 0.35
    links = nt.links
    links.new(uv.outputs["UV"], sub_.inputs[0])
    links.new(sub_.outputs["Vector"], ln.inputs[0])
    links.new(ln.outputs["Value"], ramp.inputs["Fac"])
    links.new(uv.outputs["UV"], noise.inputs["Vector"])
    links.new(ramp.outputs["Color"], mix.inputs[6])
    links.new(noise.outputs["Color"], mix.inputs[7])
    links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    # matte: the clear cornea shell gives the wet shine; a glossy iris under it drew rings
    bsdf.inputs["Roughness"].default_value = 0.4
    for k in ("Coat Weight", "Specular IOR Level"):
        if k in bsdf.inputs:
            bsdf.inputs[k].default_value = 0.0
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    m.diffuse_color = (0.9, 0.88, 0.86, 1)
    return m


def _shells(faces, verts, pts):
    """Connected shells of one eyeball (vertex indices), smallest radius first."""
    keep = np.zeros(len(pts), bool)
    keep[verts] = True
    fs = faces[keep[faces[:, 0]]]
    local = -np.ones(len(pts), np.int64)
    local[verts] = np.arange(len(verts))
    lf = np.where(fs >= 0, local[np.maximum(fs, 0)], -1)
    comps = [np.asarray(verts)[c] for c in ft.components(lf, len(verts))]
    return sorted(comps, key=lambda c: np.linalg.norm(pts[c] - pts[c].mean(0), axis=1).mean())


def _cornea_material():
    """The clear outer shell: a wet reflection over a see-through surface. No refraction:
    refracting through the thin shell drew rings and swirls over the iris once the eye turned."""
    m = bpy.data.materials.get("IO_Face_cornea")
    if m is not None:
        return m
    m = bpy.data.materials.new("IO_Face_cornea")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    gl = nt.nodes.new("ShaderNodeBsdfGlossy")
    gl.inputs["Roughness"].default_value = 0.02
    fr = nt.nodes.new("ShaderNodeFresnel")
    fr.inputs["IOR"].default_value = 1.376          # cornea
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(fr.outputs["Fac"], mix.inputs["Fac"])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(gl.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = 'DITHERED'
    m.diffuse_color = (1, 1, 1, 0.1)
    return m


def eye_uv(points, centre, radius):
    """Front projection of an eyeball: (0.5, 0.5) at the front pole (-Y), radius 0.5 at the
    equator; the back half is pushed to sclera."""
    d = (np.asarray(points, float) - centre) / (2.0 * radius)
    uv = np.stack([0.5 + d[:, 0], 0.5 + d[:, 2]], 1)
    back = d[:, 1] > 0
    uv[back] = 0.5 + 0.5 * uv[back] / np.maximum(np.linalg.norm(uv[back], axis=1, keepdims=True), 1e-9)
    return uv


def _parts_mesh(rig, ict, fit):
    """One mesh holding the inner parts, with a vertex group per bone and a material per part."""
    keep = np.zeros(len(ict.neutral), bool)
    for p in PART_SET:
        keep[ict.part(p)] = True
    faces = ict.part_faces(*PART_SET)
    idx = np.nonzero(keep)[0]
    remap = -np.ones(len(keep), np.int64)
    remap[idx] = np.arange(len(idx))
    f = np.where(faces >= 0, remap[np.maximum(faces, 0)], -1)
    name = rig.name + PARTS_SUFFIX
    old = bpy.data.objects.get(name)
    if old is not None:
        me_old = old.data
        bpy.data.objects.remove(old)
        if me_old.users == 0:
            bpy.data.meshes.remove(me_old)
    me = bpy.data.meshes.new(name)
    pts = fit.points[idx]
    me.vertices.add(len(pts))
    me.vertices.foreach_set("co", pts.astype(np.float32).ravel())
    sizes = (f >= 0).sum(1)
    me.loops.add(int(sizes.sum()))
    me.loops.foreach_set("vertex_index", f[f >= 0].astype(np.int32))
    me.polygons.add(len(f))
    starts = np.r_[0, np.cumsum(sizes)[:-1]].astype(np.int32)
    me.polygons.foreach_set("loop_start", starts)
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    part_of = np.empty(len(idx), object)
    for p in PART_SET:
        sl = ict.part(p)
        part_of[remap[np.arange(sl.start, sl.stop)]] = p
    mats = {}
    for p in PART_SET:
        mats[p] = len(me.materials)
        me.materials.append(_eye_material(f"IO_Face_{p}") if p.startswith("eyeball")
                            else _material(f"IO_Face_{p}", *PART_LOOK[p]))
    first = part_of[f[:, 0]]
    mi = np.array([mats[p] for p in first], np.int32)
    # each ICT eyeball is two shells: the inner one carries the iris, the outer one is the
    # clear cornea and the wet surface over it
    cornea_slot = len(me.materials)
    me.materials.append(_cornea_material())
    vuv = np.full((len(idx), 2), 0.95)
    for p in ("eyeball_l", "eyeball_r"):
        sl = remap[np.arange(ict.part(p).start, ict.part(p).stop)]
        shells = _shells(f, sl, pts)
        # the ICT eyeball has a real pupil opening, off its mean point: the painted pupil
        # is centred on that opening, or the eye shows two pupils side by side
        eye_pts = np.concatenate(shells)
        sh = np.zeros(len(idx), bool)
        sh[eye_pts] = True
        ef = f[sh[f[:, 0]]]
        ec = pts[eye_pts].mean(0)
        er = float(np.linalg.norm(pts[shells[-1]] - pts[shells[-1]].mean(0), axis=1).mean())
        # the ICT eyeball is a closed, thick shell: the opening shows as a tunnel to rays
        # from the front (opening_centre, looking for boundary edges, found none)
        hole = ft.pupil_opening(pts, ef, ec, er)
        if hole is None:
            hole = ft.opening_centre(pts, ef, ec)
        for k, shell in enumerate(shells):
            c = pts[shell].mean(0)
            if hole is not None:
                c = np.array([hole[0], c[1], hole[2]])
            vuv[shell] = eye_uv(pts[shell], c, float(np.linalg.norm(pts[shell] - pts[shell].mean(0), axis=1).mean()))
            if k == len(shells) - 1 and len(shells) > 1:
                outer = np.zeros(len(idx), bool)
                outer[shell] = True
                mi[outer[f[:, 0]]] = cornea_slot
    me.polygons.foreach_set("material_index", mi)
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    uvl = me.uv_layers.new(name=EYE_UV)
    li = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", li)
    uvl.data.foreach_set("uv", vuv[li].astype(np.float32).ravel())
    ob = bpy.data.objects.new(name, me)
    for c in rig.users_collection:
        c.objects.link(ob)
    ob.parent = rig
    groups = {}
    for p in PART_SET:
        bone = PART_BONE.get(p, "head")
        g = groups.get(bone) or ob.vertex_groups.new(name=bone)
        groups[bone] = g
        sl = ict.part(p)
        g.add(remap[np.arange(sl.start, sl.stop)].tolist(), 1.0, 'REPLACE')
    mod = ob.modifiers.new("Armature", 'ARMATURE')
    mod.object = rig
    return ob, idx


def _hide_base_inner(body, inner):
    g = body.vertex_groups.get(INNER_GROUP) or body.vertex_groups.new(name=INNER_GROUP)
    g.add(inner.tolist(), 1.0, 'REPLACE')
    mod = body.modifiers.get(MASK_NAME) or body.modifiers.new(MASK_NAME, 'MASK')
    mod.vertex_group = INNER_GROUP
    mod.invert_vertex_group = True
    # the mask goes first so the armature deforms only what is shown
    while body.modifiers.find(MASK_NAME) > 0:
        with bpy.context.temp_override(object=body):
            bpy.ops.object.modifier_move_up(modifier=MASK_NAME)


def _ray_hits(origins, direction, tri_pts, eps=1e-4, own=None, tri_owner=None):
    """Does a ray from each origin along ``direction`` hit any triangle (Moller-Trumbore)?
    ``own`` (per origin) and ``tri_owner`` (per triangle) name faces: a ray never counts its
    own face (a quad's centre sits off its two triangles when the quad is not flat)."""
    a, b, c = tri_pts[:, 0], tri_pts[:, 1], tri_pts[:, 2]
    e1, e2 = b - a, c - a
    p = np.cross(direction, e2)
    det = (e1 * p).sum(1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    hit = np.zeros(len(origins), bool)
    for i, o in enumerate(origins):
        t0 = o - a
        u = (t0 * p).sum(1) * inv
        q = np.cross(t0, e1)
        v = (q @ direction) * inv
        t = (q * e2).sum(1) * inv
        h = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > eps)
        if own is not None:
            h &= tri_owner != own[i]
        hit[i] = bool(h.any())
    return hit


def mouth_interior(head_verts, head_faces, lip_z, lip_front_y, box=(0.035, 0.03, 0.006), jaw_delta=None):
    """Head faces (indices into ``head_faces``) that line the base mouth: behind the lip line
    and enclosed, i.e. rays from them forward, up-forward and down-forward mostly hit the head
    again. Outer skin escapes. ICT's mouth socket, teeth and tongue take their place."""
    f = np.asarray(head_faces)
    hv = np.asarray(head_verts, float)
    cen = np.array([hv[r[r >= 0]].mean(0) for r in f])
    near = np.nonzero((np.abs(cen[:, 0]) < box[0]) & (np.abs(cen[:, 2] - lip_z) < box[1])
                      & (cen[:, 1] > lip_front_y + box[2]) & (cen[:, 1] < lip_front_y + 0.08))[0]
    if not len(near):
        return near
    tris = ft.triangles(f)
    owner = np.r_[np.arange(len(f)), np.nonzero(f[:, 3] >= 0)[0]] if f.shape[1] == 4 else np.arange(len(f))
    tp = hv[tris]
    o = cen[near]

    def hits(d):
        d = np.asarray(d, float) / np.linalg.norm(d)
        return _ray_hits(o, d, tp, own=near, tri_owner=owner)

    forward = hits((0, -1, 0))
    votes = forward.astype(int)
    for d in ((0, -1, 0.5), (0, -1, -0.5), (0.5, -1, 0), (-0.5, -1, 0)):
        votes += hits(d)
    # enclosed: backwards and sideways hit too (the back of the neck escapes backwards)
    back = hits((0, 1, 0)) & hits((1, 0, 0)) & hits((-1, 0, 0))
    hide = (votes >= 4) & back
    if jaw_delta is not None:
        # lining that stretches as the jaw opens, as long as something in front hides it at
        # rest (the lip corners stretch too, but they face the camera)
        k = f.shape[1]
        a, bb = hv, hv + jaw_delta
        worst = np.zeros(len(near))
        for i in range(k):
            p_, q_ = f[near, i], f[near, (i + 1) % k]
            q_ = np.where(q_ >= 0, q_, f[near, 0])
            e0 = np.linalg.norm(a[np.maximum(p_, 0)] - a[np.maximum(q_, 0)], axis=1)
            e1 = np.linalg.norm(bb[np.maximum(p_, 0)] - bb[np.maximum(q_, 0)], axis=1)
            worst = np.maximum(worst, np.where(p_ >= 0, e1 / np.maximum(e0, 1e-6), 0))
        hide |= (worst > 3.0) & forward
    return near[hide]


LINING_MATERIAL = "IO_MouthLining"
LINING_OPAQUE = 0.02    # metres behind the lip front kept as opaque lining (9 mm left a gap at 3/4)


def _seam_material(name, kind):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if kind == "clear":
        sh = nt.nodes.new("ShaderNodeBsdfTransparent")
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = 'DITHERED'
        mat.diffuse_color = (0, 0, 0, 0)
    else:
        sh = nt.nodes.new("ShaderNodeBsdfPrincipled")
        sh.inputs["Base Color"].default_value = PART_LOOK["mouth_socket"][0]
        sh.inputs["Roughness"].default_value = 0.25
        mat.diffuse_color = PART_LOOK["mouth_socket"][0]
    nt.links.new(sh.outputs[0], out.inputs["Surface"])
    return mat


def _hide_mouth(body, idx, head_faces, head_verts, anchors, jaw_delta=None):
    """The base head has its own mouth bag behind the lips. It cannot follow ICT's jaw (it
    stretched into pale 'fangs'), so it gets a see-through material and ICT's mouth socket,
    teeth and tongue show instead. The lips and their corners stay as they are."""
    hv = np.asarray(head_verts)
    lip_z = float(anchors["teeth"][2])
    mid = (np.abs(hv[:, 0]) < 0.005) & (np.abs(hv[:, 2] - lip_z) < 0.02)
    front = float(hv[mid, 1].min()) if mid.any() else float(hv[:, 1].min())
    seam = mouth_interior(hv, head_faces, lip_z, front, jaw_delta=jaw_delta)
    if not len(seam):
        return 0
    me = body.data
    f = np.asarray(head_faces)
    cen = np.array([hv[r[r >= 0]].mean(0) for r in f[seam]])
    # the lining just behind the lips stays as dark wet mouth (it bridges the inner lip to
    # ICT's socket, which left a black stair-stepped gap when see-through); deeper lining,
    # in front of the teeth and tongue, is see-through
    near_lip = (cen[:, 1] - front) < LINING_OPAQUE
    slots = {}
    for kind, sel in (("clear", ~near_lip), ("lining", near_lip)):
        if not sel.any():
            continue
        name = SEAM_MATERIAL if kind == "clear" else LINING_MATERIAL
        mat = bpy.data.materials.get(name) or _seam_material(name, kind)
        slot = me.materials.find(name)
        if slot < 0:
            me.materials.append(mat)
            slot = len(me.materials) - 1
        slots[kind] = (slot, {tuple(sorted(int(x) for x in idx[r[r >= 0]])) for r in f[seam][sel]})
    mi = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", mi)
    n = 0
    for p in me.polygons:
        k = tuple(sorted(p.vertices))
        for slot, keys in slots.values():
            if k in keys:
                mi[p.index] = slot
                n += 1
    me.polygons.foreach_set("material_index", mi)
    _crease_lip_line(me, mi, {s for s, _ in slots.values()})
    me.update()
    return n


def _crease_lip_line(me, material_index, mouth_slots):
    """Crease the edges where lip skin meets the hidden mouth faces. Subdivision smoothing
    otherwise draws the lips' meeting line apart and shows a dark slit at rest (gate 7)."""
    if not mouth_slots:
        return 0
    mouth = np.isin(material_index, list(mouth_slots))
    ne = len(me.edges)
    ev = np.empty(ne * 2, np.int32)
    me.edges.foreach_get("vertices", ev)
    key = {tuple(sorted(e)): i for i, e in enumerate(ev.reshape(-1, 2).tolist())}
    touch = np.zeros((ne, 2), bool)           # (borders a skin face, borders a mouth face)
    for p in me.polygons:
        side = 1 if mouth[p.index] else 0
        for a, b in p.edge_keys:
            touch[key[(a, b) if a < b else (b, a)], side] = True
    line = touch[:, 0] & touch[:, 1]
    att = me.attributes.get("crease_edge") or me.attributes.new("crease_edge", 'FLOAT', 'EDGE')
    vals = np.zeros(ne, np.float32)
    att.data.foreach_get("value", vals)
    vals[line] = 1.0
    att.data.foreach_set("value", vals)
    return int(line.sum())


def _drive(parts, body, name):
    kb = parts.data.shape_keys.key_blocks[name]
    kb.driver_remove("value")
    fc = kb.driver_add("value")
    drv = fc.driver
    drv.type = 'AVERAGE'
    var = drv.variables.new()
    var.name = "v"
    var.targets[0].id_type = 'KEY'
    var.targets[0].id = body.data.shape_keys
    var.targets[0].data_path = f'key_blocks["{name}"].value'


GAZE_YAW = 32.0     # degrees at eyeLookIn/Out = 1 (human range is about 35 to 45)
GAZE_PITCH = 25.0   # degrees at eyeLookUp/Down = 1


def drive_gaze(rig, body):
    """ICT's look shapes move only the lids; the eyeballs turn with the eye bones. Drive
    eye.L / eye.R from the body's eyeLook keys as an axis-angle rotation, so yaw and pitch
    stay about the armature's Z and X whatever roll the eye bones have. Positive yaw about +Z
    turns a -Y gaze toward +X (the character's left); positive pitch about +X turns it down."""
    keys = body.data.shape_keys
    done = 0
    for bone, side, out_sign in (("eye.L", "Left", 1.0), ("eye.R", "Right", -1.0)):
        names = {k: f"eyeLook{k}{side}" for k in ("Out", "In", "Up", "Down")}
        if bone not in rig.pose.bones or any(n not in keys.key_blocks for n in names.values()):
            continue
        pb = rig.pose.bones[bone]
        pb.rotation_mode = 'AXIS_ANGLE'
        rest = np.array(rig.data.bones[bone].matrix_local)[:3, :3]
        zl = rest.T @ np.array([0.0, 0.0, 1.0]) * np.radians(GAZE_YAW) * out_sign
        xl = rest.T @ np.array([1.0, 0.0, 0.0]) * np.radians(GAZE_PITCH)
        # rotation vector in the bone's frame: c = yaw * zl + pitch * xl
        comp = [f"((o - i) * {zl[j]:.6f} + (d - u) * {xl[j]:.6f})" for j in range(3)]
        # zl and xl are orthogonal, so |c|^2 = yaw^2 + pitch^2; kept short because a driver
        # expression is cut at 256 characters
        y2, p2 = float(zl @ zl), float(xl @ xl)
        angle = f"sqrt((o - i) * (o - i) * {y2:.6f} + (d - u) * (d - u) * {p2:.6f})"
        exprs = [angle] + [f"{c} / max({angle}, 0.000001)" for c in comp]
        for idx, expr in enumerate(exprs):
            pb.driver_remove("rotation_axis_angle", idx)
            drv = pb.driver_add("rotation_axis_angle", idx).driver
            drv.type = 'SCRIPTED'
            for vn, k in (("o", "Out"), ("i", "In"), ("u", "Up"), ("d", "Down")):
                v = drv.variables.new()
                v.name = vn
                # through the body object: a Key target only refreshed one update late
                # target the shape-key datablock, not the body object: the body depends on
                # the armature, so an object target made a dependency cycle (bones -> body -> bones)
                v.targets[0].id_type = 'KEY'
                v.targets[0].id = body.data.shape_keys
                v.targets[0].data_path = f'key_blocks["{names[k]}"].value'
            drv.expression = expr
            assert len(expr) < 250, expr
        done += 1
    bpy.context.view_layer.update()    # builds the driver relations, so the first key change counts
    return done


def build(rig, ict=None):
    """Fit, transfer and write the face shapes; returns a report dict."""
    body = rig.insideout.body
    if body is None:
        raise ValueError("the character has no body")
    ict = ict or ft.IctFace.load()
    verts, _, _ = builder.evaluate(rig.insideout)
    h = head(verts)
    idx = h.vertices
    fit = ft.fit_face(ict, verts[idx], h.faces, h.anchors)
    shapes = ft.transfer(ict, fit, verts[idx], target_faces=h.faces)
    hv = verts[idx]
    mouth = (np.abs(hv[:, 0]) < 0.04) & (np.abs(hv[:, 2] - h.anchors["teeth"][2]) < 0.03)
    shapes = ft.relax_pinches(hv, h.faces, shapes, region=mouth)
    shapes = ft.close_lids(hv, h.faces, shapes, h.anchors)
    # body keys: basis = current body, each expression only on the head
    basis = _basis(body)
    basis.data.foreach_set("co", verts.astype(np.float32).ravel())
    for name, d in shapes.items():
        co = verts.copy()
        co[idx] += d
        _set_key(body, name, co)
    _hide_base_inner(body, h.inner)
    if shapes:
        _hide_mouth(body, idx, h.faces, verts[idx], h.anchors, shapes.get("jawOpen"))
    parts, pidx = _parts_mesh(rig, ict, fit)
    s, r, _ = fit.similarity
    _basis(parts)
    k = np.ones(len(pidx))
    for part, sc in fit.part_scale.items():
        sl = ict.part(part)
        k[np.isin(pidx, np.arange(sl.start, sl.stop))] = sc
    for ict_name in ict.expression_names:
        e = ict.expressions[ict.expression_names.index(ict_name)][pidx] * k[:, None]
        name = ft.arkit_name(ict_name)
        _set_key(parts, name, fit.points[pidx] + s * e @ r.T)
        _drive(parts, body, name)
    gaze = drive_gaze(rig, body)
    rig["insideout_face"] = {"residual_mm": round(fit.residual * 1000, 3), "shapes": len(shapes)}
    return dict(shapes=len(shapes), residual_mm=fit.residual * 1000, parts=parts.name, gaze_drivers=gaze,
                moved=int(sum((np.linalg.norm(d, axis=1) > 1e-4).any() for d in shapes.values())))


def shape_names(rig):
    body = rig.insideout.body
    if body is None or body.data.shape_keys is None:
        return []
    return [k.name for k in body.data.shape_keys.key_blocks[1:]]


class IO_OT_face_build(bpy.types.Operator):
    """Fit the ICT face onto this head and add the 53 ARKit expression shapes, eyes, teeth and tongue
    (about 20 seconds)"""
    bl_idname = "insideout.face_build"
    bl_label = "Build Face Shapes"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        rig = builder.active_character(context)
        return rig is not None and rig.insideout.body is not None

    def execute(self, context):
        rig = builder.active_character(context)
        try:
            rep = build(rig)
        except FileNotFoundError:
            self.report({'ERROR'}, "ICT face data is missing (tools/bake_ict_face.py)")
            return {'CANCELLED'}
        except ValueError as e:
            self.report({'ERROR'}, f"Face fit failed: {e}")
            return {'CANCELLED'}
        self.report({'INFO'}, f"{rep['shapes']} face shapes, fit within {rep['residual_mm']:.2f} mm")
        return {'FINISHED'}


class IO_OT_face_reset(bpy.types.Operator):
    """Set every face shape back to 0"""
    bl_idname = "insideout.face_reset"
    bl_label = "Neutral Face"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        rig = builder.active_character(context)
        return rig is not None and bool(shape_names(rig))

    def execute(self, context):
        rig = builder.active_character(context)
        for kb in rig.insideout.body.data.shape_keys.key_blocks[1:]:
            kb.value = 0.0
        return {'FINISHED'}


CLASSES = (IO_OT_face_build, IO_OT_face_reset)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
