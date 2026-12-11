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
PART_SET = ("eyeball_l", "eyeball_r", "teeth", "gums_tongue", "eyelashes_l", "eyelashes_r")
PART_LOOK = {
    "eyeball_l": ((0.92, 0.9, 0.88, 1), 0.08), "eyeball_r": ((0.92, 0.9, 0.88, 1), 0.08),
    "teeth": ((0.86, 0.82, 0.72, 1), 0.25), "gums_tongue": ((0.62, 0.25, 0.27, 1), 0.35),
    "eyelashes_l": ((0.03, 0.025, 0.02, 1), 0.5), "eyelashes_r": ((0.03, 0.025, 0.02, 1), 0.5),
}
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
    if kb is None:
        kb = obj.shape_key_add(name=name, from_mix=False)
    kb.data.foreach_set("co", co.astype(np.float32).ravel())
    kb.slider_min, kb.slider_max = 0.0, 1.0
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
        me.materials.append(_material(f"IO_Face_{p}", *PART_LOOK[p]))
    first = part_of[f[:, 0]]
    me.polygons.foreach_set("material_index", np.array([mats[p] for p in first], np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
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
    shapes = ft.transfer(ict, fit, verts[idx])
    # body keys: basis = current body, each expression only on the head
    basis = _basis(body)
    basis.data.foreach_set("co", verts.astype(np.float32).ravel())
    for name, d in shapes.items():
        co = verts.copy()
        co[idx] += d
        _set_key(body, name, co)
    _hide_base_inner(body, h.inner)
    parts, pidx = _parts_mesh(rig, ict, fit)
    s, r, _ = fit.similarity
    _basis(parts)
    for ict_name in ict.expression_names:
        e = ict.expressions[ict.expression_names.index(ict_name)][pidx]
        name = ft.arkit_name(ict_name)
        _set_key(parts, name, fit.points[pidx] + s * e @ r.T)
        _drive(parts, body, name)
    rig["insideout_face"] = {"residual_mm": round(fit.residual * 1000, 3), "shapes": len(shapes)}
    return dict(shapes=len(shapes), residual_mm=fit.residual * 1000, parts=parts.name,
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
