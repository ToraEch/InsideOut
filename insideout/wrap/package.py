# SPDX-License-Identifier: GPL-3.0-or-later
"""Publish a character (InsideOut body or CC4 import) as a USD character package.

Gathers rest-pose meshes, the skeleton, skin weights, face shapes, materials,
lookdev controls and hair curves from Blender, then hands them to
``core.usd_package.publish`` which writes and versions the package."""
import os

import bpy
import numpy as np

from ..core import usd_package as up

MAX_INFLUENCES = 8
HELPER_PREFIXES = ("NB_SweatDrops", "NB_TearDrop", "NB_Fuzz")  # lookdev helpers, rebuilt from the package


def _m4(m) -> np.ndarray:
    return np.array([list(r) for r in m], dtype=np.float64)


def _bones_parents_first(arm):
    out, seen = [], set()

    def visit(b):
        if b.name in seen:
            return
        seen.add(b.name)
        out.append(b)
        for c in b.children:
            visit(c)
    for b in arm.bones:
        if b.parent is None:
            visit(b)
    return out


def skeleton(rig) -> up.SkeletonData:
    bones = _bones_parents_first(rig.data)
    index = {b.name: i for i, b in enumerate(bones)}
    world = _m4(rig.matrix_world)
    bind = np.stack([world @ _m4(b.matrix_local) for b in bones])
    return up.SkeletonData([b.name for b in bones], [index[b.parent.name] if b.parent else -1 for b in bones], bind)


def skinned_meshes(rig):
    out = []
    for o in bpy.data.objects:
        if o.type != 'MESH' or o.name.startswith(HELPER_PREFIXES):
            continue
        if any(m.type == 'ARMATURE' and m.object == rig for m in o.modifiers):
            out.append(o)
    return sorted(out, key=lambda o: o.name)


def is_body(rig, obj) -> bool:
    body = getattr(getattr(rig, "insideout", None), "body", None)
    return obj == body or obj.name.startswith("CC_Base_Body")


def _weights(obj, joint_index):
    me = obj.data
    gmap = {g.index: joint_index[g.name] for g in obj.vertex_groups if g.name in joint_index}
    per = []
    k = 1
    for v in me.vertices:
        ws = sorted(((g.weight, gmap[g.group]) for g in v.groups if g.group in gmap and g.weight > 1e-6), reverse=True)
        ws = ws[:MAX_INFLUENCES]
        per.append(ws)
        k = max(k, len(ws))
    ji = np.zeros((len(per), k), np.int32)
    jw = np.zeros((len(per), k), np.float32)
    for i, ws in enumerate(per):
        if not ws:
            continue
        total = sum(w for w, _ in ws)
        for c, (w, j) in enumerate(ws):
            ji[i, c] = j
            jw[i, c] = w / total
    return ji, jw


def mesh_data(rig, obj, joint_index) -> up.MeshData:
    me = obj.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float64)
    me.vertices.foreach_get("co", co)
    mw = _m4(obj.matrix_world)
    pts = (np.c_[co.reshape(-1, 3), np.ones(n)] @ mw.T)[:, :3]
    nf = len(me.polygons)
    counts = np.empty(nf, np.int32)
    me.polygons.foreach_get("loop_total", counts)
    idx = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", idx)
    uvs = None
    uvl = me.uv_layers.active
    if uvl is not None:
        uvs = np.empty(len(me.loops) * 2, np.float32)
        uvl.data.foreach_get("uv", uvs)
        uvs = uvs.reshape(-1, 2)
    mi = np.empty(nf, np.int32)
    me.polygons.foreach_get("material_index", mi)
    mats = {}
    for slot_i, slot in enumerate(obj.material_slots):
        if slot.material is not None:
            faces = np.nonzero(mi == slot_i)[0]
            if len(faces):
                mats.setdefault(slot.material.name, []).append(faces)
    mats = {k: np.concatenate(v) for k, v in mats.items()}
    ji = jw = None
    if joint_index and obj.vertex_groups:
        ji, jw = _weights(obj, joint_index)
    shapes = {}
    keys = me.shape_keys
    if keys is not None and len(keys.key_blocks) > 1:
        ref = keys.reference_key
        base = np.empty(n * 3, np.float64)
        ref.data.foreach_get("co", base)
        lin = mw[:3, :3]
        for kb in keys.key_blocks:
            if kb == ref:
                continue
            k = np.empty(n * 3, np.float64)
            kb.data.foreach_get("co", k)
            d = (k - base).reshape(-1, 3)
            nz = np.nonzero(np.abs(d).max(1) > 1e-7)[0]
            if len(nz):
                shapes[kb.name] = ((d[nz] @ lin.T), nz)
    return up.MeshData(obj.name, pts, counts, idx, uvs=uvs, material_faces=mats, joint_indices=ji, joint_weights=jw,
                       blend_shapes=shapes, collider=is_body(rig, obj))


def material_data(mat) -> up.MaterialData:
    md = up.MaterialData(mat.name, tuple(mat.diffuse_color[:3]), float(mat.roughness), float(mat.metallic))
    nt = mat.node_tree if mat.use_nodes else None
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None) if nt else None
    if bsdf is not None:
        def val(*names, default=None):
            for nm in names:
                s = bsdf.inputs.get(nm)
                if s is not None and hasattr(s, "default_value"):
                    return s.default_value
            return default
        bc = val("Base Color")
        if bc is not None:
            md.base_color = tuple(float(c) for c in bc[:3])
        md.roughness = float(val("Roughness", default=md.roughness))
        md.metallic = float(val("Metallic", default=md.metallic))
        md.opacity = float(val("Alpha", default=1.0))
        md.subsurface = float(val("Subsurface Weight", "Subsurface", default=0.0))
    if mat.get("insideout_texstack") and nt is not None:
        _texstack_material(mat, md)
    return md


def _texstack_material(mat, md):
    """Skin materials from the texture stack: saved UDIM sets go into the package, and the
    preview colour is the melanin/blood model at the base values and current controls."""
    from ..core import texstack as ts
    from . import textures
    for n in mat.node_tree.nodes:
        im = getattr(n, "image", None)
        if n.type == 'TEX_IMAGE' and im is not None and im.get("insideout_map"):
            path = bpy.path.abspath(im.filepath_raw)
            if "<UDIM>" in path and up.udim_files(path):
                md.textures[im["insideout_map"]] = (path, im.colorspace_settings.name)
    rig = bpy.data.objects.get(mat.name[len(textures.MATERIAL_PREFIX):])
    ctl = {k: float(rig.get(k, 0.0)) for k, _l, _d in textures.CONTROLS} if rig is not None else {}
    blood, oxygen = ts.blood_controls(ts.SPEC["blood"].default[0], ctl.get("nb_flush", 0.0), ctl.get("nb_pale", 0.0),
                                      ctl.get("nb_cold", 0.0))
    md.base_color = tuple(float(c) for c in ts.skin_albedo(ts.SPEC["melanin"].default[0], blood, oxygen))
    md.roughness = ts.SPEC["roughness"].default[0]
    md.subsurface = 1.0


def curves_data(rig, meshes):
    out = []
    surfaces = set(meshes)
    for o in bpy.data.objects:
        if o.type != 'CURVES':
            continue
        if not (o.data.surface in surfaces or o.parent in surfaces or o.parent == rig):
            continue
        d = o.data
        pos = d.attributes.get("position")
        if pos is None or len(d.curves) == 0:
            continue
        p = np.empty(len(pos.data) * 3, np.float64)
        pos.data.foreach_get("vector", p)
        p = p.reshape(-1, 3)
        mw = _m4(o.matrix_world)
        p = (np.c_[p, np.ones(len(p))] @ mw.T)[:, :3]
        counts = np.empty(len(d.curves), np.int32)
        d.curves.foreach_get("points_length", counts)
        widths = None
        rad = d.attributes.get("radius")
        if rad is not None:
            r = np.empty(len(rad.data), np.float32)
            rad.data.foreach_get("value", r)
            widths = r * 2.0 * float(np.cbrt(abs(np.linalg.det(mw[:3, :3]))))
        mat = d.materials[0].name if len(d.materials) and d.materials[0] else ""
        out.append(up.CurvesData(o.name, p, counts, widths, mat))
    return out


def gather(rig) -> up.CharacterData:
    if rig is None or rig.type != 'ARMATURE':
        raise ValueError("select a character's armature")
    objs = skinned_meshes(rig)
    if not objs:
        raise ValueError(f"{rig.name} has no meshes skinned to it")
    sk = skeleton(rig)
    joint_index = {n: i for i, n in enumerate(sk.joints)}
    meshes = [mesh_data(rig, o, joint_index) for o in objs]
    mats, seen = [], set()
    for o in objs:
        for slot in o.material_slots:
            if slot.material is not None and slot.material.name not in seen:
                seen.add(slot.material.name)
                mats.append(material_data(slot.material))
    controls = {k: float(rig[k]) for k in rig.keys() if k.startswith("nb_") and isinstance(rig[k], (int, float))}
    meas = {}
    c = getattr(rig, "insideout", None)
    if c is not None and c.is_character:
        meas = {"height_cm": c.height_cm, "mass_kg": c.mass_kg, "bmi": c.bmi, "age_years": c.age_years}
        src = "InsideOut base (Anny)"
    else:
        body = next((m for m in meshes if m.collider), meshes[0])
        meas = {"height_cm": float(np.ptp(body.points[:, 2]) * 100)}
        src = "CC4 import"
    return up.CharacterData(rig.name, meshes, sk, mats, curves_data(rig, objs), controls, meas, src)


def default_dir(context=None) -> str:
    from .. import prefs
    p = prefs.get(context)
    if p is not None and p.package_dir:
        return bpy.path.abspath(p.package_dir)
    if bpy.data.filepath:
        return os.path.join(os.path.dirname(bpy.data.filepath), "usd")
    return ""


def publish(rig, out_dir, note="", allow_breaking=True):
    return up.publish(gather(rig), out_dir, note=note, allow_breaking=allow_breaking)


class IO_OT_package_publish(bpy.types.Operator):
    """Publish the character as a new version of its USD package (geometry, rig, looks, groom)"""
    bl_idname = "insideout.package_publish"
    bl_label = "Publish USD Package"
    bl_options = {'REGISTER'}

    directory: bpy.props.StringProperty(subtype='DIR_PATH', name="Folder")
    note: bpy.props.StringProperty(name="What changed", default="")
    allow_breaking: bpy.props.BoolProperty(
        name="Allow breaking changes", default=False,
        description="Publish even if bones, face shapes or topology changed (existing animation may break)")

    @classmethod
    def poll(cls, context):
        o = context.active_object
        while o is not None and o.type != 'ARMATURE':
            o = o.parent
        return context.mode == 'OBJECT' and o is not None

    def _rig(self, context):
        o = context.active_object
        while o is not None and o.type != 'ARMATURE':
            o = o.parent
        return o

    def invoke(self, context, event):
        if not self.directory:
            self.directory = default_dir(context)
        return context.window_manager.invoke_props_dialog(self, width=420)

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "directory")
        col.prop(self, "note")
        col.prop(self, "allow_breaking")

    def execute(self, context):
        out = bpy.path.abspath(self.directory) if self.directory else default_dir(context)
        if not out:
            self.report({'ERROR'}, "Choose a folder (or save the .blend first)")
            return {'CANCELLED'}
        try:
            pub = publish(self._rig(context), out, self.note, self.allow_breaking)
        except (ValueError, OSError) as e:
            self.report({'ERROR'}, f"Publish failed: {e}")
            return {'CANCELLED'}
        if pub.breaking:
            self.report({'WARNING'}, f"Published {pub.version}, which breaks animation: " + "; ".join(pub.breaking))
        else:
            self.report({'INFO'}, f"Published {pub.version}")
        return {'FINISHED'}


CLASSES = (IO_OT_package_publish,)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
