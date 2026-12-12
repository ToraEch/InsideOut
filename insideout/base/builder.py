# SPDX-License-Identifier: GPL-3.0-or-later
"""Build and reshape an InsideOut character in Blender from the Anny base.

A character is an armature object (the root, holding the slider values in
``obj.insideout``) with one body mesh child skinned by an Armature modifier.
Reshaping writes rest-pose vertex positions; the skeleton is refitted
separately (it needs Edit Mode), debounced while sliders are dragged.
"""

import time

import bpy
import numpy as np

from ..core import catalogue
from ..core.anny_eval import AnnyBase
from ..core import measure

_BASE: AnnyBase | None = None
_CAT_CACHE: dict = {}

BODY_SUFFIX = "_Body"
SKIN_MATERIAL = "IO_Skin"


def base() -> AnnyBase:
    global _BASE
    if _BASE is None:
        _BASE = AnnyBase.load()
    return _BASE


UDIM_UV = "UDIM"
_UDIM = None


def udim_layout():
    """(packed UVs per UV index, island regions), computed once from the base mesh."""
    global _UDIM
    if _UDIM is None:
        from ..core import udim
        b = base()
        bones, weights = b.skin()
        vb = bones[np.arange(len(bones)), weights.argmax(1)]
        packed, _ids, regions = udim.layout(b.faces(), b.arrays["uv"], b.arrays["face_uv"], vb, b.bone_labels)
        _UDIM = (packed, regions)
    return _UDIM


def udim_face_uvs() -> np.ndarray:
    """Face-corner UDIM UVs in the same order as ``AnnyBase.face_uvs``."""
    packed, _ = udim_layout()
    return packed.uv[base().arrays["face_uv"]].reshape(-1, 2)


def base_available() -> bool:
    try:
        base()
        return True
    except FileNotFoundError:
        return False


def sliders(symmetric: bool = True):
    key = bool(symmetric)
    if key not in _CAT_CACHE:
        b = base()
        _CAT_CACHE[key] = catalogue.build_catalogue(b.phenotype_labels, b.local_change_labels, symmetric=key)
    return _CAT_CACHE[key]


# ---- parameters <-> properties ---------------------------------------------
def parameters(char) -> tuple[dict, dict]:
    """(phenotypes, local_changes) from a character property group."""
    phen, local = {}, {}
    for p in char.params:
        if p.kind == 'PHENOTYPE':
            phen[p.name] = p.uni
        elif p.bi != 0.0:
            local[p.name] = p.bi
    return phen, local


def init_params(char):
    """Fill ``char.params`` with every Anny parameter at its default."""
    b = base()
    char.params.clear()
    for lab in b.phenotype_labels:
        it = char.params.add()
        it.name = lab
        it.kind = 'PHENOTYPE'
        it["uni"] = 1.0 / 3.0 if lab in ("african", "asian", "caucasian") else 0.5
    for lab in b.local_change_labels:
        it = char.params.add()
        it.name = lab
        it.kind = 'LOCAL'
        it["bi"] = 0.0


# ---- geometry -------------------------------------------------------------
def evaluate(char) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rest vertices, bone heads and tails, with the feet on the floor (Z = 0)."""
    phen, local = parameters(char)
    b = base()
    sym = bool(getattr(char, "symmetric", False))
    v = b.rest_vertices(phen, local, symmetric=sym)
    heads, tails = b.rest_bones(phen, local, symmetric=sym)
    dz = -v[:, 2].min()
    v[:, 2] += dz
    heads = heads.copy()
    tails = tails.copy()
    heads[:, 2] += dz
    tails[:, 2] += dz
    return v, heads, tails


def _skin_material():
    m = bpy.data.materials.get(SKIN_MATERIAL)
    if m is None:
        m = bpy.data.materials.new(SKIN_MATERIAL)
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (0.62, 0.45, 0.37, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.45
            for name in ("Subsurface Weight", "Subsurface"):
                if name in bsdf.inputs:
                    bsdf.inputs[name].default_value = 0.25
                    break
        m.diffuse_color = (0.62, 0.45, 0.37, 1.0)
    return m


def _build_mesh(name: str, verts: np.ndarray) -> bpy.types.Mesh:
    b = base()
    faces = b.faces()
    me = bpy.data.meshes.new(name)
    nv, nf = len(verts), len(faces)
    me.vertices.add(nv)
    me.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    me.loops.add(nf * 4)
    me.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", (np.arange(nf, dtype=np.int32) * 4))
    if hasattr(me.polygons, "foreach_set") and "loop_total" in me.polygons[0].bl_rna.properties and \
            not me.polygons[0].bl_rna.properties["loop_total"].is_readonly:
        me.polygons.foreach_set("loop_total", np.full(nf, 4, dtype=np.int32))
    uv = me.uv_layers.new(name="UVMap")  # the MakeHuman atlas, kept for MPFB-style assets
    uv.data.foreach_set("uv", b.face_uvs().astype(np.float32).ravel())
    ud = me.uv_layers.new(name=UDIM_UV)  # film layout: head, body, hands, feet on their own tiles
    ud.data.foreach_set("uv", udim_face_uvs().astype(np.float32).ravel())
    me.uv_layers.active = ud
    ud.active_render = True
    me.polygons.foreach_set("use_smooth", np.ones(nf, dtype=bool))
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    me.materials.append(_skin_material())
    return me


def _fill_bones(arm_obj, heads, tails):
    b = base()
    names, parents, zaxis = b.bone_labels, b.arrays["bone_parents"], b.arrays["bone_z"]
    arm = arm_obj.data
    with _edit_mode(arm_obj):
        eb = arm.edit_bones
        if len(eb) == 0:
            for n in names:
                eb.new(n)
        for i, n in enumerate(names):
            e = eb[n]
            e.head = heads[i]
            e.tail = tails[i]
            e.align_roll(zaxis[i])
            if parents[i] >= 0:
                e.parent = eb[names[parents[i]]]
                e.use_connect = False


class _edit_mode:
    """Enter Edit Mode on an armature with a context override, then restore."""

    def __init__(self, obj):
        self.obj = obj

    def __enter__(self):
        ctx = bpy.context
        self.prev_active = ctx.view_layer.objects.active
        self.prev_mode = self.obj.mode
        self._ov = ctx.temp_override(active_object=self.obj, object=self.obj,
                                     selected_objects=[self.obj], selected_editable_objects=[self.obj])
        self._ov.__enter__()
        ctx.view_layer.objects.active = self.obj
        if self.obj.mode != 'EDIT':
            bpy.ops.object.mode_set(mode='EDIT')
        return self

    def __exit__(self, *exc):
        bpy.ops.object.mode_set(mode='OBJECT' if self.prev_mode == 'EDIT' else self.prev_mode)
        self._ov.__exit__(*exc)
        bpy.context.view_layer.objects.active = self.prev_active
        return False


def _skin(body_obj):
    b = base()
    bones, weights = b.skin()
    names = b.bone_labels
    groups = [body_obj.vertex_groups.new(name=n) for n in names]
    nv = bones.shape[0]
    for j in range(bones.shape[1]):
        w = weights[:, j]
        nz = np.nonzero(w > 1e-6)[0]
        bi = bones[nz, j]
        for bone in np.unique(bi):
            sel = nz[bi == bone]
            ws = w[sel]
            # vertex_groups.add takes one weight per call: bucket by rounded weight
            q = np.round(ws, 4)
            for val in np.unique(q):
                groups[int(bone)].add(sel[q == val].tolist(), float(val), 'REPLACE')
    return nv


def create_character(context, name: str = "Character", location=(0.0, 0.0, 0.0)):
    """Create a new InsideOut character and return its armature object."""
    coll = bpy.data.collections.new(name)
    context.scene.collection.children.link(coll)
    arm = bpy.data.armatures.new(name + "_Rig")
    arm.display_type = 'OCTAHEDRAL'
    rig = bpy.data.objects.new(name, arm)
    rig.location = location
    rig.show_in_front = True
    coll.objects.link(rig)
    char = rig.insideout
    char.is_character = True
    init_params(char)
    v, heads, tails = evaluate(char)
    _fill_bones(rig, heads, tails)
    me = _build_mesh(name + BODY_SUFFIX, v)
    body = bpy.data.objects.new(name + BODY_SUFFIX, me)
    coll.objects.link(body)
    body.parent = rig
    mod = body.modifiers.new("Armature", 'ARMATURE')
    mod.object = rig
    mod.use_deform_preserve_volume = False  # kept off: measured worse on film rigs
    sub = body.modifiers.new("Subdivision", 'SUBSURF')   # the 13k base reads as facets in close-ups
    sub.levels, sub.render_levels = 0, 2
    sub.uv_smooth = 'PRESERVE_BOUNDARIES'
    _skin(body)
    char.body = body
    arm.show_names = False
    update_readout(rig, v)
    char.rig_dirty = False
    return rig


# ---- reshaping ------------------------------------------------------------
def update_readout(rig, verts=None):
    char = rig.insideout
    if verts is None:
        verts, _, _ = evaluate(char)
    phen, _ = parameters(char)
    r = measure.readout(verts, base().faces(), phen)
    char.height_cm = r["height_cm"]
    char.mass_kg = r["mass_kg"]
    char.bmi = r["bmi"]


def apply_shape(rig, refit_rig: bool = True) -> float:
    """Recompute the body from the sliders. Returns the time taken in ms."""
    t0 = time.perf_counter()
    char = rig.insideout
    body = char.body
    if body is None:
        return 0.0
    v, heads, tails = evaluate(char)
    me = body.data
    if len(me.vertices) != len(v):
        raise RuntimeError("body mesh topology changed; cannot reshape")
    keys = me.shape_keys
    if keys is not None and len(keys.key_blocks) > 1:
        # face shapes stay relative: every key keeps its offset from the old basis
        basis = keys.key_blocks[0]
        n = len(v)
        old = np.empty(n * 3, np.float32)
        basis.data.foreach_get("co", old)
        new = v.astype(np.float32).ravel()
        buf = np.empty(n * 3, np.float32)
        for kb in keys.key_blocks[1:]:
            kb.data.foreach_get("co", buf)
            kb.data.foreach_set("co", new + (buf - old))
        basis.data.foreach_set("co", new)
    me.vertices.foreach_set("co", v.astype(np.float32).ravel())
    me.update()
    update_readout(rig, v)
    if refit_rig:
        _fill_bones(rig, heads, tails)
        char.rig_dirty = False
    else:
        char.rig_dirty = True
    return (time.perf_counter() - t0) * 1000.0


def refit_rig(rig):
    _, heads, tails = evaluate(rig.insideout)
    _fill_bones(rig, heads, tails)
    rig.insideout.rig_dirty = False


def characters(context=None):
    context = context or bpy.context
    return [o for o in context.scene.objects if o.type == 'ARMATURE' and o.insideout.is_character]


def active_character(context=None):
    context = context or bpy.context
    o = getattr(context, "active_object", None)  # timers get a context without one
    if o is None:
        return None
    if o.type == 'ARMATURE' and o.insideout.is_character:
        return o
    p = o.parent
    if p is not None and p.type == 'ARMATURE' and p.insideout.is_character:
        return p
    return None
