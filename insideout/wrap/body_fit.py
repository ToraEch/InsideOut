# SPDX-License-Identifier: GPL-3.0-or-later
"""Fit an InsideOut character to another mesh (a scan, a sculpt, a body from another tool).

``fit(rig, target)`` runs core.body_fit: the sliders move first, so the result is still
an ordinary editable character, then non-rigid ICP takes the rest of the way and the
difference is stored as the shape key ``IO_Fit`` (value 1). Moving sliders afterwards
keeps the fit detail on top, like any other shape key.

With ``pose`` on (the default), core.pose_fit first turns the base's shoulders, elbows,
wrists, hips, knees, spine and neck to the target's pose; the sliders and detail are
then fitted in that pose and the detail is taken back to the rest pose, so a scan with
arms down or a bent knee still fits. The target should face -Y with its feet near the
floor of the character's own space."""
import time

import bpy
import numpy as np

from ..base import builder
from ..core import body_fit
from ..core import face_transfer as ft
from ..core import pose_fit

FIT_KEY = "IO_Fit"


def target_mesh(obj, rig):
    """Evaluated target vertices in the rig's space, and its triangles."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        n = len(me.vertices)
        co = np.empty(n * 3, np.float32)
        me.vertices.foreach_get("co", co)
        tri = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tri)
    finally:
        ev.to_mesh_clear()
    m = np.array(rig.matrix_world.inverted() @ obj.matrix_world)
    v = co.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]
    return v, tri.reshape(-1, 3)


def body_vertices(n=None):
    """The base's skin: its largest connected part (leaves out the simple eyes and teeth)."""
    b = builder.base()
    return ft.components(b.faces(), n or b.vertex_count)[0]


def _start(rig, tv, use):
    """First guess of where the target stands relative to the base: centres in X/Y, feet in Z."""
    char = rig.insideout
    phen, local = builder.parameters(char)
    v = builder.base().rest_vertices(phen, local, symmetric=bool(char.symmetric))[use]
    s = tv.mean(0) - v.mean(0)
    s[2] = tv[:, 2].min() - v[:, 2].min()
    return s


def _set_fit_key(body, offsets):
    me = body.data
    if me.shape_keys is None:
        body.shape_key_add(name="Basis", from_mix=False)
    keys = me.shape_keys.key_blocks
    kb = keys.get(FIT_KEY) or body.shape_key_add(name=FIT_KEY, from_mix=False)
    n = len(me.vertices)
    basis = np.empty(n * 3, np.float32)
    keys[0].data.foreach_get("co", basis)
    kb.data.foreach_set("co", basis + offsets.astype(np.float32).ravel())
    kb.slider_min, kb.slider_max = 0.0, 1.0
    kb.value = 1.0
    return kb


def _posed_fit(b, phen, local, sym, tv, tf, use, iterations):
    """Pose the base at the starting sliders onto ``tv`` (joints and placement), then fit
    the sliders in that pose; one more pose/shape round if it helps."""
    pp, pl = phen or {}, local or {}
    best, best_pf = None, None
    for _ in range(2):
        rest = b.rest_vertices(pp, pl, symmetric=sym)
        heads, _ = b.rest_bones(pp, pl, symmetric=sym)
        pf = pose_fit.fit_pose(rest, heads, b.arrays["bone_parents"], b.bone_labels, b.skin(), tv, tf, use=use)
        if not np.isfinite(pf.rms):
            break
        sf = body_fit.fit_sliders(b, tv, tf, pp or None, pl or None, iterations=iterations, use=use,
                                  symmetric=sym, matrices=pf.matrices)
        if best is not None and not sf.rms < 0.95 * best.rms:
            break
        best, best_pf = sf, pf
        pp, pl = sf.phenotypes, sf.local_changes
    return best, best_pf


def fit(rig, target, iterations: int = 10, detail: bool = True, keep_sliders: bool = False, pose: bool = True):
    """Fit ``rig``'s body to ``target`` (a mesh object). Returns a short report."""
    from ..ui.ops import _set_values

    char = rig.insideout
    body = char.body
    if body is None:
        raise ValueError("character has no body mesh")
    if target is None or target.type != 'MESH' or target == body:
        raise ValueError("pick another mesh object as the target")
    t0 = time.perf_counter()
    tv, tf = target_mesh(target, rig)
    if len(tf) == 0:
        raise ValueError("target mesh has no faces")
    b = builder.base()
    skin = body_vertices()
    use = np.zeros(b.vertex_count, bool)
    use[skin] = True
    phen, local = builder.parameters(char) if keep_sliders else (None, None)
    start = _start(rig, tv, use)
    sym = bool(char.symmetric)
    sf = body_fit.fit_sliders(b, tv, tf, phen, local, iterations=iterations, use=use,
                              symmetric=sym, shift=start)
    pf = None
    if pose:
        # the same fit with the joints (and placement) turned to the target's pose first;
        # kept when it comes closer, so a target already in the A-pose loses nothing
        sp, p = _posed_fit(b, phen, local, sym, tv - start, tf, use, iterations)
        if sp is not None and (not np.isfinite(sf.rms) or sp.rms < sf.rms):
            sp.shift = sp.shift + start
            sf, pf, tv = sp, p, tv - start
    if not np.isfinite(sf.rms):
        raise ValueError("the target is too far from the body shape; is it in the A-pose, facing -Y?")
    old_key = body.data.shape_keys.key_blocks.get(FIT_KEY) if body.data.shape_keys else None
    if old_key is not None:
        body.shape_key_remove(old_key)
    values = dict(sf.phenotypes)
    values.update({lab: sf.local_changes.get(lab, 0.0) for lab in b.local_change_labels})
    _set_values(rig, values)
    rep = dict(slider_rms_mm=sf.rms * 1000.0, detail_mm=None, shift=sf.shift.tolist(),
               posed=pf is not None,
               pose_deg={k: float(np.degrees(np.linalg.norm(r))) for k, r in pf.rotations.items()} if pf else {})
    if detail:
        fixed = np.ones(b.vertex_count, bool)
        fixed[skin] = False
        off, res = body_fit.fit_detail(sf.vertices, b.faces(), tv, tf, fixed=fixed)
        fitted = sf.vertices + off                       # in the target's pose
        if pf is not None:                               # back to the rest pose
            off = pose_fit.unpose(off, pf.matrices)
        _set_fit_key(body, off)
        rep["detail_mm"] = res * 1000.0
        # the other way round too: target points far from the fitted surface (short fingers,
        # parts the base lacks) do not show in the base-to-target residual
        _, back = body_fit.nricp.nearest(tv, fitted[skin])
        rep["target_to_fit_mm"] = float(np.sqrt((back ** 2).mean())) * 1000.0
    rep["seconds"] = time.perf_counter() - t0
    return rep


class IO_OT_body_fit(bpy.types.Operator):
    """Fit the character's sliders, then its detail, to another mesh (a scan or sculpt in the A-pose)"""
    bl_idname = "insideout.body_fit"
    bl_label = "Fit to Mesh"
    bl_options = {'REGISTER', 'UNDO'}

    detail: bpy.props.BoolProperty(name="Fit Detail", default=True,
                                   description="Store what the sliders can't reach as the IO_Fit shape key")
    keep_sliders: bpy.props.BoolProperty(name="Start from Current Sliders", default=False)
    pose: bpy.props.BoolProperty(name="Match Pose", default=True,
                                 description="Turn the base's joints to the target's pose before fitting the shape")

    @classmethod
    def poll(cls, context):
        rig = builder.active_character(context)
        return rig is not None and rig.insideout.fit_target is not None and builder.base_available()

    def execute(self, context):
        rig = builder.active_character(context)
        try:
            rep = fit(rig, rig.insideout.fit_target, detail=self.detail, keep_sliders=self.keep_sliders,
                      pose=self.pose)
        except ValueError as e:
            self.report({'ERROR'}, f"Fit failed: {e}")
            return {'CANCELLED'}
        msg = ("Pose matched, sliders" if rep["posed"] else "Sliders") + f" within {rep['slider_rms_mm']:.1f} mm"
        if rep["detail_mm"] is not None:
            msg += f", detail within {rep['detail_mm']:.1f} mm"
        self.report({'INFO'}, msg + f" ({rep['seconds']:.0f} s)")
        return {'FINISHED'}


class IO_OT_body_fit_clear(bpy.types.Operator):
    """Remove the fitted detail (the IO_Fit shape key); the sliders stay"""
    bl_idname = "insideout.body_fit_clear"
    bl_label = "Clear Fit Detail"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        rig = builder.active_character(context)
        body = rig.insideout.body if rig else None
        return bool(body and body.data.shape_keys and body.data.shape_keys.key_blocks.get(FIT_KEY))

    def execute(self, context):
        body = builder.active_character(context).insideout.body
        body.shape_key_remove(body.data.shape_keys.key_blocks[FIT_KEY])
        return {'FINISHED'}


CLASSES = (IO_OT_body_fit, IO_OT_body_fit_clear)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
