# SPDX-License-Identifier: GPL-3.0-or-later
"""Pose-space corrective shapes on an InsideOut character (own RBF solver, core.rbf).

Workflow: pose the rig, select the bones that should drive the fix (in Pose Mode),
press *Add Corrective*: a shape key ``IO_Corr_<group>_<n>`` is made and the pose is
recorded. Sculpt the fix on that key. *Solve Correctives* fits one RBF per bone group
over every recorded pose (plus the rest pose, which gives 0) and drives each key from
its bones' local quaternions, so in-between poses blend smoothly. Gaussian kernels without
an affine part are used, so a fix fades out away from the poses it was sculpted for
instead of growing without bound.

The solved RBFs live on the rig (``rig["io_correctives"]``, JSON), and the drivers call
``io_rbf`` from Blender's driver namespace, which this add-on registers on load. Python
drivers need *Auto Run Python Scripts* (Preferences, Save & Load) for the file."""
import json

import bpy
import numpy as np
from bpy.app.handlers import persistent

from ..base import builder
from ..core import rbf

PROP = "io_correctives"
PREFIX = "IO_Corr_"
FUNC = "io_rbf"
CHANNELS = ("ROT_W", "ROT_X", "ROT_Y", "ROT_Z")
_CACHE: dict = {}


# ---- stored data ---------------------------------------------------------------------


def data(rig) -> dict:
    raw = rig.get(PROP)
    return json.loads(raw) if raw else {"groups": {}}


def _store(rig, d):
    rig[PROP] = json.dumps(d)
    _CACHE.pop(rig.name, None)


def group_name(bones) -> str:
    return "+".join(sorted(bones))


def bone_quats(rig, bones) -> np.ndarray:
    return np.array([list(rig.pose.bones[b].matrix_basis.to_quaternion()) for b in bones], float)


# ---- the driver function ---------------------------------------------------------------


def _solved(rig_name):
    if rig_name not in _CACHE:
        rig = bpy.data.objects.get(rig_name)
        groups = data(rig)["groups"] if rig is not None else {}
        _CACHE[rig_name] = {g: rbf.Rbf.from_dict(v["rbf"]) for g, v in groups.items() if v.get("rbf")}
    return _CACHE[rig_name]


def io_rbf(rig_name, group, index, *quat):
    """Driver entry point: the weight of corrective ``index`` of ``group`` for the given
    driver-bone quaternions (w, x, y, z per bone, in the group's bone order)."""
    f = _solved(rig_name).get(group)
    if f is None:
        return 0.0
    x = rbf.pose_vector(np.asarray(quat, float).reshape(-1, 4))
    return float(np.clip(f.weights(x)[index], 0.0, 1.0))


@persistent
def _register_namespace(*_):
    bpy.app.driver_namespace[FUNC] = io_rbf
    _CACHE.clear()


# ---- adding and solving --------------------------------------------------------------


def add(rig, bones, name: str | None = None):
    """Record the current pose of ``bones`` and make an empty corrective key for it."""
    if not bones:
        raise ValueError("select the bones that drive the corrective")
    missing = [b for b in bones if b not in rig.pose.bones]
    if missing:
        raise ValueError(f"no such bones: {', '.join(missing)}")
    bones = sorted(bones)
    q = bone_quats(rig, bones)
    if np.allclose(rbf.pose_vector(q), rbf.pose_vector(np.tile([1.0, 0, 0, 0], (len(bones), 1))), atol=1e-4):
        raise ValueError("the bones are at rest: pose them first")
    d = data(rig)
    g = group_name(bones)
    grp = d["groups"].setdefault(g, {"bones": bones, "samples": [], "kernel": "gaussian"})
    for s in grp["samples"]:
        if np.allclose(rbf.pose_vector(np.array(s["pose"])), rbf.pose_vector(q), atol=1e-3):
            raise ValueError(f"this pose already has a corrective ({s['key']})")
    body = rig.insideout.body
    if body.data.shape_keys is None:
        body.shape_key_add(name="Basis", from_mix=False)
    key = name or f"{PREFIX}{g.replace('+', '_')}_{len(grp['samples']) + 1}"
    kb = body.shape_key_add(name=key, from_mix=False)
    kb.slider_min, kb.slider_max = 0.0, 1.0
    kb.value = 1.0
    body.active_shape_key_index = list(body.data.shape_keys.key_blocks).index(kb)
    grp["samples"].append({"key": kb.name, "pose": q.tolist()})
    _store(rig, d)
    return kb


def solve(rig, smooth: float = 0.0) -> dict:
    """Fit every group's RBF and (re)build the drivers. Samples whose key was deleted are dropped."""
    d = data(rig)
    body = rig.insideout.body
    keys = body.data.shape_keys.key_blocks if body.data.shape_keys else {}
    rep = {"groups": 0, "keys": 0}
    for g in list(d["groups"]):
        grp = d["groups"][g]
        grp["samples"] = [s for s in grp["samples"] if s["key"] in keys]
        if not grp["samples"]:
            del d["groups"][g]
            continue
        n = len(grp["samples"])
        poses = np.array([rbf.pose_vector(np.array(s["pose"])) for s in grp["samples"]])
        rest = rbf.pose_vector(np.tile([1.0, 0, 0, 0], (len(grp["bones"]), 1)))
        f = rbf.Rbf.solve(poses, np.eye(n), kernel=grp.get("kernel", "gaussian"), rest=rest, smooth=smooth)
        grp["rbf"] = f.to_dict()
        for i, s in enumerate(grp["samples"]):
            _drive(rig, keys[s["key"]], g, i, grp["bones"])
        rep["groups"] += 1
        rep["keys"] += n
    _store(rig, d)
    _register_namespace()
    return rep


def _drive(rig, kb, group, index, bones):
    kb.driver_remove("value")
    fc = kb.driver_add("value")
    drv = fc.driver
    drv.type = 'SCRIPTED'
    names = []
    for bi, bone in enumerate(bones):
        for c in CHANNELS:
            v = drv.variables.new()
            v.name = f"{c[-1].lower()}{bi}"
            v.type = 'TRANSFORMS'
            t = v.targets[0]
            t.id = rig
            t.bone_target = bone
            t.transform_type = c
            t.rotation_mode = 'QUATERNION'
            t.transform_space = 'LOCAL_SPACE'
            names.append(v.name)
    drv.expression = f'{FUNC}({rig.name!r}, {group!r}, {index}, {", ".join(names)})'
    return fc


def correctives(rig) -> list[str]:
    return [s["key"] for g in data(rig)["groups"].values() for s in g["samples"]]


# ---- operators -------------------------------------------------------------------------


def _selected(pb):
    """Blender 5 keeps pose selection on the pose bone; older versions on the bone."""
    return pb.select if hasattr(pb, "select") else pb.bone.select


class IO_OT_corrective_add(bpy.types.Operator):
    """Record the pose of the selected bones and add a shape key to sculpt the fix on"""
    bl_idname = "insideout.corrective_add"
    bl_label = "Add Corrective"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return builder.active_character(context) is not None

    def execute(self, context):
        rig = builder.active_character(context)
        bones = [pb.name for pb in rig.pose.bones if _selected(pb)]
        try:
            kb = add(rig, bones)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Sculpt the fix on {kb.name}, then Solve Correctives")
        return {'FINISHED'}


class IO_OT_correctives_solve(bpy.types.Operator):
    """Fit the corrective blend over every recorded pose and drive the keys from the bones"""
    bl_idname = "insideout.correctives_solve"
    bl_label = "Solve Correctives"
    bl_options = {'REGISTER', 'UNDO'}

    smooth: bpy.props.FloatProperty(name="Smoothing", min=0.0, max=1.0, default=0.0,
                                    description="Trade exactness at the sculpted poses for calmer in-betweens")

    @classmethod
    def poll(cls, context):
        rig = builder.active_character(context)
        return rig is not None and bool(data(rig)["groups"])

    def execute(self, context):
        rep = solve(builder.active_character(context), self.smooth)
        self.report({'INFO'}, f"{rep['keys']} correctives in {rep['groups']} bone groups")
        return {'FINISHED'}


CLASSES = (IO_OT_corrective_add, IO_OT_correctives_solve)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    if _register_namespace not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_register_namespace)
    _register_namespace()


def unregister():
    if _register_namespace in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_register_namespace)
    bpy.app.driver_namespace.pop(FUNC, None)
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
