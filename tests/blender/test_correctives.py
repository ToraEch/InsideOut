# SPDX-License-Identifier: GPL-3.0-or-later
"""Pose-space correctives: record, solve, drive."""
import math
import os

import bpy
import numpy as np
import pytest
from mathutils import Quaternion

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "insideout", "data", "anny_base.npz")
pytestmark = pytest.mark.skipif(not os.path.exists(DATA), reason="baked base data missing")


def _char(name):
    assert bpy.ops.insideout.character_add(name=name) == {'FINISHED'}
    return bpy.context.view_layer.objects.active


def _bend(rig, bone, deg):
    pb = rig.pose.bones[bone]
    pb.rotation_mode = 'QUATERNION'
    pb.rotation_quaternion = Quaternion((1, 0, 0), math.radians(deg))
    bpy.context.view_layer.update()


def _elbow(rig):
    for n in ("lowerarm01.L", "lowerarm01_L", "forearm.L", "lowerarm.L"):
        if n in rig.pose.bones:
            return n
    return next(pb.name for pb in rig.pose.bones if "lowerarm" in pb.name.lower())


def test_add_solve_and_drive():
    from insideout.wrap import correctives as c
    rig = _char("HeroA")
    elbow = _elbow(rig)
    with pytest.raises(ValueError):
        c.add(rig, [elbow])                     # still at rest
    _bend(rig, elbow, 90)
    kb = c.add(rig, [elbow])
    assert kb.name.startswith(c.PREFIX)
    with pytest.raises(ValueError):
        c.add(rig, [elbow])                     # same pose twice
    _bend(rig, elbow, 140)
    kb2 = c.add(rig, [elbow])
    rep = c.solve(rig)
    assert rep == {"groups": 1, "keys": 2}
    fc = kb.id_data.animation_data.drivers.find(f'key_blocks["{kb.name}"].value')
    assert fc is not None and len(fc.driver.variables) == 4 and c.FUNC in fc.driver.expression
    g = c.group_name([elbow])
    q = lambda deg: list(Quaternion((1, 0, 0), math.radians(deg)))  # noqa: E731
    assert c.io_rbf(rig.name, g, 0, *q(90)) == pytest.approx(1.0, abs=1e-6)
    assert c.io_rbf(rig.name, g, 1, *q(90)) == pytest.approx(0.0, abs=1e-6)
    assert c.io_rbf(rig.name, g, 0, *q(0)) == pytest.approx(0.0, abs=1e-6)
    mid = c.io_rbf(rig.name, g, 0, *q(45))
    assert 0.2 < mid < 0.8
    assert c.io_rbf(rig.name, "nothing", 0, *q(45)) == 0.0
    # deleting a key drops its sample at the next solve
    rig.insideout.body.shape_key_remove(kb2)
    assert c.solve(rig) == {"groups": 1, "keys": 1}
    assert c.correctives(rig) == [kb.name]


def test_operators():
    rig = _char("HeroB")
    bpy.context.view_layer.objects.active = rig
    assert not bpy.ops.insideout.correctives_solve.poll()
    for pb in rig.pose.bones:
        pb.select = False
    with pytest.raises(RuntimeError, match="select the bones"):
        bpy.ops.insideout.corrective_add()                           # nothing selected
    elbow = _elbow(rig)
    rig.pose.bones[elbow].select = True
    _bend(rig, elbow, 100)
    assert bpy.ops.insideout.corrective_add() == {'FINISHED'}
    assert bpy.ops.insideout.correctives_solve() == {'FINISHED'}
    assert bpy.app.driver_namespace.get("io_rbf") is not None
    body = rig.insideout.body
    n = len(body.data.vertices)
    a = np.empty(n * 3, np.float32)
    body.data.shape_keys.key_blocks[0].data.foreach_get("co", a)
    assert np.isfinite(a).all()


def test_drivers_follow_the_pose():
    from insideout.wrap import correctives as c
    bpy.context.preferences.filepaths.use_scripts_auto_execute = True
    rig = _char("HeroC")
    elbow = _elbow(rig)
    _bend(rig, elbow, 90)
    kb = c.add(rig, [elbow])
    c.solve(rig)
    for deg, lo, hi in ((90, 0.99, 1.0), (0, 0.0, 0.01), (45, 0.2, 0.8)):
        _bend(rig, elbow, deg)
        bpy.context.scene.frame_set(bpy.context.scene.frame_current)
        bpy.context.view_layer.update()
        assert lo <= kb.value <= hi, (deg, kb.value)
