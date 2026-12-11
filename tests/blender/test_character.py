# SPDX-License-Identifier: GPL-3.0-or-later
import json
import os

import bpy
import numpy as np
import pytest

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "insideout", "data", "anny_base.npz")
pytestmark = pytest.mark.skipif(not os.path.exists(DATA), reason="baked base data missing")


def _new(name="Test"):
    from insideout.base import builder
    rig = builder.create_character(bpy.context, name)
    bpy.context.view_layer.objects.active = rig
    return rig


def _co(obj):
    me = obj.data
    a = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def test_create_character():
    rig = _new()
    c = rig.insideout
    assert c.is_character and c.body is not None
    body = c.body
    assert len(body.data.vertices) == 13718 and len(body.data.polygons) == 13710
    assert len(rig.data.bones) == 104 and len(body.vertex_groups) == 104
    assert body.data.uv_layers.active is not None
    assert body.modifiers["Armature"].object == rig
    assert _co(body)[:, 2].min() == pytest.approx(0.0, abs=1e-4)  # feet on the floor
    assert 150 < c.height_cm < 185 and 40 < c.mass_kg < 90
    assert c.age_years == pytest.approx(25.0)


def test_operator_add_and_poll():
    assert bpy.ops.insideout.character_add(name="Op") == {'FINISHED'}
    rig = bpy.context.view_layer.objects.active
    assert rig.name == "Op" and rig.insideout.is_character


def test_slider_reshapes_and_updates_readout():
    rig = _new()
    c = rig.insideout
    before = _co(c.body).copy()
    m0 = c.mass_kg
    c.params["weight"].uni = 1.0
    assert c.mass_kg > m0 + 5
    assert np.abs(_co(c.body) - before).max() > 0.01


def test_symmetry_mirrors_and_can_be_broken():
    rig = _new()
    c = rig.insideout
    c.params["l-upperarm-fat-incr"].bi = 0.6
    assert c.params["r-upperarm-fat-incr"].bi == pytest.approx(0.6)
    c.symmetric = False
    c.params["l-upperarm-fat-incr"].bi = -0.4
    assert c.params["r-upperarm-fat-incr"].bi == pytest.approx(0.6)
    c.symmetric = True  # merging averages the pair
    assert c.params["l-upperarm-fat-incr"].bi == pytest.approx(0.1)
    assert c.params["r-upperarm-fat-incr"].bi == pytest.approx(0.1)


def test_age_in_years_property():
    rig = _new()
    c = rig.insideout
    c.age_years = 60
    assert c.age_years == pytest.approx(60, abs=0.01)
    assert 0.5 < c.params["age"].uni < 1.0


def test_refit_moves_bones_with_height():
    rig = _new()
    head0 = rig.data.bones["head"].head_local.z
    rig.insideout.params["height"].uni = 1.0
    bpy.ops.insideout.refit_rig()
    assert rig.data.bones["head"].head_local.z > head0 + 0.05
    assert not rig.insideout.rig_dirty


def test_pose_tests_deform_and_reset():
    rig = _new()
    body = rig.insideout.body
    dg = bpy.context.evaluated_depsgraph_get()

    def ev():
        e = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        a = np.empty(len(e.data.vertices) * 3, np.float32)
        e.data.vertices.foreach_get("co", a)
        return a.reshape(-1, 3)

    rest = ev()
    for pid in ("T_POSE", "ARMS_UP", "ELBOWS", "SQUAT", "TWIST"):
        assert bpy.ops.insideout.pose_test(pose=pid) == {'FINISHED'}
        dg.update()
        assert np.abs(ev() - rest).max() > 0.05, pid
    bpy.ops.insideout.pose_test(pose="REST")
    dg.update()
    assert np.abs(ev() - rest).max() < 1e-4


def test_reset_and_randomise_respect_locks():
    rig = _new()
    c = rig.insideout
    c.tab = "FACE"
    c.params["nose-trans-up"].bi = 0.8
    c.params["chin-width-incr"].bi = 0.5
    c.params["chin-width-incr"].locked = True
    bpy.ops.insideout.reset(group="")
    assert c.params["nose-trans-up"].bi == 0.0
    assert c.params["chin-width-incr"].bi == 0.5
    before = {p.name: p.bi for p in c.params}
    bpy.ops.insideout.randomise('EXEC_DEFAULT', group="Nose", amount=0.8, seed=7)
    changed = {p.name for p in c.params if p.bi != before[p.name]}
    assert changed and all(n.startswith("nose") for n in changed)
    assert c.params["chin-width-incr"].bi == 0.5


def test_preset_ops_roundtrip(tmp_path):
    rig = _new()
    c = rig.insideout
    c.params["muscle"].uni = 0.9
    c.params["nose-hump-incr"].bi = 0.4
    path = str(tmp_path / "body.json")
    assert bpy.ops.insideout.preset_save('EXEC_DEFAULT', filepath=path) == {'FINISHED'}
    assert json.load(open(path))["values"]["muscle"] == pytest.approx(0.9)
    bpy.ops.insideout.reset(all_tabs=True)
    assert c.params["muscle"].uni == 0.5
    assert bpy.ops.insideout.preset_load('EXEC_DEFAULT', filepath=path) == {'FINISHED'}
    assert c.params["muscle"].uni == pytest.approx(0.9)
    assert c.params["nose-hump-incr"].bi == pytest.approx(0.4)


def test_reshape_speed():
    """Live preview budget: one reshape (numpy eval + mesh write) well under 100 ms."""
    from insideout.base import builder
    rig = _new()
    builder.apply_shape(rig, refit_rig=False)
    ms = min(builder.apply_shape(rig, refit_rig=False) for _ in range(3))
    assert ms < 100, ms


def test_save_and_reload(tmp_path):
    rig = _new("Saved")
    rig.insideout.params["height"].uni = 0.8
    p = str(tmp_path / "c.blend")
    bpy.ops.wm.save_as_mainfile(filepath=p)
    bpy.ops.wm.open_mainfile(filepath=p)
    rig = bpy.data.objects["Saved"]
    assert rig.insideout.is_character
    assert rig.insideout.params["height"].uni == pytest.approx(0.8)
    assert rig.insideout.body.name == "Saved_Body"


def test_squat_is_grounded():
    """The first screenshots showed the squat floating: posed feet must touch the floor."""
    rig = _new()
    body = rig.insideout.body
    for pid in ("SQUAT", "ARMS_UP", "REST"):
        bpy.ops.insideout.pose_test(pose=pid)
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        e = body.evaluated_get(dg)
        a = np.empty(len(e.data.vertices) * 3, np.float32)
        e.data.vertices.foreach_get("co", a)
        assert a.reshape(-1, 3)[:, 2].min() == pytest.approx(0.0, abs=2e-3), pid


def test_body_has_udim_uvs_for_rendering():
    from insideout.base import builder
    rig = builder.create_character(bpy.context, "U")
    me = rig.insideout.body.data
    ud = me.uv_layers.get(builder.UDIM_UV)
    assert ud is not None and ud.active_render and me.uv_layers.active == ud
    assert me.uv_layers.get("UVMap") is not None  # the MakeHuman atlas stays for MPFB-style assets
    import numpy as np
    uv = np.empty(len(me.loops) * 2, np.float32)
    ud.data.foreach_get("uv", uv)
    tiles = {1001 + int(u) + 10 * int(v) for u, v in uv.reshape(-1, 2)}
    assert tiles == {1001, 1002, 1003, 1004}
