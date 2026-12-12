# SPDX-License-Identifier: GPL-3.0-or-later
"""Fit to Mesh: sliders and detail from a target body."""
import os

import bpy
import numpy as np
import pytest

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "insideout", "data", "anny_base.npz")
pytestmark = pytest.mark.skipif(not os.path.exists(DATA), reason="baked base data missing")


def _char(name="HeroA"):
    assert bpy.ops.insideout.character_add(name=name) == {'FINISHED'}
    return bpy.context.view_layer.objects.active


def _target(location=(0.4, 0.1, 0.0)):
    from insideout.base import builder
    b = builder.base()
    v = b.rest_vertices({"weight": 0.75, "height": 0.35, "muscle": 0.7}, {}, symmetric=True)
    v[:, 2] -= v[:, 2].min()
    # a sculpted patch the sliders cannot make: the belly pushed out
    c = np.argmin(np.where((np.abs(v[:, 0]) < 0.02) & (np.abs(v[:, 2] - 1.0) < 0.05), v[:, 1], np.inf))
    d = np.linalg.norm(v - v[c], axis=1)
    v[:, 1] -= 0.012 * np.exp(-(d / 0.05) ** 2)
    me = builder._build_mesh("FitTarget", v)
    obj = bpy.data.objects.new("FitTarget", me)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = location
    bpy.context.view_layer.update()
    return obj, c


def test_fit_to_mesh_sets_sliders_and_detail():
    from insideout.base import builder
    from insideout.wrap import body_fit
    rig = _char()
    target, c = _target()
    rig.location = (0.4, 0.1, 0.0)        # standing where the target stands
    bpy.context.view_layer.update()
    rep = body_fit.fit(rig, target, iterations=6)
    char = rig.insideout
    assert rep["slider_rms_mm"] < 6.0, rep
    assert abs(char.params["weight"].uni - 0.75) < 0.15
    assert abs(char.params["muscle"].uni - 0.7) < 0.15
    keys = char.body.data.shape_keys.key_blocks
    assert body_fit.FIT_KEY in keys and keys[body_fit.FIT_KEY].value == 1.0
    n = len(char.body.data.vertices)
    a, k = np.empty(n * 3, np.float32), np.empty(n * 3, np.float32)
    keys[0].data.foreach_get("co", a)
    keys[body_fit.FIT_KEY].data.foreach_get("co", k)
    off = (k - a).reshape(-1, 3)
    assert off[c, 1] < -0.004, off[c]                 # the belly comes forward
    assert rep["detail_mm"] < rep["slider_rms_mm"] + 0.5
    assert rep["target_to_fit_mm"] < 3.0, rep
    # the detail survives a slider change
    char.params["height"].uni = 0.6
    builder.apply_shape(rig)
    keys[0].data.foreach_get("co", a)
    keys[body_fit.FIT_KEY].data.foreach_get("co", k)
    np.testing.assert_allclose((k - a).reshape(-1, 3)[c], off[c], atol=1e-5)


def test_operator_and_clear():
    rig = _char("HeroB")
    target, _ = _target((0.0, 0.0, 0.0))
    rig.insideout.fit_target = target
    bpy.context.view_layer.objects.active = rig
    assert bpy.ops.insideout.body_fit(detail=False) == {'FINISHED'}
    keys = rig.insideout.body.data.shape_keys
    assert keys is None or "IO_Fit" not in keys.key_blocks
    rig.insideout.fit_target = None
    assert not bpy.ops.insideout.body_fit.poll()


def test_bad_target_is_refused():
    from insideout.wrap import body_fit
    rig = _char("HeroC")
    with pytest.raises(ValueError):
        body_fit.fit(rig, rig.insideout.body)
    me = bpy.data.meshes.new("Empty")
    obj = bpy.data.objects.new("EmptyTarget", me)
    bpy.context.scene.collection.objects.link(obj)
    with pytest.raises(ValueError):
        body_fit.fit(rig, obj)


def test_fit_matches_a_posed_target():
    from insideout.base import builder
    from insideout.core import pose_fit as pf
    from insideout.wrap import body_fit
    rig = _char("HeroB")
    b = builder.base()
    p = {"weight": 0.75, "muscle": 0.7}
    v = b.rest_vertices(p, {}, symmetric=True)
    heads, _ = b.rest_bones(p, {}, symmetric=True)
    lab = b.bone_labels
    G = pf.bone_transforms(heads, b.arrays["bone_parents"],
                           {lab.index("upperarm01.L"): np.array([0.0, 0.35, 0.0]),
                            lab.index("lowerleg01.R"): np.array([0.3, 0.0, 0.0])})
    v = pf.pose(v, pf.skin_matrices(G, *b.skin()))
    me = builder._build_mesh("PosedTarget", v)
    obj = bpy.data.objects.new("PosedTarget", me)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    plain = body_fit.fit(rig, obj, iterations=5, detail=False, pose=False)
    rep = body_fit.fit(rig, obj, iterations=5, detail=True, pose=True)
    assert rep["posed"], rep
    assert rep["slider_rms_mm"] < 0.6 * plain["slider_rms_mm"], (rep, plain)
    assert rep["pose_deg"]["upperarm01.L"] > 10.0, rep["pose_deg"]
    assert abs(rig.insideout.params["weight"].uni - 0.75) < 0.15
    # the detail key stays in the rest pose: no arm-sized offsets
    keys = rig.insideout.body.data.shape_keys.key_blocks
    n = len(rig.insideout.body.data.vertices)
    a, k = np.empty(n * 3, np.float32), np.empty(n * 3, np.float32)
    keys[0].data.foreach_get("co", a)
    keys[body_fit.FIT_KEY].data.foreach_get("co", k)
    assert np.percentile(np.linalg.norm((k - a).reshape(-1, 3), axis=1), 99) < 0.02
