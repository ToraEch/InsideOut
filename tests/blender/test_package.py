# SPDX-License-Identifier: GPL-3.0-or-later
"""Publishing characters as USD packages from Blender, and reading them back."""
import os

import bpy
import numpy as np
import pytest

import cc4_fixture
from insideout import cli
from insideout.core import usd_package as up
from insideout.wrap import package

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "insideout", "data", "anny_base.npz")
needs_base = pytest.mark.skipif(not os.path.exists(DATA), reason="baked base data missing")


def _char():
    assert bpy.ops.insideout.character_add(name="HeroA") == {'FINISHED'}
    return bpy.context.view_layer.objects.active


@needs_base
def test_insideout_body_gathers_completely():
    rig = _char()
    ch = package.gather(rig)
    assert up.validate(ch) == []
    body = ch.meshes[0]
    assert len(body.points) == 13718 and body.collider
    assert len(ch.skeleton.joints) == 104
    assert body.joint_indices.shape[0] == 13718
    np.testing.assert_allclose(body.joint_weights.sum(1), 1.0, atol=1e-5)
    assert body.uvs.shape == (len(body.face_indices), 2)
    assert ch.measurements["height_cm"] == pytest.approx(162.6, abs=0.5)
    # bind matrices sit where Blender's bones are
    head = rig.data.bones["head"]
    i = ch.skeleton.joints.index("head")
    np.testing.assert_allclose(ch.skeleton.bind[i][:3, 3], rig.matrix_world @ head.head_local, atol=1e-5)


@needs_base
def test_publish_operator_and_versions(tmp_path):
    rig = _char()
    assert bpy.ops.insideout.package_publish(directory=str(tmp_path), note="first") == {'FINISHED'}
    rig.insideout.params["muscle"].uni = 0.9  # reshaping keeps topology and bones: not breaking
    assert bpy.ops.insideout.package_publish(directory=str(tmp_path), note="stronger") == {'FINISHED'}
    vs = up.load_versions(tmp_path / "HeroA")
    assert [v["version"] for v in vs] == ["hero_a_v001", "hero_a_v002"]
    assert vs[1]["breaking"] == []


@needs_base
def test_strict_publish_refuses_renamed_bone(tmp_path):
    rig = _char()
    bpy.ops.insideout.package_publish(directory=str(tmp_path))
    rig.data.bones["head"].name = "head_renamed"
    with pytest.raises(RuntimeError, match="break animation"):
        bpy.ops.insideout.package_publish(directory=str(tmp_path), allow_breaking=False)
    assert bpy.ops.insideout.package_publish(directory=str(tmp_path), allow_breaking=True) == {'FINISHED'}


def test_cc4_character_with_face_shapes_and_groom(tmp_path):
    rig = cc4_fixture.build("HeroA")
    bpy.context.view_layer.objects.active = rig
    body = bpy.data.objects["CC_Base_Body"]
    if body.data.shape_keys is None:
        body.shape_key_add(name="Basis")
    k = body.shape_key_add(name="Mouth_Smile_L")
    k.data[0].co.z += 0.01
    assert bpy.ops.insideout.lookdev_rebuild() == {'FINISHED'}  # makes brows and groom curves
    ch = package.gather(rig)
    assert up.validate(ch) == []
    b = next(m for m in ch.meshes if m.name == "CC_Base_Body")
    assert b.collider and "Mouth_Smile_L" in b.blend_shapes
    assert not any(m.name.startswith(package.HELPER_PREFIXES) for m in ch.meshes)
    assert ch.controls.get("nb_wet") is not None
    pub = up.publish(ch, tmp_path)
    assert pub.path.exists()


def test_cli_publish(tmp_path):
    cc4_fixture.build("HeroA")
    rep = cli.main(["publish", "--rig", "HeroA", "--out", str(tmp_path), "--note", "cli"])
    assert rep["version"] == "hero_a_v001"
    with pytest.raises(SystemExit, match="no object"):
        cli.main(["publish", "--rig", "Nobody", "--out", str(tmp_path)])


def test_publish_needs_meshes():
    arm = bpy.data.objects.new("Bare", bpy.data.armatures.new("Bare"))
    bpy.context.scene.collection.objects.link(arm)
    with pytest.raises(ValueError, match="no meshes"):
        package.gather(arm)


@needs_base
def test_blender_reimports_the_package(tmp_path):
    """Blender's own USD importer reads our package back: same mesh, a skeleton."""
    _char()
    pub = package.publish(bpy.context.view_layer.objects.active, str(tmp_path))
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.wm.usd_import(filepath=str(pub.path))
    meshes = [o for o in bpy.data.objects if o.type == 'MESH' and o.data.get("insideout:collider") is None]
    arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']
    assert any(len(o.data.vertices) == 13718 for o in meshes)
    assert arms and len(arms[0].data.bones) == 104
    body = max(meshes, key=lambda o: len(o.data.vertices))
    co = np.empty(len(body.data.vertices) * 3)
    body.data.vertices.foreach_get("co", co)
    h = co.reshape(-1, 3)
    mw = np.array(body.matrix_world)
    z = (np.c_[h, np.ones(len(h))] @ mw.T)[:, 2]
    assert z.max() - z.min() == pytest.approx(1.626, abs=0.01)  # metres, Z up survived


@needs_base
def test_real_body_package_skins_at_rest_with_pixar_usd(tmp_path):
    """Pixar's USD library skins the published body; at the bind pose every point stays put."""
    pxr = pytest.importorskip("pxr")
    from pxr import Usd, UsdSkel  # noqa: F401
    rig = _char()
    pub = package.publish(rig, str(tmp_path))
    stage = pxr.Usd.Stage.Open(str(pub.path))
    root = pxr.UsdSkel.Root(stage.GetDefaultPrim())
    cache = pxr.UsdSkel.Cache()
    cache.Populate(root, pxr.Usd.TraverseInstanceProxies())
    (binding,) = cache.ComputeSkelBindings(root, pxr.Usd.TraverseInstanceProxies())
    targets = binding.GetSkinningTargets()
    assert len(targets) == 2  # body and its collision proxy
    q = next(t for t in targets if not t.GetPrim().GetName().endswith("_Proxy"))
    skel_q = cache.GetSkelQuery(binding.GetSkeleton())
    xf = skel_q.ComputeSkinningTransforms(pxr.Usd.TimeCode.Default())
    pts = pxr.UsdGeom.Mesh(q.GetPrim()).GetPointsAttr().Get()
    rest = np.array(pts)
    assert q.ComputeSkinnedPoints(xf, pts)
    np.testing.assert_allclose(np.array(pts), rest, atol=1e-4)
