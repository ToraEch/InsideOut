# SPDX-License-Identifier: GPL-3.0-or-later
"""The USD character package, opened with Pixar's own USD library (usd-core)."""
import json

import numpy as np
import pytest

from insideout.core import usd_package as up

pxr = pytest.importorskip("pxr")
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdSkel, Vt  # noqa: E402


def _strip(n_rows=4):
    """A vertical strip of quads skinned to two bones (a mini arm)."""
    rows = n_rows + 1
    pts = np.array([(x, 0.0, z) for z in np.linspace(0, 1, rows) for x in (0.0, 0.1)], np.float64)
    counts = np.full(n_rows, 4)
    idx = np.array([[2 * r, 2 * r + 1, 2 * r + 3, 2 * r + 2] for r in range(n_rows)]).ravel()
    w1 = np.clip(pts[:, 2] * 2 - 0.5, 0, 1)
    ji = np.tile([0, 1], (len(pts), 1))
    jw = np.stack([1 - w1, w1], 1)
    uvs = np.stack([pts[idx, 0] * 10, pts[idx, 2]], 1)
    bind = np.stack([np.eye(4), np.eye(4)])
    bind[1, 2, 3] = 0.5  # second bone starts half way up
    sk = up.SkeletonData(joints=["upperarm.L", "lowerarm.L"], parents=[-1, 0], bind=bind)
    smile = (np.array([[0.0, 0.05, 0.0]] * 2), np.array([len(pts) - 2, len(pts) - 1]))
    mesh = up.MeshData("Body.001", pts, counts, idx, uvs=uvs, material_faces={"Skin": np.arange(n_rows)},
                       joint_indices=ji, joint_weights=jw, blend_shapes={"smile L": smile}, collider=True)
    curves = up.CurvesData("Hair", np.array([[0, 0, 1], [0, 0, 1.1], [0.1, 0, 1], [0.1, 0, 1.12]], float), np.array([2, 2]),
                           widths=np.full(4, 0.001))
    return up.CharacterData("HeroA", [mesh], sk, [up.MaterialData("Skin", (0.6, 0.45, 0.4), 0.45, subsurface=0.2)],
                            [curves], controls={"nb_wet": 0.3}, measurements={"height_cm": 100.0}, source="test")


@pytest.fixture
def published(tmp_path):
    return up.publish(_strip(), tmp_path, note="first", date="2026-12-11T00:00:00Z"), tmp_path


def test_layout_and_versions_file(published):
    pub, root = published
    assert pub.version == "hero_a_v001" and pub.number == 1 and pub.breaking == []
    vdir = root / "HeroA" / "hero_a_v001"
    assert sorted(p.name for p in vdir.iterdir()) == ["geo.usda", "groom.usda", "hero_a.usda", "looks.usda", "rig.usda"]
    data = json.loads((root / "HeroA" / "versions.json").read_text())
    assert data["format"] == up.FORMAT and data["versions"][0]["note"] == "first"


def test_stage_composes_cleanly(published):
    pub, _ = published
    stage = Usd.Stage.Open(str(pub.path))
    assert stage.GetDefaultPrim().GetPath() == Sdf.Path("/HeroA")
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert stage.GetDefaultPrim().IsA(UsdSkel.Root)
    assert not stage.GetCompositionErrors() if hasattr(stage, "GetCompositionErrors") else True
    vs = stage.GetDefaultPrim().GetVariantSets()
    assert set(vs.GetNames()) == {"lod", "outfit"}
    assert stage.GetDefaultPrim().GetAttribute("insideout:version").Get() == "hero_a_v001"
    assert stage.GetDefaultPrim().GetAttribute("insideout:measure:height_cm").Get() == 100.0


def test_mesh_round_trips(published):
    pub, _ = published
    ch = _strip()
    stage = Usd.Stage.Open(str(pub.path))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/HeroA/Geo/Body_001"))
    np.testing.assert_allclose(np.array(mesh.GetPointsAttr().Get()), ch.meshes[0].points, atol=1e-6)
    assert list(mesh.GetFaceVertexIndicesAttr().Get()) == list(ch.meshes[0].face_indices)
    st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
    assert st.GetInterpolation() == UsdGeom.Tokens.faceVarying and len(st.Get()) == len(ch.meshes[0].face_indices)
    assert mesh.GetPrim().GetAttribute("insideout:blenderName").Get() == "Body.001"


def test_skinning_matches_linear_blend(published):
    pub, _ = published
    ch = _strip()
    stage = Usd.Stage.Open(str(pub.path))
    cache = UsdSkel.Cache()
    root = UsdSkel.Root(stage.GetDefaultPrim())
    cache.Populate(root, Usd.TraverseInstanceProxies())
    bindings = cache.ComputeSkelBindings(root, Usd.TraverseInstanceProxies())
    assert len(bindings) == 1
    b = bindings[0]
    skel = b.GetSkeleton()
    assert list(skel.GetJointsAttr().Get()) == ["upperarm_L", "upperarm_L/lowerarm_L"]
    q = b.GetSkinningTargets()[0]
    # bend the second joint 90 degrees about Y at its head
    bind = ch.skeleton.bind
    rot = np.eye(4)
    rot[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    world = np.stack([bind[0], bind[1] @ rot])
    skin = [np.linalg.inv(bind[i]) for i in range(2)]
    xf = Vt.Matrix4dArray([Gf.Matrix4d((world[i] @ skin[i]).T.tolist()) for i in range(2)])
    pts = Vt.Vec3fArray([Gf.Vec3f(*p) for p in ch.meshes[0].points])
    assert q.ComputeSkinnedPoints(xf, pts)
    got = np.array(pts)
    m = ch.meshes[0]
    hom = np.c_[m.points, np.ones(len(m.points))]
    want = np.zeros_like(m.points)
    for j in range(2):
        want += m.joint_weights[:, [j]] * (hom @ (world[j] @ skin[j]).T)[:, :3]
    np.testing.assert_allclose(got, want, atol=1e-5)
    assert not np.allclose(got, m.points)  # the bend really moved the top


def test_blend_shape_and_proxy_and_material(published):
    pub, _ = published
    stage = Usd.Stage.Open(str(pub.path))
    body = stage.GetPrimAtPath("/HeroA/Geo/Body_001")
    api = UsdSkel.BindingAPI(body)
    assert list(api.GetBlendShapesAttr().Get()) == ["smile_L"]
    shape = UsdSkel.BlendShape(stage.GetPrimAtPath("/HeroA/Geo/Body_001/smile_L"))
    assert len(shape.GetOffsetsAttr().Get()) == 2
    proxy = stage.GetPrimAtPath("/HeroA/Geo/Body_001_Proxy")
    assert UsdGeom.Imageable(proxy).GetPurposeAttr().Get() == UsdGeom.Tokens.proxy
    assert proxy.GetAttribute("insideout:collider").Get() is True
    assert len(UsdGeom.Mesh(proxy).GetPointsAttr().Get()) == 10  # inherits the body
    mat, _ = UsdShade.MaterialBindingAPI(body).ComputeBoundMaterial()
    assert mat and mat.GetPrim().GetName() == "Skin"
    surf = UsdShade.Shader(stage.GetPrimAtPath("/HeroA/Looks/Skin/Surface"))
    assert surf.GetIdAttr().Get() == "UsdPreviewSurface"
    assert stage.GetPrimAtPath("/HeroA/Looks").GetAttribute("insideout:nb_wet").Get() == pytest.approx(0.3)
    hair = UsdGeom.BasisCurves(stage.GetPrimAtPath("/HeroA/Groom/Hair"))
    assert list(hair.GetCurveVertexCountsAttr().Get()) == [2, 2]


def test_new_version_keeps_old_and_flags_breaking(tmp_path):
    a = up.publish(_strip(), tmp_path, note="a")
    b = up.publish(_strip(), tmp_path, note="same body, new look")
    assert (b.number, b.breaking) == (2, [])
    assert a.path.exists() and b.path.exists()
    changed = _strip(n_rows=6)  # new topology
    changed.skeleton.joints[1] = "forearm.L"
    changed.meshes[0].blend_shapes = {}
    with pytest.raises(ValueError, match="break animation"):
        up.publish(changed, tmp_path, allow_breaking=False)
    c = up.publish(changed, tmp_path, note="retopo")
    assert c.number == 3
    text = " ".join(c.breaking)
    assert "topology" in text and "bones" in text and "face shapes" in text
    assert [v["number"] for v in up.load_versions(tmp_path / "HeroA")] == [1, 2, 3]


@pytest.mark.parametrize("breakage", ["points", "faces", "uvs", "skin", "joint", "shape", "nomesh"])
def test_invalid_characters_are_refused(tmp_path, breakage):
    ch = _strip()
    m = ch.meshes[0]
    if breakage == "points":
        m.points[0, 0] = np.nan
    elif breakage == "faces":
        m.face_indices = m.face_indices.copy()
        m.face_indices[0] = 99
    elif breakage == "uvs":
        m.uvs = m.uvs[:-1]
    elif breakage == "skin":
        m.joint_weights = m.joint_weights[:-1]
    elif breakage == "joint":
        m.joint_indices = m.joint_indices.copy()
        m.joint_indices[0, 0] = 7
    elif breakage == "shape":
        m.blend_shapes = {"x": (np.zeros((1, 3)), np.array([99]))}
    elif breakage == "nomesh":
        ch.meshes = []
    with pytest.raises(ValueError, match="cannot publish"):
        up.publish(ch, tmp_path)
    assert not (tmp_path / "HeroA" / "versions.json").exists()


def test_names_are_sanitised():
    assert up.prim_name("upperarm01.L") == "upperarm01_L"
    assert up.prim_name("3D thing") == "_3D_thing"
    assert up.unique_names(["a.b", "a b", "a_b"]) == ["a_b", "a_b_1", "a_b_2"]
    sk = up.SkeletonData(["b", "a"], [1, -1], np.stack([np.eye(4)] * 2))
    with pytest.raises(ValueError):
        up.joint_paths(sk)


def test_damaged_versions_file(tmp_path):
    d = tmp_path / "HeroA"
    d.mkdir()
    (d / "versions.json").write_text("[]")
    with pytest.raises(ValueError):
        up.publish(_strip(), tmp_path)


def test_udim_textures_in_looks(tmp_path):
    ch = _strip()
    for m in ("roughness", "albedo_detail"):
        (tmp_path / f"HeroA_{m}.1001.exr").write_bytes(b"v/1\x01")
    ch.materials[0].textures = {"roughness": (str(tmp_path / "HeroA_roughness.<UDIM>.exr"), "Non-Color"),
                                "albedo_detail": (str(tmp_path / "HeroA_albedo_detail.<UDIM>.exr"), "ACEScg")}
    pub = up.publish(ch, tmp_path)
    stage = Usd.Stage.Open(str(pub.path))
    tex = stage.GetPrimAtPath("/HeroA/Looks/Skin/Tex_roughness")
    attr = tex.GetAttribute("inputs:file")
    assert "<UDIM>" in attr.Get().path
    assert attr.GetColorSpace() == "Non-Color"
    assert stage.GetPrimAtPath("/HeroA/Looks/Skin/Tex_albedo_detail").GetAttribute("inputs:file").GetColorSpace() == "ACEScg"
    surf = UsdShade.Shader(stage.GetPrimAtPath("/HeroA/Looks/Skin/Surface"))
    src = surf.GetInput("roughness").GetConnectedSources()[0][0]
    assert src.source.GetPath() == Sdf.Path("/HeroA/Looks/Skin/Tex_roughness")


def test_textures_are_copied_into_the_version(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for t in (1001, 1002):
        (src / f"HeroA_roughness.{t}.exr").write_bytes(b"v/1\x01fake")
    ch = _strip()
    ch.materials[0].textures = {"roughness": (str(src / "HeroA_roughness.<UDIM>.exr"), "Non-Color")}
    pub = up.publish(ch, tmp_path / "out")
    copied = sorted(p.name for p in (pub.path.parent / "textures").iterdir())
    assert copied == ["HeroA_roughness.1001.exr", "HeroA_roughness.1002.exr"]
    stage = Usd.Stage.Open(str(pub.path))
    f = stage.GetPrimAtPath("/HeroA/Looks/Skin/Tex_roughness").GetAttribute("inputs:file").Get()
    assert f.path == "./textures/HeroA_roughness.<UDIM>.exr"
    missing = _strip()
    missing.materials[0].textures = {"roughness": (str(src / "nope.<UDIM>.exr"), "Non-Color")}
    with pytest.raises(ValueError, match="no files"):
        up.publish(missing, tmp_path / "out")
    assert not list((tmp_path / "out" / "HeroA").glob("*.tmp"))  # nothing half-written left behind
