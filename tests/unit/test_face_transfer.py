# SPDX-License-Identifier: GPL-3.0-or-later
"""ICT face shapes on the base head: data, closest points, fit and transfer."""
import numpy as np
import pytest

from insideout.core import face_transfer as ft
from insideout.core import udim
from insideout.core.anny_eval import DEFAULT_DATA, AnnyBase

needs_data = pytest.mark.skipif(not (DEFAULT_DATA.exists() and ft.DATA.exists()), reason="baked data missing")


def test_arkit_names():
    assert ft.arkit_name("eyeBlink_L") == "eyeBlinkLeft"
    assert ft.arkit_name("mouthSmile_R") == "mouthSmileRight"
    assert ft.arkit_name("jawOpen") == "jawOpen"


def test_components_and_triangles():
    faces = np.array([[0, 1, 2, 3], [4, 5, 6, -1], [1, 7, 8, 2]])
    comps = ft.components(faces, 10)
    assert [len(c) for c in comps] == [6, 3, 1]  # vertex 9 is alone
    tris = ft.triangles(faces)
    assert len(tris) == 5 and (tris >= 0).all()


def test_closest_points_match_brute_force():
    rng = np.random.default_rng(3)
    # a bumpy grid surface
    n = 12
    x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    z = 0.1 * np.sin(x * 6) * np.cos(y * 5)
    verts = np.c_[x.ravel(), y.ravel(), z.ravel()]
    quads = np.array([[i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j]
                      for i in range(n - 1) for j in range(n - 1)])
    tris = ft.triangles(quads)
    q = np.c_[rng.uniform(0.05, 0.95, (200, 2)), rng.uniform(-0.2, 0.2, 200)]
    t, b, d = ft.closest_points(q, verts, tris)
    p = (b[:, :, None] * verts[tris[t]]).sum(1)
    np.testing.assert_allclose(np.linalg.norm(p - q, axis=1), d, atol=1e-9)
    assert (b >= -1e-9).all() and np.allclose(b.sum(1), 1)
    # brute force over every triangle
    a, bb, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    for i in range(0, 200, 17):
        bar = ft._closest_on_triangles(np.repeat(q[i:i + 1], len(tris), 0), a, bb, c)
        pts = bar[:, :1] * a + bar[:, 1:2] * bb + bar[:, 2:] * c
        assert d[i] <= np.linalg.norm(pts - q[i], axis=1).min() + 1e-6


def test_closest_on_triangle_regions():
    a, b, c = np.array([[0.0, 0, 0]]), np.array([[1.0, 0, 0]]), np.array([[0.0, 1, 0]])
    for p, want in (((0.2, 0.2, 1.0), (0.2, 0.2, 0)), ((-1.0, -1, 0), (0, 0, 0)), ((2.0, -0.5, 0), (1, 0, 0)),
                    ((0.5, -1.0, 0), (0.5, 0, 0)), ((1.0, 1.0, 0), (0.5, 0.5, 0)), ((-1.0, 0.5, 0), (0, 0.5, 0))):
        bar = ft._closest_on_triangles(np.array([p]), a, b, c)
        got = bar[0, 0] * a[0] + bar[0, 1] * b[0] + bar[0, 2] * c[0]
        np.testing.assert_allclose(got, want, atol=1e-12)


def test_carry_moves_with_neighbours():
    old = np.random.default_rng(0).normal(size=(50, 3))
    new = old + (0.1, 0.0, -0.2)
    q = old[:5] * 0.9
    np.testing.assert_allclose(ft.carry(old, new, q), q + (0.1, 0.0, -0.2), atol=1e-12)


def test_load_rejects_bad_files(tmp_path):
    p = tmp_path / "bad.npz"
    p.write_bytes(b"not a zip")
    with pytest.raises(ValueError):
        ft.IctFace.load(p)
    with pytest.raises(FileNotFoundError):
        ft.IctFace.load(tmp_path / "missing.npz")


def test_find_head_needs_eyes():
    faces = np.array([[0, 1, 2, 3]])
    with pytest.raises(ValueError):
        ft.find_head(np.zeros((4, 3)), faces, np.array([True]))


@pytest.fixture(scope="module")
def fitted():
    ict = ft.IctFace.load()
    b = AnnyBase.load()
    bones, w = b.skin()
    vb = bones[np.arange(len(bones)), w.argmax(1)]
    packed, ids, regions = udim.layout(b.faces(), b.arrays["uv"], b.arrays["face_uv"], vb, b.bone_labels)
    on_head = np.array([regions[i] == "head" for i in ids])
    v = b.rest_vertices()
    h = ft.find_head(v, b.faces(), on_head)
    fit = ft.fit_face(ict, v[h.vertices], h.faces, h.anchors, stiffness=(50.0, 10.0, 2.0))
    return ict, v, h, fit


@needs_data
def test_model_data(fitted):
    ict, *_ = fitted
    assert len(ict.expression_names) == 53 and ict.expressions.shape[1:] == ict.neutral.shape
    assert ict.skin_count == 11248 and len(ict.landmarks) == 68
    # Anny frame: the nose points to -Y, the face is about 18 cm wide
    assert ict.neutral[ict.nose_tip, 1] < ict.neutral[:9409, 1].mean()
    assert 0.15 < np.ptp(ict.neutral[:9409, 0]) < 0.22


@needs_data
def test_fit_and_transfer_on_the_base_head(fitted):
    ict, v, h, fit = fitted
    assert len(h.inner) > 100
    assert h.anchors["eye_l"][0] > 0 > h.anchors["eye_r"][0]
    assert 0.9 < fit.similarity[0] < 1.1            # ICT's head is about the base head's size
    assert fit.residual < 0.001
    # eyeballs stay round after fitting (rigid parts)
    sl = ict.part("eyeball_l")
    np.testing.assert_allclose(np.ptp(fit.points[sl], 0), np.ptp(ict.neutral[sl], 0) * 1.0, rtol=0.05)
    shapes = ft.transfer(ict, fit, v[h.vertices], names=["jawOpen", "eyeBlink_L", "mouthSmile_R"])
    assert set(shapes) == {"jawOpen", "eyeBlinkLeft", "mouthSmileRight"}
    hv = v[h.vertices]
    jaw = np.linalg.norm(shapes["jawOpen"], axis=1)
    assert 0.02 < jaw.max() < 0.06 and shapes["jawOpen"][jaw.argmax(), 2] < 0
    blink = np.linalg.norm(shapes["eyeBlinkLeft"], axis=1)
    assert hv[blink.argmax(), 0] > 0.01             # the character's left eye
    smile = np.linalg.norm(shapes["mouthSmileRight"], axis=1)
    assert hv[smile.argmax(), 0] < 0
    # the back of the skull does not move
    back = hv[:, 1] > hv[:, 1].max() - 0.03
    assert jaw[back].max() == 0.0
