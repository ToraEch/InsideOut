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
    # eyeballs stay round (rigid, uniformly scaled) and take the base eyeball's size and front
    sl = ict.part("eyeball_l")
    k = fit.part_scale["eyeball_l"]
    np.testing.assert_allclose(np.ptp(fit.points[sl], 0), np.ptp(ict.neutral[sl], 0) * k, rtol=0.05)
    p = fit.points[sl]
    assert np.linalg.norm(p - p.mean(0), axis=1).mean() == pytest.approx(h.anchors["eye_l_radius"], rel=1e-6)
    assert p[:, 1].min() == pytest.approx(h.anchors["eye_l_front"], abs=1e-9)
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


def test_eye_uv_and_lip_seam():
    from insideout.core import face_transfer as _  # noqa: F401  (keeps the import order of the module)
    pytest.importorskip("bpy")
    from insideout.wrap import face
    # a unit sphere: the front pole maps to the centre, the equator to radius 0.5
    th = np.linspace(0, np.pi, 30)
    ph = np.linspace(0, 2 * np.pi, 30)
    T, P = np.meshgrid(th, ph)
    pts = np.stack([np.sin(T) * np.cos(P), -np.cos(T), np.sin(T) * np.sin(P)], -1).reshape(-1, 3)
    uv = face.eye_uv(pts, np.zeros(3), 1.0)
    r = np.linalg.norm(uv - 0.5, axis=1)
    front = pts[:, 1] < -0.999
    assert np.allclose(r[front], 0, atol=1e-6)
    assert (r <= 0.5 + 1e-9).all() and np.allclose(r[pts[:, 1] > 0.01], 0.5)
    # mouth lining: an enclosed bag behind the lips is found, the outer skin is not
    def sphere(c, r, n=24):
        th, ph = np.linspace(0.05, np.pi - 0.05, n), np.linspace(0, 2 * np.pi, n, endpoint=False)
        T, P = np.meshgrid(th, ph, indexing="ij")
        v = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3) * r + c
        i = np.arange(n * n).reshape(n, n)
        q = np.stack([i[:-1, :], i[:-1, np.r_[1:n, 0]], i[1:, np.r_[1:n, 0]], i[1:, :]], -1).reshape(-1, 4)
        return v, q
    vo, fo = sphere(np.zeros(3), 0.1)
    vi, fi = sphere(np.array([0.0, -0.07, 0.0]), 0.01)
    v = np.vstack([vo, vi])
    f = np.vstack([fo, fi + len(vo)])
    got = face.mouth_interior(v, f, 0.0, -0.1)
    assert len(got) and (got >= len(fo)).all()
    assert len(got) > 0.5 * len(fi)


def test_relax_pinches_closes_corner_slivers():
    # a strip of quads; vertices 1 and 4 sit 0.5 mm apart but move 10 mm apart
    v = np.array([[0, 0, 0], [0.01, 0, 0], [0.02, 0, 0], [0, 0, 0.0005], [0.01, 0, 0.0005], [0.02, 0, 0.0005],
                  [0, 0, 0.01], [0.01, 0, 0.01], [0.02, 0, 0.01]], float)
    f = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]])
    d = np.zeros_like(v)
    d[[3, 4, 5, 6, 7, 8], 2] = 0.01
    out = ft.relax_pinches(v, f, {"open": d}, min_edge=0.001)["open"]
    gap0 = abs(d[4, 2] - d[1, 2])
    assert abs(out[4, 2] - out[1, 2]) < 0.5 * gap0
    np.testing.assert_allclose(ft.relax_pinches(v, f, {"x": d}, min_edge=1e-5)["x"], d)   # nothing pinched
    np.testing.assert_allclose(ft.relax_pinches(v, f, {"x": d}, region=np.zeros(9, bool))["x"], d)


def test_mouth_interior_ignores_its_own_bent_quad():
    pytest.importorskip("bpy")
    from insideout.wrap import face
    # one strongly bent quad of outer skin in front of nothing: never enclosed by itself
    v = np.array([[-0.01, -0.09, -0.01], [0.01, -0.09, -0.01], [0.01, -0.08, 0.01], [-0.01, -0.093, 0.01]])
    f = np.array([[0, 1, 2, 3]])
    assert len(face.mouth_interior(v, f, 0.0, -0.1)) == 0


def test_opening_centre_finds_the_pupil_hole():
    # a UV sphere facing -Y with a hole cut off-centre at the front
    n_lat, n_lon = 24, 48
    th = np.linspace(0, np.pi, n_lat + 1)
    ph = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    pts = np.stack([np.sin(T) * np.cos(P), -np.cos(T), np.sin(T) * np.sin(P)], -1).reshape(-1, 3) * 0.012
    quads = []
    for i in range(n_lat):
        for j in range(n_lon):
            a, b = i * n_lon + j, i * n_lon + (j + 1) % n_lon
            quads.append([a, b, b + n_lon, a + n_lon])
    quads = np.array(quads)
    hole_at = np.array([0.003, -0.0116, 0.0])
    keep = np.linalg.norm(pts[quads].mean(1) - hole_at, axis=1) > 0.0025
    c = ft.opening_centre(pts, quads[keep], np.zeros(3))
    assert c is not None and np.linalg.norm(c[[0, 2]] - hole_at[[0, 2]]) < 0.0008, c
    assert ft.opening_centre(pts, quads, np.zeros(3)) is None          # closed: no hole
    tris = np.full((len(quads[keep]), 4), -1)
    tris[:, :3] = quads[keep][:, :3]                                    # -1 padded rows work too
    assert ft.opening_centre(pts, tris, np.zeros(3)) is not None


def _grid(x0, x1, z0, z1, y, n=12):
    xs, zs = np.linspace(x0, x1, n), np.linspace(z0, z1, n)
    X, Z = np.meshgrid(xs, zs)
    pts = np.stack([X.ravel(), np.full(X.size, y), Z.ravel()], 1)
    quads = [[i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j]
             for i in range(n - 1) for j in range(n - 1)]
    return pts, np.array(quads)


def test_eye_showing_and_close_lids():
    r = 0.012
    c = np.zeros(3)
    # two lids in front of the eye: upper covers z > 2 mm, lower z < -2 mm, a slit between
    up, uq = _grid(-0.02, 0.02, 0.002, 0.02, -0.015)
    lo, lq = _grid(-0.02, 0.02, -0.02, -0.002, -0.015)
    verts = np.concatenate([up, lo])
    faces = np.concatenate([uq, lq + len(up)])
    gap = ft.eye_showing(verts, faces, c, r)
    assert len(gap) > 0 and (np.abs(gap[:, 2]) <= 0.0021).all()
    assert len(ft.eye_showing(verts, np.zeros((0, 4), int), c, r)) > len(gap)   # nothing covers it
    # a blink shape that brings the lids only part way: close_lids finishes it
    d = np.zeros_like(verts)
    d[:len(up)][up[:, 2] < 0.006, 2] = -0.001
    out = ft.close_lids(verts, faces, {"eyeBlinkLeft": d, "jawOpen": d * 0},
                        {"eye_l": c, "eye_l_radius": r})
    assert len(ft.eye_showing(verts + out["eyeBlinkLeft"], faces, c, r)) < len(gap)
    assert np.array_equal(out["jawOpen"], d * 0)
    # no anchors for that eye: unchanged
    same = ft.close_lids(verts, faces, {"eyeBlinkRight": d}, {"eye_l": c})
    assert np.array_equal(same["eyeBlinkRight"], d)


def _shell(r, n_lat=20, n_lon=40, hole=None):
    th = np.linspace(0, np.pi, n_lat + 1)
    ph = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    pts = np.stack([np.sin(T) * np.cos(P), -np.cos(T), np.sin(T) * np.sin(P)], -1).reshape(-1, 3) * r
    quads = np.array([[i * n_lon + j, i * n_lon + (j + 1) % n_lon, (i + 1) * n_lon + (j + 1) % n_lon,
                       (i + 1) * n_lon + j] for i in range(n_lat) for j in range(n_lon)])
    if hole is not None:
        quads = quads[np.linalg.norm(pts[quads].mean(1) - hole, axis=1) > 0.003]
    return pts, quads


def test_pupil_opening_counts_ray_crossings():
    hole = np.array([0.0015, -0.0105, -0.0005])
    a, af = _shell(0.0105, hole=hole)          # iris shell with an opening
    b, bf = _shell(0.0095, hole=hole * 0.0095 / 0.0105)
    o, of = _shell(0.012)                       # clear outer cornea shell, closed
    pts = np.concatenate([a, b, o])
    faces = np.concatenate([af, bf + len(a), of + len(a) + len(b)])
    got = ft.pupil_opening(pts, faces, np.zeros(3), 0.012)
    assert got is not None and np.linalg.norm(got[[0, 2]] - hole[[0, 2]]) < 0.001, got
    assert ft.pupil_opening(o, of, np.zeros(3), 0.012) is None                  # no opening
    assert ft.pupil_opening(o, of[:0], np.zeros(3), 0.012) is None              # nothing at all
