# SPDX-License-Identifier: GPL-3.0-or-later
"""Non-rigid fitting: alignment, smooth deformation, landmarks."""
import numpy as np
import pytest

from insideout.core import nricp


def uv_sphere(nu=24, nv=16):
    """Quad sphere (poles as triangles padded with -1)."""
    pts = [(0, 0, 1)]
    for i in range(1, nv):
        th = np.pi * i / nv
        for j in range(nu):
            ph = 2 * np.pi * j / nu
            pts.append((np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)))
    pts.append((0, 0, -1))
    pts = np.array(pts, float)
    faces = []
    ring = lambda i, j: 1 + (i - 1) * nu + (j % nu)  # noqa: E731
    for j in range(nu):
        faces.append([0, ring(1, j), ring(1, j + 1), -1])
    for i in range(1, nv - 1):
        for j in range(nu):
            faces.append([ring(i, j), ring(i + 1, j), ring(i + 1, j + 1), ring(i, j + 1)])
    last = len(pts) - 1
    for j in range(nu):
        faces.append([ring(nv - 1, j + 1), ring(nv - 1, j), last, -1])
    return pts, np.array(faces)


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def test_similarity_recovers_a_transform():
    rng = np.random.default_rng(0)
    p = rng.normal(size=(50, 3))
    r = rot("z", 30) @ rot("x", -20)
    q = 1.7 * p @ r.T + (0.3, -1.0, 2.0)
    s, rr, t = nricp.similarity(p, q)
    assert s == pytest.approx(1.7)
    np.testing.assert_allclose(rr, r, atol=1e-9)
    np.testing.assert_allclose(nricp.apply(s, rr, t, p), q, atol=1e-9)
    # a reflection is never returned
    assert np.linalg.det(nricp.similarity(p, p * (-1, 1, 1))[1]) > 0


def test_edges_and_normals():
    pts, faces = uv_sphere(8, 6)
    e = nricp.edges_of(faces)
    assert (e[:, 0] < e[:, 1]).all() and len(np.unique(e, axis=0)) == len(e)
    v, f = len(pts), len(faces)
    assert v - len(e) + f == 2  # Euler characteristic of a sphere
    n = nricp.vertex_normals(pts, faces)
    assert ((n * pts).sum(1) > 0.95).all()  # outward


def test_nearest_matches_brute_force():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(300, 3)), rng.normal(size=(500, 3))
    j, d = nricp.nearest(a, b, chunk=64)
    full = np.linalg.norm(a[:, None] - b[None], axis=2)
    np.testing.assert_array_equal(j, full.argmin(1))
    np.testing.assert_allclose(d, full.min(1), atol=1e-9)


def test_fit_sphere_onto_moved_ellipsoid():
    src, faces = uv_sphere()
    r = rot("z", 25)
    tgt = (src * (1.3, 0.8, 1.05)) @ r.T * 0.2 + (0.5, -0.2, 1.4)
    # landmarks: the poles and two equator points
    lms = [(i, tgt[i]) for i in (0, len(src) - 1, 1 + 8 * 24, 1 + 8 * 24 + 6)]
    res = nricp.fit(src, faces, tgt, faces, landmarks=lms)
    size = 0.2 * 1.3
    assert res.residual < 0.01 * size
    # vertices land near their true homologues (not just on the surface)
    err = np.linalg.norm(res.points - tgt, axis=1)
    assert np.median(err) < 0.1 * size  # within a quarter of the vertex spacing
    assert res.history and res.history[-1]["matched"] > 0.9


def test_fixed_vertices_follow_their_neighbours():
    src, faces = uv_sphere()
    tgt = src * 1.2
    fixed = np.arange(1, 25)  # the first ring
    res = nricp.fit(src, faces, tgt, faces, fixed=fixed, align=False)
    # fixed vertices had no data term but were carried outward with the rest
    rad = np.linalg.norm(res.points[fixed], axis=1)
    assert (rad > 1.1).all()
