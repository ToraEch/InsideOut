# SPDX-License-Identifier: GPL-3.0-or-later
"""AI view painting, numpy half: guides, projection back onto UDIM texels, fill, delight.

The round trip uses a known 3D colour field as the 'painting': if each view is
painted with the field, projecting the views back must rebuild the field on the
head tile."""
import time

import numpy as np
import pytest

from insideout.core import udim
from insideout.core import viewpaint as vp
from insideout.core.anny_eval import DEFAULT_DATA, AnnyBase

needs_base = pytest.mark.skipif(not DEFAULT_DATA.exists(), reason="baked base data missing")
RES = 160


def field(p):
    """A smooth colour field over space (stand-in for what the model paints)."""
    return np.stack([0.5 + 0.4 * np.sin(p[:, 0] * 40), 0.5 + 0.4 * np.cos(p[:, 2] * 35),
                     0.5 + 0.3 * np.sin(p[:, 1] * 30 + p[:, 2] * 20)], 1)


@pytest.fixture(scope="module")
def head():
    b = AnnyBase.load()
    bones, weights = b.skin()
    vb = bones[np.arange(len(bones)), weights.argmax(1)]
    packed, ids, regions = udim.layout(b.faces(), b.arrays["uv"], b.arrays["face_uv"], vb, b.bone_labels)
    pts = b.rest_vertices()
    fuv = b.arrays["face_uv"]
    on_head = np.array([regions[i] == "head" for i in ids])
    faces, fuv_h = b.faces()[on_head], fuv[on_head]
    hp = pts[np.unique(faces)]
    center = (hp.min(0) + hp.max(0)) / 2
    return pts, faces, fuv_h, packed.uv, center


def test_look_at_and_projection():
    v = vp.View("t", vp.look_at((0, -2, 0), (0, 0, 0)), 2.0, (100, 100))
    x, y, z = v.project(np.array([[0.0, 0, 0], [0.5, 0, 0.5]]))
    assert (x[0], y[0], z[0]) == pytest.approx((50, 50, 2))
    assert x[1] > 50 and y[1] < 50  # +X is to the right, +Z up on screen
    np.testing.assert_allclose(v.position, (0, -2, 0), atol=1e-12)


def test_raster_depth_order():
    # two squares, the nearer one must win
    pts = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1],
                    [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]], float)
    faces = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    v = vp.View("t", vp.look_at((0, -4, 0), (0, 0, 0)), 2.0, (64, 64))
    g = vp.guides(pts, faces, None, v)
    tris, src = vp.triangulate(faces)
    assert src[g.tri[32, 32]] == 1 and src[g.tri[32, 4]] == 0 if g.tri[32, 4] >= 0 else True
    assert g.depth_img[32, 32] > g.depth_img[32, 8]  # near is brighter
    assert g.lines_img.max() == 1.0


@needs_base
def test_guides_are_sane(head):
    pts, faces, _, _, center = head
    v = vp.orbit_views(center, 0.45, ("front",), size=(96, 96))[0]
    g = vp.guides(pts, faces, None, v)
    assert 0.15 < g.mask.mean() < 0.9  # the head fills a good part of the frame
    # normals face the camera: camera-space z component is positive on visible pixels
    assert (g.normal_img[g.mask][:, 2] > 0.5).mean() > 0.95


@needs_base
def test_round_trip_rebuilds_the_painting(head):
    pts, faces, fuv, uv, center = head
    t0 = time.perf_counter()
    tx = vp.texels(pts, faces, fuv, uv, 1001, RES)
    assert tx.mask.mean() > 0.3
    views = vp.orbit_views(center, 0.45, size=(160, 160))
    painted = []
    for v in views:
        g = vp.guides(pts, faces, None, v)
        tris, _ = vp.triangulate(faces)
        img = np.zeros(g.mask.shape + (3,))
        m = g.mask
        surf = (g.bary[m][:, :, None] * pts[tris[g.tri[m]]]).sum(1)
        img[m] = field(surf)
        painted.append((g, img))
    col, wt = vp.project(tx, painted)
    seen = wt > 0
    coverage = seen[tx.mask].mean()
    assert coverage > 0.85, coverage
    truth = field(tx.pos[seen])
    err = np.abs(col[seen] - truth)
    assert np.median(err) < 0.02 and np.percentile(err, 95) < 0.12
    filled = vp.fill(col, seen, tx.mask)
    # unseen texels (mouth interior, eyeballs, deep folds) get plausible neighbour colours
    assert (np.abs(filled[tx.mask] - field(tx.pos[tx.mask])) < 0.35).mean() > 0.9
    assert np.isfinite(filled).all() and (filled[tx.mask].sum(1) > 0).all()
    assert time.perf_counter() - t0 < 120


def test_fill_spreads_inside_region_only():
    col = np.zeros((20, 20, 3))
    known = np.zeros((20, 20), bool)
    col[5, 5] = (1, 0, 0)
    known[5, 5] = True
    region = np.zeros((20, 20), bool)
    region[2:10, 2:10] = True
    out = vp.fill(col, known, region)
    assert np.allclose(out[region], (1, 0, 0))
    assert np.allclose(out[15, 15], 0)  # far outside the island stays empty (only 4 texels of bleed)
    assert np.allclose(out[11, 5], (1, 0, 0))  # bleed just past the edge


def test_delight_removes_a_light_gradient_and_keeps_detail():
    rng = np.random.default_rng(1)
    h = w = 128
    detail = 0.5 + 0.1 * rng.standard_normal((h, w, 1)).repeat(3, 2)
    light = np.linspace(0.4, 1.6, w)[None, :, None]
    lit = detail * light
    mask = np.ones((h, w), bool)
    out = vp.delight(lit, mask, radius=12)
    lum = lambda im: im @ np.array([0.2126, 0.7152, 0.0722])  # noqa: E731
    left, right = lum(out[:, 10:30]).mean(), lum(out[:, -30:-10]).mean()
    assert abs(left - right) / max(left, right) < 0.1  # gradient gone (was 4x)
    hp = lambda im: im - vp._blur(im, mask, 4)  # noqa: E731
    corr = np.corrcoef(hp(out)[..., 0].ravel(), hp(detail)[..., 0].ravel())[0, 1]
    assert corr > 0.8  # pores and freckles survive


def test_framing_keeps_everything_in_view():
    rng = np.random.default_rng(3)
    pts = rng.uniform(-0.1, 0.1, (500, 3)) + (0.0, 0.0, 1.5)
    c, r = vp.framing(pts)
    for v in vp.orbit_views(c, r, size=(64, 64)):
        x, y, z = v.project(pts)
        assert (x > 0).all() and (x < 64).all() and (y > 0).all() and (y < 64).all() and (z > 0).all()


def test_srgb_to_acescg_keeps_white_and_black():
    img = np.array([[[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]])
    out = vp.srgb_to_acescg(img)
    np.testing.assert_allclose(out[0, 0], 1.0, atol=2e-3)
    np.testing.assert_allclose(out[0, 1], 0.0)
    np.testing.assert_allclose(out[0, 2], 0.214, atol=2e-3)


def test_to_detail_modes():
    col = np.full((4, 4, 3), (0.6, 0.3, 0.2))
    col[0, 0] = (1.2, 0.3, 0.2)  # a red freckle
    mask = np.ones((4, 4), bool)
    mask[3, 3] = False
    d = vp.to_detail(col, mask)
    np.testing.assert_allclose(d[1, 1], 1.0, atol=1e-9)  # typical skin is 1: tone left to melanin/blood
    assert d[0, 0, 0] > 1.5 and np.allclose(d[3, 3], 1.0)
    d2 = vp.to_detail(col, mask, albedo=(0.6, 0.3, 0.2))
    np.testing.assert_allclose(d2[1, 1], 1.0)
    assert d2.max() <= 2.0


@needs_base
def test_bake_tile_end_to_end(head):
    pts, faces, fuv, uv, _ = head
    on = vp.tile_faces(fuv, uv, 1001)
    assert on.all()  # the fixture's faces are the head region
    c, r = vp.framing(pts[np.unique(faces)])
    tris, _ = vp.triangulate(faces)
    painted = []
    for v in vp.orbit_views(c, r, size=(128, 128)):
        g = vp.guides(pts, faces, None, v)
        img = np.zeros(g.mask.shape + (3,))
        m = g.mask
        img[m] = field((g.bary[m][:, :, None] * pts[tris[g.tri[m]]]).sum(1))
        painted.append((g, img))
    b = vp.bake_tile(pts, faces, fuv, uv, 1001, 96, painted)
    assert b.coverage > 0.8
    assert b.detail.shape == (96, 96, 3) and np.isfinite(b.detail).all()
    assert 0.0 <= b.detail.min() and b.detail.max() <= 2.0
    # normalised to the best-seen skin, so the tile as a whole sits near 1 (the test field varies)
    np.testing.assert_allclose(np.median(b.detail[b.texels.mask], 0), 1.0, atol=0.15)
    assert np.allclose(b.detail[~b.texels.mask & (b.detail.sum(-1) == 3.0)], 1.0)


@needs_base
def test_delight_view_removes_studio_light(head):
    pts, faces, _, _, center = head
    v = vp.orbit_views(center, 0.45, ("front",), size=(96, 96))[0]
    g = vp.guides(pts, faces, None, v)
    m = g.mask
    n = g.normal_img[m] * 2 - 1
    light = np.clip(n @ np.array([0.6, 0.5, 0.62]), 0, 1) * 0.8 + 0.25   # key from the upper left
    albedo = np.full(m.shape + (3,), (0.6, 0.45, 0.4))
    yy, xx = np.nonzero(m)
    albedo[yy[::37], xx[::37]] = (0.3, 0.15, 0.1)                       # a few freckles
    img = np.zeros(m.shape + (3,))
    img[m] = albedo[m] * light[:, None]
    out = vp.delight_view(img, g)
    lit_spread = np.std(img[m][:, 0]) / img[m][:, 0].mean()
    out_spread = np.std(out[m][:, 0]) / out[m][:, 0].mean()
    assert out_spread < 0.5 * lit_spread
    # freckles stay darker than their surroundings
    fr = out[yy[::37], xx[::37], 0]
    assert np.median(fr) < 0.7 * np.median(out[m][:, 0])


@needs_base
def test_project_matches_view_exposure_and_prefers_the_facing_view(head):
    pts, faces, fuv, uv, center = head
    tx = vp.texels(pts, faces, fuv, uv, 1001, 96)
    tris, _ = vp.triangulate(faces)
    painted = []
    for k, v in enumerate(vp.orbit_views(center, 0.45, ("front", "profile_l", "profile_r"), size=(128, 128))):
        g = vp.guides(pts, faces, None, v)
        img = np.zeros(g.mask.shape + (3,))
        m = g.mask
        img[m] = field((g.bary[m][:, :, None] * pts[tris[g.tri[m]]]).sum(1)) * (1.0 if k == 0 else 1.4)
        painted.append((g, img))
    col, wt = vp.project(tx, painted)
    seen = wt > 0
    err = np.abs(col[seen] - field(tx.pos[seen]))
    assert np.median(err) < 0.03       # the 1.4x brighter profiles were matched back
    col2, _ = vp.project(tx, painted, match=False)
    assert np.median(np.abs(col2[seen] - field(tx.pos[seen]))) > np.median(err)


@needs_base
def test_confidence_fades_where_no_view_looks_straight(head):
    pts, faces, fuv, uv, center = head
    c, r = vp.framing(pts[np.unique(faces)])
    tx = vp.texels(pts, faces, fuv, uv, 1001, 96)
    front = [(vp.guides(pts, faces, None, v), None) for v in vp.orbit_views(c, r, ("front",), size=(128, 128))]
    conf = vp.confidence(tx, front, neck=0.0, soften=0)
    m = tx.mask
    facing_front = -tx.nrm[m][:, 1]                       # the base faces -Y
    got = conf[m]
    assert np.median(got[facing_front > 0.9]) == 1.0          # (teeth and eyes behind the lips are hidden)
    assert got[facing_front < 0.3].max() == 0.0          # never stretched past ~70 degrees
    assert ((0 <= conf) & (conf <= 1)).all() and (conf[~m] == 0).all()
    # the neck fade: the lowest texels get nothing even when seen head-on
    allv = [(vp.guides(pts, faces, None, v), None) for v in vp.orbit_views(c, r, size=(128, 128))]
    conf = vp.confidence(tx, allv, neck=0.03, soften=0)
    z = tx.pos[m][:, 2]
    assert conf[m][z < z.min() + 0.002].max() < 0.1
