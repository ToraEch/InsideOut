# SPDX-License-Identifier: GPL-3.0-or-later
"""Procedural pores and wrinkle network."""
import numpy as np
import pytest

from insideout.core import microdetail as md

TX = 0.0001   # 0.1 mm texels


def test_pores_density_and_depth():
    p = md.Pores(spacing=0.001, radius=0.0001, depth=30e-6)
    h = md.pores(128, TX, p, seed=1)
    assert h.max() == 0.0 and -31e-6 < h.min() < -20e-6
    pits = (h < -0.8 * 30e-6 * 0.6)
    # about one pore per 1 mm x 1 mm: 128 texels = 12.8 mm -> ~160 pores
    pad = np.pad(h, 1, constant_values=0)
    nb = np.stack([pad[1 + dy:129 + dy, 1 + dx:129 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                   if dy or dx])
    n = int(((h < -5e-6) & (h < nb.min(0))).sum())   # one local minimum per pit
    assert 100 < n < 230, n
    assert pits.any()


def test_pores_follow_density_map():
    dens = np.zeros((96, 96))
    dens[:, 48:] = 1.0
    h = md.pores(96, TX, md.Pores(spacing=0.0008), density=dens, seed=2)
    assert np.abs(h[:, :44]).max() < 1e-9 and h[:, 52:].min() < -1e-5


def test_furrow_network_follows_its_two_directions():
    f = md.Furrows(spacing=0.0008, angles=(30.0, 120.0), tolerance=15.0)
    pts, edges = md.furrow_edges(200, TX, f, seed=3)
    assert len(edges) > len(pts) * 0.8          # a connected-looking network, not a scatter
    d = pts[edges[:, 1]] - pts[edges[:, 0]]
    ang = np.degrees(np.arctan2(d[:, 0], d[:, 1])) % 180
    near = lambda a: np.minimum(np.abs(ang - a), 180 - np.abs(ang - a)) < 15.0 + 1e-6  # noqa: E731
    assert (near(30) | near(120)).all()
    assert near(30).mean() > 0.25 and near(120).mean() > 0.25


def test_furrows_heights_and_maps():
    f = md.Furrows(spacing=0.0008, depth=40e-6, width=0.0003)
    h = md.furrows(128, TX, f, seed=4)
    assert h.max() == 0.0 and -60e-6 < h.min() < -15e-6
    assert 0.05 < (h < -1e-6).mean() < 0.6       # grooves, not a flood
    n = md.normal_map(h, TX)
    v = n * 2 - 1
    np.testing.assert_allclose(np.linalg.norm(v, axis=-1), 1.0, atol=1e-6)
    assert v[..., 2].min() > 0.2                   # micro-detail stays gentle
    c = md.cavity(h, 40e-6)
    assert c.max() == 1.0 and c.min() >= 0.0 and c.min() < 0.6


def test_angles_map_and_skin_mix():
    am = np.zeros((96, 96, 2))
    am[..., 0], am[..., 1] = 0.0, 90.0
    pts, edges = md.furrow_edges(96, TX, md.Furrows(spacing=0.0008, tolerance=10.0), seed=5, angles_map=am)
    d = pts[edges[:, 1]] - pts[edges[:, 0]]
    ang = np.degrees(np.arctan2(d[:, 0], d[:, 1])) % 180
    assert (np.minimum(ang % 90, 90 - ang % 90) < 10.0 + 1e-6).all()
    s = md.skin(64, TX, seed=6)
    assert s.shape == (64, 64) and s.max() <= 0.0 and s.min() < 0
    assert np.array_equal(md.skin(64, TX, seed=6), s)          # deterministic per seed


def test_edge_cases():
    assert md.pores(8, TX, md.Pores(spacing=1.0)).shape == (8, 8)
    pts, edges = md.furrow_edges(8, TX, md.Furrows(spacing=1.0))
    assert edges.shape == (0, 2)
    with pytest.raises(ValueError):
        md.normal_map(np.zeros((1, 1)), TX)
