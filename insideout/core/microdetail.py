# SPDX-License-Identifier: GPL-3.0-or-later
"""Procedural skin micro-detail: pores and the fine wrinkle network, as height maps.

Methods, from the papers (no code or data reused):

* **Wrinkle network** after the graph model of skin microstructure (Disney Research,
  "Skin Microstructure Deformation with Displacement Map Convolution", Nagano et al. 2015,
  and the earlier cross-hatched furrow models): seed points are scattered, each joined to
  its nearest neighbours whose direction lies close to one of two dominant furrow
  directions; the edges are drawn as shallow V grooves. Two directions at roughly 60 to
  90 degrees give the diamond pattern of real skin; their angle and depth vary by region.
* **Pores**: jittered points (blue-noise spacing) drawn as small Gaussian pits whose
  radius and density vary by region (large on the nose and cheeks, faint on the lids).

Everything is in texel space of one UDIM tile with an optional per-texel ``region``
weighting, so the same code covers face and body. Outputs: height (metres, negative =
into the skin), plus helpers for a tangent-space normal map and a cavity map."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Furrows:
    spacing: float = 0.0006        # metres between seed points (fine furrows are 0.2-1 mm apart)
    angles: tuple = (35.0, 115.0)  # degrees in UV, the two dominant furrow directions
    tolerance: float = 25.0        # degrees an edge may stray from its direction
    depth: float = 40e-6           # metres (fine furrows: ~20-60 microns)
    width: float = 0.00012         # metres, full width of the groove at the surface
    neighbours: int = 6


@dataclass
class Pores:
    spacing: float = 0.0009        # metres between pores
    radius: float = 0.00011        # metres
    depth: float = 30e-6           # metres
    jitter: float = 0.4            # 0..1 of the spacing


def _points(res: int, spacing_tx: float, jitter: float, rng) -> np.ndarray:
    """Jittered-grid points in texel units (a cheap blue noise)."""
    n = max(int(res / spacing_tx), 1)
    g = (np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2) + 0.5) * (res / n)
    return g + rng.uniform(-0.5, 0.5, g.shape) * jitter * (res / n)


def pores(res: int, texel_m: float, p: Pores = Pores(), density=None, seed: int = 0) -> np.ndarray:
    """(res, res) height in metres. ``density``: optional (res, res) 0..1 weight (pore size
    and depth scale with it; 0 = no pores)."""
    rng = np.random.default_rng(seed)
    pts = _points(res, p.spacing / texel_m, p.jitter, rng)
    size = rng.uniform(0.6, 1.6, len(pts))
    h = np.zeros((res, res))
    r_tx = max(p.radius / texel_m, 0.5)
    k = int(np.ceil(3 * r_tx * 1.6))
    iy, ix = pts[:, 0].astype(int), pts[:, 1].astype(int)
    w = np.ones(len(pts)) if density is None else density[np.minimum(iy, res - 1), np.minimum(ix, res - 1)]
    on = w > 0
    pts, size, iy, ix, w = pts[on], size[on], iy[on], ix[on], w[on]
    rr = r_tx * size * (0.5 + 0.5 * w)
    for dy in range(-k, k + 1):                    # every pore at once, one window offset at a time
        for dx in range(-k, k + 1):
            py, px = iy + dy, ix + dx
            inside = (py >= 0) & (py < res) & (px >= 0) & (px < res)
            val = -p.depth * w * np.exp(-((py - pts[:, 0]) ** 2 + (px - pts[:, 1]) ** 2) / (2 * rr * rr))
            np.minimum.at(h, (py[inside], px[inside]), val[inside])
    return h


def furrow_edges(res: int, texel_m: float, f: Furrows = Furrows(), seed: int = 0, angles_map=None):
    """Seed points and the edges between them (index pairs) of the wrinkle network.
    ``angles_map``: optional (res, res, 2) degrees, the two directions per texel.

    The seeds lie on a jittered grid, so each one's near neighbours are among the grid
    cells two steps around it: all of them are compared at once (vectorised)."""
    rng = np.random.default_rng(seed)
    pts = _points(res, f.spacing / texel_m, 0.8, rng)
    n = int(round(np.sqrt(len(pts))))
    if n * n != len(pts) or n < 2:
        return pts, np.zeros((0, 2), int)
    P = pts.reshape(n, n, 2)
    idx = np.arange(n * n).reshape(n, n)
    offs = [(di, dj) for di in range(-2, 3) for dj in range(-2, 3) if (di, dj) != (0, 0)]
    D = np.full((len(offs), n, n), np.inf)
    J = np.full((len(offs), n, n), -1)
    for o, (di, dj) in enumerate(offs):
        ys = slice(max(-di, 0), n - max(di, 0))
        xs = slice(max(-dj, 0), n - max(dj, 0))
        yd = slice(max(di, 0), n - max(-di, 0))
        xd = slice(max(dj, 0), n - max(-dj, 0))
        d = P[yd, xd] - P[ys, xs]
        D[o, ys, xs] = np.hypot(d[..., 0], d[..., 1])
        J[o, ys, xs] = idx[yd, xd]
    k = min(f.neighbours, len(offs))
    near = np.argpartition(D, k - 1, axis=0)[:k]                          # (k, n, n)
    nj = np.take_along_axis(J, near, 0).reshape(k, -1)
    ni = np.broadcast_to(idx.reshape(1, -1), nj.shape)
    ok = nj >= 0
    a_i, a_j = ni[ok], nj[ok]
    d = pts[a_j] - pts[a_i]
    ang = np.arctan2(d[:, 0], d[:, 1])                                    # UV angle: x is u, y is v (rows)
    if angles_map is None:
        a1 = np.full(len(a_i), np.radians(f.angles[0]))
        a2 = np.full(len(a_i), np.radians(f.angles[1]))
    else:
        yy = np.minimum(pts[a_i, 0].astype(int), res - 1)
        xx = np.minimum(pts[a_i, 1].astype(int), res - 1)
        a1, a2 = np.radians(angles_map[yy, xx, 0]), np.radians(angles_map[yy, xx, 1])
    tol = np.radians(f.tolerance)

    def undirected(x):
        return np.abs((x + np.pi / 2) % np.pi - np.pi / 2)
    keep = (undirected(ang - a1) < tol) | (undirected(ang - a2) < tol)
    e = np.sort(np.stack([a_i[keep], a_j[keep]], 1), 1)
    return pts, np.unique(e, axis=0).reshape(-1, 2)


def furrows(res: int, texel_m: float, f: Furrows = Furrows(), density=None, seed: int = 0,
            angles_map=None) -> np.ndarray:
    """(res, res) height in metres: V grooves along the network's edges. Each edge is
    sampled every quarter texel and the samples splat a V profile into their texel window
    (np.minimum.at), all edges at once."""
    pts, edges = furrow_edges(res, texel_m, f, seed, angles_map)
    h = np.zeros((res, res))
    if not len(edges):
        return h
    half = max(f.width / texel_m / 2, 0.75)
    rng = np.random.default_rng(seed + 1)
    scale = rng.uniform(0.5, 1.3, len(edges))
    pa, pb = pts[edges[:, 0]], pts[edges[:, 1]]
    m = np.maximum(np.ceil(np.linalg.norm(pb - pa, axis=1) / 0.25).astype(int), 1) + 1
    ei = np.repeat(np.arange(len(edges)), m)
    t = (np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)) / np.repeat(m - 1, m)
    q = pa[ei] + (pb - pa)[ei] * t[:, None]                               # (samples, 2) texel coords
    amp = f.depth * scale[ei]
    if density is not None:
        yy = np.clip(q[:, 0].astype(int), 0, res - 1)
        xx = np.clip(q[:, 1].astype(int), 0, res - 1)
        amp = amp * density[yy, xx]
    r = int(np.ceil(half)) + 1
    base = np.floor(q).astype(int)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            py, px = base[:, 0] + dy, base[:, 1] + dx
            inside = (py >= 0) & (py < res) & (px >= 0) & (px < res)
            dist = np.hypot(py + 0.5 - q[:, 0], px + 0.5 - q[:, 1])
            val = -amp * np.clip(1 - dist / half, 0, 1)
            sel = inside & (val < 0)
            np.minimum.at(h, (py[sel], px[sel]), val[sel])
    return h


def normal_map(height: np.ndarray, texel_m: float) -> np.ndarray:
    """Tangent-space normal map (0..1 encoded, +Y up in the image) from a height map in metres."""
    gy, gx = np.gradient(height, texel_m)
    n = np.stack([-gx, gy, np.ones_like(height)], -1)     # image rows run down: flip v
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


def cavity(height: np.ndarray, depth: float) -> np.ndarray:
    """1 on the surface, towards 0 at the bottom of the deepest grooves."""
    return np.clip(1.0 + height / max(depth, 1e-12), 0.0, 1.0)


def skin(res: int, texel_m: float, seed: int = 0, pore_density=None, furrow_density=None,
         angles_map=None, pores_cfg: Pores = Pores(), furrows_cfg: Furrows = Furrows()) -> np.ndarray:
    """Pores and furrows together (the deeper of the two wins at each texel)."""
    return np.minimum(pores(res, texel_m, pores_cfg, pore_density, seed),
                      furrows(res, texel_m, furrows_cfg, furrow_density, seed + 7, angles_map))
