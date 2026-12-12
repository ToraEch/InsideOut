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
    h = np.zeros((res, res))
    r_tx = max(p.radius / texel_m, 0.5)
    k = int(np.ceil(3 * r_tx * 1.6))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    for (y, x), s in zip(pts, rng.uniform(0.6, 1.6, len(pts))):
        iy, ix = int(y), int(x)
        w = 1.0 if density is None else float(density[min(iy, res - 1), min(ix, res - 1)])
        if w <= 0:
            continue
        rr = r_tx * s * (0.5 + 0.5 * w)
        blob = -p.depth * w * np.exp(-((yy + iy - y) ** 2 + (xx + ix - x) ** 2) / (2 * rr * rr))
        y0, x0 = iy - k, ix - k
        ys, xs = slice(max(y0, 0), min(y0 + 2 * k + 1, res)), slice(max(x0, 0), min(x0 + 2 * k + 1, res))
        by, bx = slice(ys.start - y0, ys.stop - y0), slice(xs.start - x0, xs.stop - x0)
        h[ys, xs] = np.minimum(h[ys, xs], blob[by, bx])
    return h


def furrow_edges(res: int, texel_m: float, f: Furrows = Furrows(), seed: int = 0, angles_map=None):
    """Seed points and the edges between them (index pairs) of the wrinkle network.
    ``angles_map``: optional (res, res, 2) degrees, the two directions per texel."""
    rng = np.random.default_rng(seed)
    pts = _points(res, f.spacing / texel_m, 0.8, rng)
    edges = set()
    tol = np.radians(f.tolerance)
    k = f.neighbours
    # nearest neighbours by grid bucketing
    cell = f.spacing / texel_m * 2.5
    keys = np.floor(pts / cell).astype(int)
    buckets: dict = {}
    for i, kk in enumerate(map(tuple, keys)):
        buckets.setdefault(kk, []).append(i)
    for i, (y, x) in enumerate(pts):
        ky, kx = keys[i]
        cand = [j for dy in (-1, 0, 1) for dx in (-1, 0, 1) for j in buckets.get((ky + dy, kx + dx), ()) if j != i]
        if not cand:
            continue
        c = np.array(cand)
        d = pts[c] - pts[i]
        dist = np.hypot(d[:, 0], d[:, 1])
        order = np.argsort(dist)[:k]
        if angles_map is None:
            a1, a2 = np.radians(f.angles)
        else:
            a1, a2 = np.radians(angles_map[min(int(y), res - 1), min(int(x), res - 1)])
        for o in order:
            ang = np.arctan2(d[o, 0], d[o, 1])              # UV angle: x is u, y is v (rows)
            for a in (a1, a2):
                diff = np.abs((ang - a + np.pi / 2) % np.pi - np.pi / 2)  # undirected
                if diff < tol:
                    edges.add((min(i, c[o]), max(i, c[o])))
                    break
    return pts, np.array(sorted(edges), int).reshape(-1, 2)


def furrows(res: int, texel_m: float, f: Furrows = Furrows(), density=None, seed: int = 0,
            angles_map=None) -> np.ndarray:
    """(res, res) height in metres: V grooves along the network's edges."""
    pts, edges = furrow_edges(res, texel_m, f, seed, angles_map)
    h = np.zeros((res, res))
    half = max(f.width / texel_m / 2, 0.75)
    rng = np.random.default_rng(seed + 1)
    for (a, b), s in zip(edges, rng.uniform(0.5, 1.3, len(edges))):
        pa, pb = pts[a], pts[b]
        lo = np.floor(np.minimum(pa, pb) - half - 1).astype(int)
        hi = np.ceil(np.maximum(pa, pb) + half + 1).astype(int)
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, res - 1)
        if (hi < lo).any():
            continue
        yy, xx = np.mgrid[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1]
        q = np.stack([yy + 0.5, xx + 0.5], -1)
        ab = pb - pa
        t = np.clip(((q - pa) @ ab) / max(ab @ ab, 1e-9), 0, 1)
        dist = np.linalg.norm(q - (pa + t[..., None] * ab), axis=-1)
        w = 1.0 if density is None else density[yy, xx]
        g = -f.depth * s * w * np.clip(1 - dist / half, 0, 1)
        h[yy, xx] = np.minimum(h[yy, xx], g)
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
