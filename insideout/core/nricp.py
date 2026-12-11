# SPDX-License-Identifier: GPL-3.0-or-later
"""Non-rigid fitting of one mesh onto another surface, numpy only.

Used to fit a template (the ICT face, a scanned head, a garment block) onto a
target surface. Written from the papers, not from any library:

* similarity / rigid alignment: Umeyama 1991 (least-squares rotation, scale, shift);
* non-rigid ICP: per-vertex displacements kept smooth by a membrane term over
  the template's edges, with stiffness lowered step by step (the annealing of
  Amberg, Romdhani and Vetter 2007, "Optimal Step Nonrigid ICP"), point-to-plane
  data terms and landmark pairs, correspondences rejected on distance and normal
  disagreement. Each step is a sparse SPD system solved by matrix-free conjugate
  gradients, so no SciPy is needed (Blender's Python has none)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- geometry helpers


def edges_of(faces: np.ndarray) -> np.ndarray:
    """Unique undirected edges of a face array (rows may be padded with -1)."""
    faces = np.asarray(faces)
    e = []
    k = faces.shape[1]
    for i in range(k):
        a, b = faces[:, i], faces[:, (i + 1) % k]
        # padded rows: close the polygon at its last real corner
        if k == 4:
            b = np.where(b < 0, faces[:, 0], b)
        ok = (a >= 0) & (b >= 0) & (a != b)
        e.append(np.stack([a[ok], b[ok]], 1))
    e = np.concatenate(e)
    e.sort(1)
    return np.unique(e, axis=0)


def vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    faces = np.asarray(faces)
    n = np.zeros_like(points, dtype=float)
    k = faces.shape[1]
    for i in range(1, k - 1):
        a, b, c = faces[:, 0], faces[:, i], faces[:, i + 1]
        ok = (b >= 0) & (c >= 0)
        a, b, c = a[ok], b[ok], c[ok]
        fn = np.cross(points[b] - points[a], points[c] - points[a])
        for idx in (a, b, c):
            np.add.at(n, idx, fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def nearest(query: np.ndarray, points: np.ndarray, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Index of and distance to the nearest of ``points`` for every query point (chunked brute force)."""
    idx = np.empty(len(query), np.int64)
    dist = np.empty(len(query))
    p2 = (points ** 2).sum(1)
    for s in range(0, len(query), chunk):
        q = query[s:s + chunk]
        d2 = (q ** 2).sum(1)[:, None] - 2 * q @ points.T + p2[None, :]
        j = d2.argmin(1)
        idx[s:s + chunk] = j
        dist[s:s + chunk] = np.sqrt(np.maximum(d2[np.arange(len(q)), j], 0.0))
    return idx, dist


def similarity(src: np.ndarray, dst: np.ndarray, weights=None, scale: bool = True):
    """Umeyama: (s, R, t) minimising sum w |s R src + t - dst|^2."""
    w = np.ones(len(src)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    ms, md = w @ src, w @ dst
    a, b = src - ms, dst - md
    cov = (b * w[:, None]).T @ a
    u, sig, vt = np.linalg.svd(cov)
    d = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[2] = -1
    r = u @ np.diag(d) @ vt
    var = (w * (a ** 2).sum(1)).sum()
    s = float((sig * d).sum() / var) if scale and var > 0 else 1.0
    t = md - s * r @ ms
    return s, r, t


def apply(s, r, t, p):
    return s * p @ r.T + t


# ---------------------------------------------------------------- the fit


@dataclass
class Result:
    points: np.ndarray                 # fitted template vertices
    similarity: tuple                  # (s, R, t) of the initial alignment
    residual: float                    # median point-to-plane distance to the target after the fit (metres)
    history: list = field(default_factory=list)


def _cg(apply_a, b, x0, iters=200, tol=1e-8):
    x = x0.copy()
    r = b - apply_a(x)
    p = r.copy()
    rs = (r * r).sum(0)
    for _ in range(iters):
        ap = apply_a(p)
        alpha = rs / np.maximum((p * ap).sum(0), 1e-30)
        x += p * alpha
        r -= ap * alpha
        rs_new = (r * r).sum(0)
        if np.all(rs_new < tol ** 2 * max(1.0, float((b * b).sum()))):
            break
        p = r + p * (rs_new / np.maximum(rs, 1e-30))
        rs = rs_new
    return x


def fit(src: np.ndarray, src_faces: np.ndarray, tgt: np.ndarray, tgt_faces: np.ndarray,
        landmarks: list[tuple[int, np.ndarray]] = (), stiffness=(50.0, 20.0, 8.0, 3.0, 1.0),
        iters_per_step: int = 4, max_dist: float | None = None, max_angle_deg: float = 60.0,
        fixed: np.ndarray | None = None, align: bool = True, landmark_weight: float = 10.0,
        scale: bool = True) -> Result:
    """Fit template ``src`` onto surface ``tgt``.

    ``landmarks``: (template vertex, target position) pairs; they drive the initial
    similarity alignment and pull throughout. ``fixed``: template vertices that only
    follow their neighbours (no data term, e.g. inner mouth parts). ``max_dist``:
    correspondences farther than this are ignored (default 10% of the target's size)."""
    src = np.asarray(src, float)
    tgt = np.asarray(tgt, float)
    n = len(src)
    lm_i = np.array([i for i, _ in landmarks], np.int64)
    lm_p = np.array([p for _, p in landmarks], float).reshape(-1, 3)
    if align and len(lm_i) >= 3:
        sim = similarity(src[lm_i], lm_p, scale=scale)
    elif align:
        sim = (1.0, np.eye(3), tgt.mean(0) - src.mean(0))
    else:
        sim = (1.0, np.eye(3), np.zeros(3))
    x0 = apply(*sim, src)
    size = float(np.linalg.norm(tgt.max(0) - tgt.min(0)))
    max_dist = 0.1 * size if max_dist is None else max_dist
    e = edges_of(src_faces)
    deg = np.bincount(e.ravel(), minlength=n).astype(float)
    tn = vertex_normals(tgt, tgt_faces)
    use = np.ones(n, bool)
    if fixed is not None:
        use[np.asarray(fixed)] = False
    d = np.zeros_like(x0)
    hist = []
    cos_max = np.cos(np.radians(max_angle_deg))

    def lap(v):
        out = deg[:, None] * v
        np.subtract.at(out, e[:, 0], v[e[:, 1]])
        np.subtract.at(out, e[:, 1], v[e[:, 0]])
        return out

    for alpha in stiffness:
        for _ in range(iters_per_step):
            x = x0 + d
            sn = vertex_normals(x, src_faces)
            j, dist = nearest(x, tgt)
            nrm = tn[j]
            # point-to-plane target: slide the nearest vertex's tangent plane under x
            off = ((x - tgt[j]) * nrm).sum(1)
            c = x - off[:, None] * nrm
            w = (use & (dist < max_dist) & ((sn * nrm).sum(1) > cos_max)).astype(float)
            wl = np.zeros(n)
            tl = np.zeros_like(x0)
            if len(lm_i):
                np.add.at(wl, lm_i, landmark_weight)
                np.add.at(tl, lm_i, landmark_weight * (lm_p - x0[lm_i]))
            diag = w + wl
            rhs = w[:, None] * (c - x0) + tl

            def a_op(v, diag=diag, alpha=alpha):
                return diag[:, None] * v + alpha * lap(v)

            d = _cg(a_op, rhs, d)
            hist.append(dict(stiffness=alpha, matched=float(w.mean()),
                             median=float(np.median(np.abs(off[w > 0]))) if w.any() else float("nan")))
    out = x0 + d
    j, dist = nearest(out, tgt)
    plane = np.abs(((out - tgt[j]) * tn[j]).sum(1))
    m = use & (dist < max_dist)
    return Result(out, sim, float(np.median(plane[m])) if m.any() else float("nan"), hist)
