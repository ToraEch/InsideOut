# SPDX-License-Identifier: GPL-3.0-or-later
"""Fit the base body to a target mesh (a scan, a sculpt, a character from another tool).

Two stages, both numpy only:

1. **Sliders.** Gauss-Newton over Anny's 11 phenotypes and 254 local changes, so the
   result is still an ordinary InsideOut character the artist can keep editing.
   Correspondences are closest points on the target (point-to-plane), re-found every
   iteration; local changes are pulled gently towards 0 so only the ones the target asks
   for move. Phenotype columns of the Jacobian come from finite differences (11 body
   evaluations); local changes are linear blend shapes, so their columns are exact.
2. **Detail.** Non-rigid ICP (core.nricp) takes the slider fit the rest of the way;
   the difference is returned as per-vertex offsets (a shape key in Blender).

The target must stand roughly in the base's A-pose, feet on the floor, facing -Y."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import nricp


@dataclass
class SliderFit:
    phenotypes: dict
    local_changes: dict
    vertices: np.ndarray            # fitted body, including the shift
    shift: np.ndarray               # where the target stands relative to the base (m)
    rms: float                      # point-to-plane RMS distance to the target (m)
    history: list = field(default_factory=list)


def _local_columns(base, values: np.ndarray) -> np.ndarray:
    """(V*3, L) exact derivative of the vertices w.r.t. each local change at its current value."""
    a = base.arrays
    off, idx, dl = a["local_offsets"], a["local_idx"], a["local_delta"]
    n = base.vertex_count
    cols = np.zeros((n * 3, len(values)))
    for i, v in enumerate(values):
        pos, neg = 2 * i, 2 * i + 1
        col = np.zeros((n, 3))
        sp = slice(off[pos], off[pos + 1])
        sn = slice(off[neg], off[neg + 1])
        if v > 0:
            np.add.at(col, idx[sp], dl[sp])
        elif v < 0:
            np.add.at(col, idx[sn], -dl[sn])
        else:  # at zero: the average of both one-sided slopes
            np.add.at(col, idx[sp], 0.5 * dl[sp])
            np.add.at(col, idx[sn], -0.5 * dl[sn])
        cols[:, i] = col.ravel()
    return cols


def fit_sliders(base, target: np.ndarray, target_faces: np.ndarray, phenotypes=None, local_changes=None,
                iterations: int = 10, use: np.ndarray | None = None, local_reg: float = 0.02,
                pheno_reg: float = 0.002, max_dist: float = 0.08, symmetric: bool = True, shift=None,
                matrices: np.ndarray | None = None) -> SliderFit:
    """Fit slider values so the base body matches ``target``. ``use``: base vertices that take
    part (default all); leave out eyes, teeth and anything the target does not have.
    ``matrices``: (V, 4, 4) per-vertex skinning transforms from core.pose_fit, when the target
    stands in another pose; the shape is then compared posed (``vertices`` are posed too)."""
    pl = list(base.phenotype_labels)
    ll = list(base.local_change_labels)
    ph = np.array([float((phenotypes or {}).get(k, 0.5)) for k in pl])
    lc = np.array([float((local_changes or {}).get(k, 0.0)) for k in ll])
    tn = nricp.vertex_normals(target, target_faces)
    n = base.vertex_count
    use = np.ones(n, bool) if use is None else np.asarray(use, bool)

    R = None if matrices is None else matrices[:, :3, :3]

    def evaluate(ph, lc):
        v = base.rest_vertices(dict(zip(pl, ph)), {k: v for k, v in zip(ll, lc) if v}, symmetric=symmetric)
        if R is None:
            return v
        return np.einsum("vij,vj->vi", R, v) + matrices[:, :3, 3]

    hist = []
    t = np.zeros(3) if shift is None else np.asarray(shift, float).copy()  # where the target stands
    v = evaluate(ph, lc) + t
    for it in range(iterations):
        j, dist = nricp.nearest(v, target)
        nrm = tn[j]
        r = ((v - target[j]) * nrm).sum(1)                       # signed point-to-plane distance
        w = (use & (dist < max_dist)).astype(float)
        hist.append(dict(iteration=it, rms=float(np.sqrt((w * r * r).sum() / max(w.sum(), 1))),
                         matched=float(w.mean())))
        # Jacobian of r w.r.t. the parameters: n . dv/dp
        jp = np.zeros((n, len(ph)))
        for k in range(len(ph)):
            h = 0.02 if ph[k] < 0.98 else -0.02
            p2 = ph.copy()
            p2[k] += h
            jp[:, k] = ((evaluate(p2, lc) + t - v) / h * nrm).sum(1)
        cols = _local_columns(base, lc).reshape(n, 3, -1)
        if R is not None:                                        # offsets turn with the pose
            cols = np.einsum("vij,vjk->vik", R, cols)
        jl = (cols * nrm[:, :, None]).sum(1)
        J = np.concatenate([jp, jl, nrm], 1) * np.sqrt(w)[:, None]
        rr = r * np.sqrt(w)
        scale = max(w.sum(), 1) * 1e-3
        regw = np.r_[np.full(len(ph), pheno_reg), np.full(len(lc), local_reg), np.zeros(3)] * scale
        # damped normal equations, pulled towards the neutral values (0.5 phenotypes, 0 local)
        A = J.T @ J + np.diag(regw + 1e-9)
        prior = np.r_[ph - 0.5, lc, np.zeros(3)] * regw
        step = np.linalg.solve(A, -(J.T @ rr) - prior)
        ph = np.clip(ph + step[:len(ph)], 0.0, 1.0)
        lc = np.clip(lc + step[len(ph):len(ph) + len(lc)], -1.0, 1.0)
        t = t + step[-3:]
        v = evaluate(ph, lc) + t
    j, dist = nricp.nearest(v, target)
    r = ((v - target[j]) * tn[j]).sum(1)
    w = use & (dist < max_dist)
    rms = float(np.sqrt((r[w] ** 2).mean())) if w.any() else float("nan")
    hist.append(dict(iteration=iterations, rms=rms, matched=float(w.mean())))
    return SliderFit(dict(zip(pl, ph.round(5).tolist())), {k: round(float(x), 5) for k, x in zip(ll, lc) if abs(x) > 1e-4},
                     v, t, rms, hist)


def fit_detail(vertices: np.ndarray, faces: np.ndarray, target: np.ndarray, target_faces: np.ndarray,
               fixed: np.ndarray | None = None, stiffness=(20.0, 8.0, 3.0, 1.0, 0.5)) -> tuple[np.ndarray, float]:
    """Non-rigid ICP from the slider fit onto the target; returns (offsets, residual)."""
    res = nricp.fit(vertices, faces, target, target_faces, align=False, fixed=fixed, stiffness=stiffness,
                    max_dist=0.05)
    return res.points - vertices, res.residual
