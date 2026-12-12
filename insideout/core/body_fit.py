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


SMALL_PART = 0.15   # share of the body below which a local change counts as a small part (a hand is ~0.12)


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
                matrices: np.ndarray | None = None, reverse: float = 1.0, reverse_points: int = 20000,
                reverse_trim: float = 100.0, reverse_iterations: int = 6,
                small_reg: float = 0.0005, second_labels=None) -> SliderFit:
    """Fit slider values so the base body matches ``target``. ``use``: base vertices that take
    part (default all); leave out eyes, teeth and anything the target does not have.
    ``matrices``: (V, 4, 4) per-vertex skinning transforms from core.pose_fit, when the target
    stands in another pose; the shape is then compared posed (``vertices`` are posed too).
    ``reverse``: weight of the target-to-base matches. Base-to-target matches alone cannot
    pull a part that is too short (a fingertip inside the target's finger already lies on
    its surface); every target point also pulling its nearest base vertex can. Target
    points whose normal disagrees with that vertex's (lashes, the inside of the mouth) are
    left out, and optionally the worst ``100 - reverse_trim`` %. They run in
    ``reverse_iterations`` extra rounds after the body shape has settled, on the hands only
    (``second_labels``, default every local change with "hand" in its name): everything
    else is held, only the hand vertices and the target points nearest them take part, and
    a round moves a slider at most 0.2. Run on the whole body, this round let a real scan's
    lashes, mouth and clothing drag face and hand sliders to extremes (gate 7)."""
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
    tsub = np.arange(len(target))[::max(1, len(target) // max(reverse_points, 1))]
    use_idx = np.nonzero(use)[0]
    bfaces = base.faces() if reverse > 0 else None
    support = None
    sec = np.array([(k in second_labels) if second_labels is not None else ("hand" in k) for k in ll])
    sec_region = None
    total = iterations + (reverse_iterations if reverse > 0 else 0)
    for it in range(total):
        second = it >= iterations          # hands, ears and other small parts, both ways
        j, dist = nricp.nearest(v, target)
        nrm = tn[j]
        r = ((v - target[j]) * nrm).sum(1)                       # signed point-to-plane distance
        w = (use & (dist < max_dist)).astype(float)
        hist.append(dict(iteration=it, rms=float(np.sqrt((w * r * r).sum() / max(w.sum(), 1))),
                         matched=float(w.mean())))
        # Jacobian of r w.r.t. the parameters: n . dv/dp
        dvp = np.zeros((n, 3, len(ph)))
        for k in range(len(ph)):
            h = 0.02 if ph[k] < 0.98 else -0.02
            p2 = ph.copy()
            p2[k] += h
            dvp[:, :, k] = (evaluate(p2, lc) + t - v) / h
        jp = (dvp * nrm[:, :, None]).sum(1)
        cols = _local_columns(base, lc).reshape(n, 3, -1)
        if R is not None:                                        # offsets turn with the pose
            cols = np.einsum("vij,vjk->vik", R, cols)
        jl = (cols * nrm[:, :, None]).sum(1)
        J = np.concatenate([jp, jl, nrm], 1) * np.sqrt(w)[:, None]
        rr = r * np.sqrt(w)
        if second and sec_region is None:
            sec_region = use & (np.abs(cols[:, :, sec]).sum((1, 2)) > 1e-7)
        if second:
            J = J * sec_region[:, None]
            rr = rr * sec_region
        if second and sec_region.any():
            q = target[tsub]
            qi, qd = nricp.nearest(q, v[use_idx])
            vi = use_idx[qi]
            near_hand = sec_region[vi]
            q, qd, vi = q[near_hand], qd[near_hand], vi[near_hand]
            qn = tn[tsub][near_hand]
            rq = ((v[vi] - q) * qn).sum(1)
            vn = nricp.vertex_normals(v, bfaces)[vi]
            ok = (qd < max_dist) & ((vn * qn).sum(1) > 0.5)
            if ok.sum() > 10:
                if reverse_trim < 100:
                    ok &= np.abs(rq) <= np.percentile(np.abs(rq[ok]), reverse_trim)
                vi, qn, rq = vi[ok], qn[ok], rq[ok]
                jr = np.concatenate([(dvp[vi] * qn[:, :, None]).sum(1), (cols[vi] * qn[:, :, None]).sum(1), qn], 1)
                s = np.sqrt(reverse * max(w.sum(), 1) / len(rq))   # both directions weigh alike
                J = np.concatenate([J, jr * s])
                rr = np.concatenate([rr, rq * s])
        scale = max(w.sum(), 1) * 1e-3
        # a local change that moves only a small part (fingers, ears) is held back less: with
        # the whole body's weight on it, it could never reach the fingers. Broad ones keep
        # the full weight, so they don't take over from the body-shape sliders.
        if not second:
            regw = np.r_[np.full(len(ph), pheno_reg), np.full(len(lc), local_reg), np.zeros(3)] * scale
            prior = np.r_[ph - 0.5, lc, np.zeros(3)] * regw
        else:
            if support is None:
                support = np.clip((np.abs(cols).sum(1) > 1e-7).mean(0) / SMALL_PART, 0.1, 1.0)
            held = 1e3
            regw = np.r_[np.full(len(ph), held), np.where(sec, small_reg * support, held),
                         np.full(3, held)] * scale
            prior = np.r_[np.zeros(len(ph)), np.where(sec, lc, 0.0), np.zeros(3)] * regw
        # damped normal equations, pulled towards the neutral values (0.5 phenotypes, 0 local)
        A = J.T @ J + np.diag(regw + 1e-9)
        step = np.linalg.solve(A, -(J.T @ rr) - prior)
        if second:
            step = np.clip(step, -0.2, 0.2)
            step[:len(ph)] = 0.0
            step[len(ph):len(ph) + len(lc)][~sec] = 0.0
            step[-3:] = 0.0
        ph = np.clip(ph + step[:len(ph)], 0.0, 1.0)
        lc = np.clip(lc + step[len(ph):len(ph) + len(lc)], -1.0, 1.0)
        t = t + step[-3:]
        v = evaluate(ph, lc) + t
    j, dist = nricp.nearest(v, target)
    r = ((v - target[j]) * tn[j]).sum(1)
    w = use & (dist < max_dist)
    rms = float(np.sqrt((r[w] ** 2).mean())) if w.any() else float("nan")
    hist.append(dict(iteration=total, rms=rms, matched=float(w.mean())))
    return SliderFit(dict(zip(pl, ph.round(5).tolist())), {k: round(float(x), 5) for k, x in zip(ll, lc) if abs(x) > 1e-4},
                     v, t, rms, hist)


def fit_detail(vertices: np.ndarray, faces: np.ndarray, target: np.ndarray, target_faces: np.ndarray,
               fixed: np.ndarray | None = None, stiffness=(20.0, 8.0, 3.0, 1.0, 0.5)) -> tuple[np.ndarray, float]:
    """Non-rigid ICP from the slider fit onto the target; returns (offsets, residual)."""
    res = nricp.fit(vertices, faces, target, target_faces, align=False, fixed=fixed, stiffness=stiffness,
                    max_dist=0.05)
    return res.points - vertices, res.residual
