# SPDX-License-Identifier: GPL-3.0-or-later
"""Pose the base body to match a target before fitting its shape.

A scan or a body from another tool rarely stands in exactly the base's A-pose: arms at
another angle, a bent elbow, feet apart. ``fit_pose`` finds rotations for a handful of
joints (shoulders, elbows, wrists, hips, knees, spine, neck) by Gauss-Newton on point-to-
plane distances, posing the base with linear blend skinning (its own weights). Then
``unpose`` takes per-vertex offsets found in the posed space back to the rest space, so
the shape fit and the detail shape key stay in the character's rest pose.

Rotations are axis-angle vectors in armature (world) axes about each bone's head, applied
down the hierarchy."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import nricp

DEFAULT_JOINTS = ("spine03", "neck01",
                  "upperleg01.L", "lowerleg01.L", "upperleg01.R", "lowerleg01.R",
                  "clavicle.L", "upperarm01.L", "lowerarm01.L", "wrist.L",
                  "clavicle.R", "upperarm01.R", "lowerarm01.R", "wrist.R")


def rotation(v: np.ndarray) -> np.ndarray:
    """Axis-angle vector (3,) -> rotation matrix (Rodrigues)."""
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(v, float) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def bone_transforms(heads: np.ndarray, parents: np.ndarray, rots: dict) -> np.ndarray:
    """(B, 4, 4) world transforms of every bone for ``rots`` {bone index: axis-angle}."""
    B = len(heads)
    G = np.tile(np.eye(4), (B, 1, 1))
    for b in range(B):                       # parents always come before children (Anny order)
        L = np.eye(4)
        if b in rots:
            R = rotation(rots[b])
            L[:3, :3] = R
            L[:3, 3] = heads[b] - R @ heads[b]
        p = parents[b]
        G[b] = (G[p] @ L) if p >= 0 else L
    return G


def skin_matrices(G: np.ndarray, bones: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(V, 4, 4) blended per-vertex transforms."""
    return np.einsum("vk,vkij->vij", weights, G[bones])


def pose(verts: np.ndarray, M: np.ndarray) -> np.ndarray:
    return np.einsum("vij,vj->vi", M[:, :3, :3], verts) + M[:, :3, 3]


def unpose(offsets: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Posed-space offsets -> rest-space offsets (inverse of each vertex's blended rotation)."""
    return np.einsum("vij,vj->vi", np.linalg.inv(M[:, :3, :3]), offsets)


@dataclass
class PoseFit:
    rotations: dict                 # bone name -> axis-angle (3,)
    vertices: np.ndarray            # posed vertices
    matrices: np.ndarray            # (V, 4, 4) per-vertex skinning transforms
    rms: float
    history: list = field(default_factory=list)


def fit_pose(verts: np.ndarray, heads: np.ndarray, parents: np.ndarray, labels, skin, target: np.ndarray,
             target_faces: np.ndarray, joints=DEFAULT_JOINTS, iterations: int = 8, reg: float = 0.02,
             max_dist: float = 0.1, use: np.ndarray | None = None) -> PoseFit:
    """Rotations of ``joints`` that bring the posed base onto ``target`` (point-to-plane GN,
    finite-difference Jacobian, damped towards no rotation by ``reg``)."""
    bones_, weights = skin
    idx = {n: i for i, n in enumerate(labels)}
    act = [idx[j] for j in joints if j in idx]
    x = np.zeros(3 * len(act) + 3)        # joint rotations, then a whole-body translation
    tn = nricp.vertex_normals(target, target_faces)
    use = np.ones(len(verts), bool) if use is None else np.asarray(use, bool)
    sub = np.nonzero(use)[0][::3]          # every third vertex is plenty for a pose

    def posed(xv, rows=sub):
        G = bone_transforms(heads, parents, {b: xv[3 * i:3 * i + 3] for i, b in enumerate(act)})
        M = skin_matrices(G, bones_[rows], weights[rows])
        return pose(verts[rows], M) + xv[-3:]

    hist = []
    for _ in range(iterations):
        v = posed(x)
        j, dist = nricp.nearest(v, target)
        n = tn[j]
        r = ((v - target[j]) * n).sum(1)
        w = (dist < max_dist).astype(float)
        hist.append(float(np.sqrt((r[w > 0] ** 2).mean())) if w.any() else float("nan"))
        J = np.zeros((len(sub), len(x)))
        h = 1e-3
        for k in range(len(x) - 3):
            x2 = x.copy()
            x2[k] += h
            J[:, k] = ((posed(x2) - v) * n).sum(1) / h
        J[:, -3:] = n
        sw = np.sqrt(w)
        d = np.r_[np.ones(len(x) - 3), np.zeros(3)] * reg * max(w.sum(), 1) * 1e-3
        A = (J * sw[:, None]).T @ (J * sw[:, None]) + np.diag(d + 1e-9)
        step = np.linalg.solve(A, -(J * sw[:, None]).T @ (r * sw) - d * x)
        x = x + step
    G = bone_transforms(heads, parents, {b: x[3 * i:3 * i + 3] for i, b in enumerate(act)})
    M = skin_matrices(G, bones_, weights)
    M[:, :3, 3] += x[-3:]                 # the translation rides in the matrices
    v = pose(verts, M)
    j, dist = nricp.nearest(v[use], target)
    r = ((v[use] - target[j]) * tn[j]).sum(1)
    ok = dist < max_dist
    rms = float(np.sqrt((r[ok] ** 2).mean())) if ok.any() else float("nan")
    hist.append(rms)
    return PoseFit({labels[b]: x[3 * i:3 * i + 3].copy() for i, b in enumerate(act)}, v, M, rms, hist)

