# SPDX-License-Identifier: GPL-3.0-or-later
"""Radial basis function interpolation for pose-space correctives (Lewis et al. 2000).

A *pose* is a feature vector built from joint rotations; each sample pose carries a
corrective (shape-key weights, or vertex offsets). ``Rbf.solve`` fits weights so every
sample pose gives back exactly its corrective (or nearly, with ``smooth``), and the rest
pose gives nothing. ``Rbf.weights(pose)`` blends them for any other pose.

Pose features use the quaternion of each driver joint, sign-fixed to the rest side
(q and -q are the same rotation), so distances are angle-like and the interpolation
is smooth across the whole range of motion. A twist-free swing feature
(``swing_vector``) is available for joints whose twist is handled by twist bones."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KERNELS = ("gaussian", "thin_plate", "linear", "cubic")


def quat_feature(q: np.ndarray) -> np.ndarray:
    """(…, 4) w-first unit quaternions on the w >= 0 side."""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(q[..., :1] < 0, -q, q)


def swing_vector(q: np.ndarray, axis=(0.0, 1.0, 0.0)) -> np.ndarray:
    """Where a joint's ``axis`` (the bone direction, Y in Blender) points after rotation ``q``:
    swing without twist."""
    q = quat_feature(q)
    w, v = q[..., :1], q[..., 1:]
    a = np.broadcast_to(np.asarray(axis, float), v.shape)
    t = 2.0 * np.cross(v, a)
    return a + w * t + np.cross(v, t)


def _phi(r: np.ndarray, kernel: str, eps: float) -> np.ndarray:
    if kernel == "gaussian":
        return np.exp(-(r / eps) ** 2)
    if kernel == "thin_plate":
        with np.errstate(divide="ignore", invalid="ignore"):
            out = r * r * np.log(np.where(r > 0, r, 1.0))
        return out
    if kernel == "linear":
        return r
    if kernel == "cubic":
        return r ** 3
    raise ValueError(f"unknown kernel {kernel!r}")


@dataclass
class Rbf:
    centres: np.ndarray            # (S, D) sample poses
    weights_: np.ndarray           # (S, K) kernel weights
    poly: np.ndarray               # (D + 1, K) affine part
    kernel: str
    eps: float

    @classmethod
    def solve(cls, poses: np.ndarray, values: np.ndarray, kernel: str = "gaussian", eps: float | None = None,
              smooth: float = 0.0, rest: np.ndarray | None = None) -> "Rbf":
        """Fit to sample ``poses`` (S, D) with ``values`` (S, K). With ``rest`` the rest
        pose is added as a sample with value 0, so correctives vanish at rest."""
        P = np.atleast_2d(np.asarray(poses, float))
        V = np.asarray(values, float)
        V = V.reshape(len(P), -1)
        if rest is not None:
            r = np.asarray(rest, float).reshape(1, -1)
            if not (np.linalg.norm(P - r, axis=1) < 1e-9).any():
                P = np.vstack([r, P])
                V = np.vstack([np.zeros((1, V.shape[1])), V])
        if kernel not in KERNELS:
            raise ValueError(f"unknown kernel {kernel!r}")
        d = np.linalg.norm(P[:, None] - P[None], axis=2)
        if len(np.unique(P.round(12), axis=0)) != len(P):
            raise ValueError("two sample poses are the same")
        if eps is None:  # mean nearest-neighbour spacing
            dd = d + np.diag(np.full(len(P), np.inf))
            eps = float(np.min(dd, 1).mean()) if len(P) > 1 else 1.0
        S, D = P.shape
        A = _phi(d, kernel, eps) + smooth * np.eye(S)
        if kernel == "gaussian":
            # gaussian is positive definite on its own: no polynomial part, so far poses fade to 0
            w = np.linalg.lstsq(A, V, rcond=None)[0]
            return cls(P, w, np.zeros((D + 1, V.shape[1])), kernel, eps)
        Pm = np.hstack([np.ones((S, 1)), P])
        M = np.block([[A, Pm], [Pm.T, np.zeros((D + 1, D + 1))]])
        rhs = np.vstack([V, np.zeros((D + 1, V.shape[1]))])
        sol = np.linalg.lstsq(M, rhs, rcond=None)[0]
        return cls(P, sol[:S], sol[S:], kernel, eps)

    def weights(self, pose: np.ndarray) -> np.ndarray:
        """Interpolated values at ``pose`` (D,) or (N, D)."""
        x = np.asarray(pose, float)
        one = x.ndim == 1
        X = np.atleast_2d(x)
        d = np.linalg.norm(X[:, None] - self.centres[None], axis=2)
        out = _phi(d, self.kernel, self.eps) @ self.weights_
        out += np.hstack([np.ones((len(X), 1)), X]) @ self.poly
        return out[0] if one else out

    def to_dict(self) -> dict:
        return dict(centres=self.centres.tolist(), weights=self.weights_.tolist(), poly=self.poly.tolist(),
                    kernel=self.kernel, eps=self.eps)

    @classmethod
    def from_dict(cls, d: dict) -> "Rbf":
        return cls(np.array(d["centres"], float), np.array(d["weights"], float), np.array(d["poly"], float),
                   d["kernel"], float(d["eps"]))


def pose_vector(quats: np.ndarray, mode: str = "quat", axis=(0.0, 1.0, 0.0)) -> np.ndarray:
    """Feature vector from (J, 4) driver-joint quaternions."""
    q = np.asarray(quats, float).reshape(-1, 4)
    if mode == "quat":
        return quat_feature(q).ravel()
    if mode == "swing":
        return swing_vector(q, axis).ravel()
    raise ValueError(f"unknown mode {mode!r}")
