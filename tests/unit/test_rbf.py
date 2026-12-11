# SPDX-License-Identifier: GPL-3.0-or-later
"""Pose-space corrective interpolation."""
import json

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from insideout.core import rbf


def _q(axis, deg):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    h = np.radians(deg) / 2
    return np.r_[np.cos(h), np.sin(h) * a]


REST = rbf.pose_vector(_q((1, 0, 0), 0))


@pytest.mark.parametrize("kernel", rbf.KERNELS)
def test_samples_reproduced_and_rest_is_zero(kernel):
    poses = np.array([rbf.pose_vector(_q((1, 0, 0), a)) for a in (45, 90, 135)])
    vals = np.array([[0.3, 0.0], [1.0, 0.2], [0.6, 1.0]])
    f = rbf.Rbf.solve(poses, vals, kernel=kernel, rest=REST)
    np.testing.assert_allclose(f.weights(poses), vals, atol=1e-6)
    np.testing.assert_allclose(f.weights(REST), 0.0, atol=1e-6)


def test_in_between_is_smooth_and_monotone():
    poses = np.array([rbf.pose_vector(_q((1, 0, 0), a)) for a in (60, 120)])
    f = rbf.Rbf.solve(poses, [[0.5], [1.0]], kernel="thin_plate", rest=REST)
    ys = [f.weights(rbf.pose_vector(_q((1, 0, 0), a)))[0] for a in range(0, 121, 10)]
    assert all(b >= a - 1e-6 for a, b in zip(ys, ys[1:])), ys


def test_gaussian_fades_far_from_samples():
    poses = np.array([rbf.pose_vector(_q((1, 0, 0), 90))])
    f = rbf.Rbf.solve(poses, [[1.0]], kernel="gaussian", rest=REST, eps=0.3)
    assert abs(f.weights(rbf.pose_vector(_q((0, 0, 1), 170)))[0]) < 0.05


def test_quaternion_sign_does_not_matter():
    q = _q((0, 1, 1), 70)
    np.testing.assert_allclose(rbf.pose_vector(q), rbf.pose_vector(-q))


def test_swing_ignores_twist():
    bend = _q((1, 0, 0), 50)
    twist = _q((0, 1, 0), 80)
    w1, x1, y1, z1 = bend
    w2, x2, y2, z2 = twist
    both = np.r_[w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                 w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]
    np.testing.assert_allclose(rbf.swing_vector(both), rbf.swing_vector(bend), atol=1e-9)
    np.testing.assert_allclose(rbf.swing_vector(bend), (0, np.cos(np.radians(50)), np.sin(np.radians(50))),
                               atol=1e-9)


def test_round_trip_and_errors():
    poses = np.array([rbf.pose_vector(_q((1, 0, 0), a)) for a in (30, 80)])
    f = rbf.Rbf.solve(poses, [[1.0], [2.0]], kernel="cubic", rest=REST)
    g = rbf.Rbf.from_dict(json.loads(json.dumps(f.to_dict())))
    x = rbf.pose_vector(_q((1, 0.2, 0), 55))
    np.testing.assert_allclose(f.weights(x), g.weights(x))
    with pytest.raises(ValueError):
        rbf.Rbf.solve(np.vstack([poses, poses[:1]]), [[1.0], [2.0], [3.0]])
    with pytest.raises(ValueError):
        rbf.Rbf.solve(poses, [[1.0], [2.0]], kernel="nope")
    with pytest.raises(ValueError):
        rbf.pose_vector(_q((1, 0, 0), 10), mode="nope")


def test_smoothing_trades_exactness_for_calm():
    rng = np.random.default_rng(3)
    angles = np.linspace(10, 150, 12)
    poses = np.array([rbf.pose_vector(_q((1, 0, 0), a)) for a in angles])
    vals = (angles / 150)[:, None] + rng.normal(0, 0.05, (12, 1))
    exact = rbf.Rbf.solve(poses, vals, kernel="thin_plate", rest=REST)
    calm = rbf.Rbf.solve(poses, vals, kernel="thin_plate", rest=REST, smooth=0.05)
    xs = np.array([rbf.pose_vector(_q((1, 0, 0), a)) for a in np.linspace(10, 150, 200)])
    rough = lambda f: np.abs(np.diff(f.weights(xs)[:, 0], 2)).sum()  # noqa: E731
    assert rough(calm) < rough(exact)


@settings(max_examples=25, deadline=None)
@given(st.lists(st.tuples(st.floats(-1, 1), st.floats(-1, 1), st.floats(-1, 1), st.floats(5, 170)),
                min_size=1, max_size=6, unique_by=lambda t: round(t[3])))
def test_any_sample_set_is_interpolated(samples):
    poses, vals = [], []
    for i, (x, y, z, a) in enumerate(samples):
        ax = np.array([x, y, z]) + (1e-3, 0, 0)
        if np.linalg.norm(ax) < 0.1:
            ax = np.array([1.0, 0, 0])
        poses.append(rbf.pose_vector(_q(ax, a)))
        vals.append([float(i)])
    P = np.array(poses)
    d = np.linalg.norm(P[:, None] - P[None], axis=2) + np.eye(len(P))
    if d.min() < 0.05 or (np.linalg.norm(P - REST, axis=1) < 0.05).any():
        return  # near-duplicate poses are ill-posed by nature
    f = rbf.Rbf.solve(P, vals, kernel="thin_plate", rest=REST)
    np.testing.assert_allclose(f.weights(P), vals, atol=1e-4)
