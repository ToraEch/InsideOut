# SPDX-License-Identifier: GPL-3.0-or-later
"""Posing the base to a target before the shape fit."""
import numpy as np
import pytest

from insideout.core import pose_fit as pf
from insideout.core.anny_eval import DEFAULT_DATA, AnnyBase


def test_rotation_and_transforms():
    R = pf.rotation(np.array([0, 0, np.pi / 2]))
    np.testing.assert_allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(pf.rotation(np.zeros(3)), np.eye(3))
    heads = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], float)
    parents = np.array([-1, 0, 1])
    G = pf.bone_transforms(heads, parents, {1: np.array([0, 0, np.pi / 2])})
    # bone 2's head swings about bone 1's head: (2,0,0) -> (1,1,0)
    np.testing.assert_allclose(G[2][:3, :3] @ heads[2] + G[2][:3, 3], [1, 1, 0], atol=1e-12)
    M = pf.skin_matrices(G, np.array([[2, 0]]), np.array([[0.5, 0.5]]))
    off = np.array([[0.0, 1.0, 0.0]])
    np.testing.assert_allclose(pf.unpose(pf.pose(off, M) - M[:, :3, 3], M), off, atol=1e-12)


@pytest.mark.skipif(not DEFAULT_DATA.exists(), reason="baked base data missing")
def test_fit_pose_recovers_arm_angles():
    b = AnnyBase.load()
    v = b.rest_vertices(symmetric=True)
    heads, _ = b.rest_bones(symmetric=True)
    parents = b.arrays["bone_parents"]
    labels = b.bone_labels
    skin = b.skin()
    i = labels.index
    truth = {i("upperarm01.L"): np.array([0.0, 0.25, 0.0]), i("upperarm01.R"): np.array([0.0, -0.2, 0.0]),
             i("lowerarm01.L"): np.array([0.0, 0.0, 0.3])}
    G = pf.bone_transforms(heads, parents, truth)
    target = pf.pose(v, pf.skin_matrices(G, *skin))
    faces = b.faces()
    fit = pf.fit_pose(v, heads, parents, labels, skin, target, faces, iterations=6)
    assert fit.rms < 0.002 and fit.rms < 0.2 * fit.history[0], fit.history
    # clavicle and shoulder can share a swing, so judge where the body ends up, not the angles
    err = np.linalg.norm(fit.vertices - target, axis=1)
    assert np.percentile(err, 99) < 0.015 and np.median(err) < 0.002     # surfaces may slide along themselves
    assert fit.rotations["upperarm01.L"][1] + fit.rotations["clavicle.L"][1] > 0.15


@pytest.mark.skipif(not DEFAULT_DATA.exists(), reason="baked base data missing")
def test_posed_slider_fit():
    from insideout.core import body_fit
    b = AnnyBase.load()
    truth_p = {"weight": 0.75, "muscle": 0.7}
    tv = b.rest_vertices(truth_p, symmetric=True)
    heads, _ = b.rest_bones(truth_p, symmetric=True)
    parents, labels, skin = b.arrays["bone_parents"], b.bone_labels, b.skin()
    G = pf.bone_transforms(heads, parents, {labels.index("upperarm01.L"): np.array([0.0, 0.3, 0.0]),
                                            labels.index("lowerarm01.R"): np.array([0.0, 0.0, -0.4])})
    target = pf.pose(tv, pf.skin_matrices(G, *skin))
    faces = b.faces()
    v0 = b.rest_vertices(symmetric=True)
    h0, _ = b.rest_bones(symmetric=True)
    pfit = pf.fit_pose(v0, h0, parents, labels, skin, target, faces, iterations=6)
    plain = body_fit.fit_sliders(b, target, faces, iterations=5)
    posed = body_fit.fit_sliders(b, target, faces, iterations=5, matrices=pfit.matrices)
    assert posed.rms < 0.6 * plain.rms, (posed.rms, plain.rms)
    assert abs(posed.phenotypes["weight"] - 0.75) < 0.12
