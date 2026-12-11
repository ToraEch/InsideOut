# SPDX-License-Identifier: GPL-3.0-or-later
"""Fitting the base body to a target mesh: sliders first, then detail."""
import time

import numpy as np
import pytest

from insideout.core import body_fit
from insideout.core.anny_eval import DEFAULT_DATA, AnnyBase

pytestmark = pytest.mark.skipif(not DEFAULT_DATA.exists(), reason="baked base data missing")


@pytest.fixture(scope="module")
def base():
    return AnnyBase.load()


def test_slider_fit_recovers_a_known_body(base):
    truth_p = {"weight": 0.8, "height": 0.3, "muscle": 0.7, "gender": 0.2}
    truth_l = {"measure-upperarm-length-incr": 0.6}
    target = base.rest_vertices(truth_p, truth_l, symmetric=True) + (0.01, -0.02, 0.015)
    faces = base.faces()
    t0 = time.perf_counter()
    fit = body_fit.fit_sliders(base, target, faces)
    took = time.perf_counter() - t0
    start = fit.history[0]["rms"]
    assert fit.rms < 0.003 and fit.rms < 0.2 * start, fit.history
    for k, v in truth_p.items():
        assert abs(fit.phenotypes[k] - v) < 0.12, (k, fit.phenotypes[k])
    # x/y shift is unambiguous; z trades against height, so only the surface is checked there
    np.testing.assert_allclose(fit.shift[:2], (0.01, -0.02), atol=0.01)
    assert took < 120


def test_detail_fit_takes_the_rest(base):
    v = base.rest_vertices(symmetric=True)
    faces = base.faces()
    # a sculpted bump the sliders cannot make: push out a patch on the belly
    target = v.copy()
    mid = np.nonzero((np.abs(v[:, 0]) < 0.02) & (np.abs(v[:, 2] - 0.05) < 0.04))[0]
    c = v[mid[v[mid, 1].argmin()]]                    # front of the belly
    d = np.linalg.norm(v - c, axis=1)
    target[:, 1] -= 0.015 * np.exp(-(d / 0.05) ** 2)
    off, resid = body_fit.fit_detail(v, faces, target, faces)
    assert resid < 0.001
    bump = np.exp(-(d / 0.05) ** 2) > 0.5
    assert off[bump, 1].mean() < -0.007              # most of the bump is recovered
    assert np.abs(off[d > 0.3]).max() < 0.003        # far away nothing moves
