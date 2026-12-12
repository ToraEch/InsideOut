# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest
from insideout.core import pigments
from insideout.core import texstack as ts

M0, B0 = 0.25, 0.5


def _painting(seed=0, n=64):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n] / n
    m = np.full((n, n), M0)
    for _ in range(30):                                   # freckles: melanin spots
        cx, cy = rng.random(2)
        m += 0.25 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 0.0004)
    b = B0 + 0.4 * np.exp(-((yy - 0.8) ** 2) / 0.003)     # a red band: lips
    m, b = np.clip(m, 0, 1), np.clip(b, 0, 1)
    pores = 1.0 - 0.25 * (rng.random((n, n)) > 0.9)       # grey cavities
    albedo = ts.skin_albedo(m, b) * pores[..., None]
    return albedo / ts.skin_albedo(M0, B0), m, b, pores


def test_recovers_pigments_and_grey():
    detail, m, b, pores = _painting()
    p = pigments.decompose(detail, melanin=M0, blood=B0, prior=1e-4, grey_weight=1e-4)
    assert np.abs(p.melanin - m).max() < 0.02
    assert np.abs(p.blood - b).max() < 0.03
    assert np.abs(p.grey - pores).max() < 0.03
    assert np.abs(p.residual - 1).max() < 0.02


def test_round_trip_is_exact():
    detail, *_ = _painting(1)
    p = pigments.decompose(detail, melanin=M0, blood=B0)
    np.testing.assert_allclose(pigments.recompose(p), ts.skin_albedo(M0, B0) * detail, rtol=1e-6, atol=1e-6)


def test_freckles_follow_a_tan_and_lips_follow_pallor():
    detail, m, b, _ = _painting(2)
    p = pigments.decompose(detail, melanin=M0, blood=B0)
    freckle = np.unravel_index(np.argmax(m), m.shape)
    lip = np.unravel_index(np.argmax(b), b.shape)
    plain = (5, 5) if m[5, 5] < M0 + 0.01 and b[5, 5] < B0 + 0.01 else (1, 1)
    # tan: scale melanin by 1.6 through the multiplier map; the freckle darkens more than plain skin
    tanned = ts.skin_albedo(np.clip(p.melanin_scale * M0 * 1.6, 0, 1), p.blood) * pigments.detail_after(p)[..., :]
    before = pigments.recompose(p)
    assert tanned[freckle].sum() < before[freckle].sum()
    assert (before[freckle] - tanned[freckle]).sum() > (before[plain] - tanned[plain]).sum()
    # pallor: blood * 0.3; the lip loses more red than plain skin does
    pale = ts.skin_albedo(p.melanin, p.blood * 0.3) * pigments.detail_after(p)
    red = lambda c: c[..., 0] - c[..., 2]  # noqa: E731
    assert red(before[lip]) - red(pale[lip]) > red(before[plain]) - red(pale[plain])


def test_mask_and_limits():
    detail = np.ones((8, 8, 3))
    detail[2, 2] = (5.0, 5.0, 5.0)        # far brighter than skin can be
    detail[3, 3] = (0.0, 0.0, 0.0)        # black
    detail[4, 4] = (0.2, 1.4, 1.4)        # cyan: no pigment makes this
    mask = np.zeros((8, 8), bool)
    mask[2:5, 2:5] = True
    p = pigments.decompose(detail, mask, melanin=M0, blood=B0)
    assert ((p.melanin >= 0) & (p.melanin <= 1)).all() and ((p.blood >= 0) & (p.blood <= 1)).all()
    assert np.isfinite(p.residual).all() and (p.residual <= 4.0).all()
    assert p.melanin_scale[0, 0] == pytest.approx(1.0) and p.blood_scale[7, 7] == pytest.approx(1.0)
    assert (p.residual[0, 0] == 1).all() and p.grey[0, 0] == 1
    # the plain skin texel inside the mask needs nothing extra
    assert abs(p.melanin[2, 3] - M0) < 1e-6 and abs(p.blood[2, 3] - B0) < 1e-6
