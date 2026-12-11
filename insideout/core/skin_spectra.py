# SPDX-License-Identifier: GPL-3.0-or-later
"""Skin colour fitted to measured skin.

Measured reflectance spectra (for example NIST's Reference Data Set of Human Skin
Reflectance, US public-domain data) are turned into ACEScg albedo under D65 with the
CIE 1931 observer, and the texture stack's melanin / blood absorption model
(``texstack.skin_albedo``) is fitted to them:

    albedo = base * exp(-(m * sigma_m + b * sigma_b))

Per person: melanin m and blood b. Shared: base, sigma_m, sigma_b (per channel). In log
space the model is bilinear, so it is solved by alternating linear least squares, then
scaled so the measured people span melanin 0.05..0.95 and blood 0.5 on average."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# wavelength nm, CIE 1931 2-degree x, y, z, D65 relative power (10 nm steps, CIE tables)
CIE_D65 = np.array([
    (380, 0.001368, 3.9e-05, 0.00645, 49.9755),
    (390, 0.004243, 0.00012, 0.02005, 54.6482),
    (400, 0.01431, 0.000396, 0.06785, 82.7549),
    (410, 0.04351, 0.00121, 0.2074, 91.486),
    (420, 0.13438, 0.004, 0.6456, 93.4318),
    (430, 0.2839, 0.0116, 1.3856, 86.6823),
    (440, 0.34828, 0.023, 1.74706, 104.865),
    (450, 0.3362, 0.038, 1.77211, 117.008),
    (460, 0.2908, 0.06, 1.6692, 117.812),
    (470, 0.19536, 0.09098, 1.28764, 114.861),
    (480, 0.09564, 0.13902, 0.81295, 115.923),
    (490, 0.03201, 0.20802, 0.46518, 108.811),
    (500, 0.0049, 0.323, 0.272, 109.354),
    (510, 0.0093, 0.503, 0.1582, 107.802),
    (520, 0.06327, 0.71, 0.07825, 104.79),
    (530, 0.1655, 0.862, 0.04216, 107.689),
    (540, 0.2904, 0.954, 0.0203, 104.405),
    (550, 0.43345, 0.99495, 0.00875, 104.046),
    (560, 0.5945, 0.995, 0.0039, 100),
    (570, 0.7621, 0.952, 0.0021, 96.3342),
    (580, 0.9163, 0.87, 0.00165, 95.788),
    (590, 1.0263, 0.757, 0.0011, 88.6856),
    (600, 1.0622, 0.631, 0.0008, 90.0062),
    (610, 1.0026, 0.503, 0.00034, 89.5991),
    (620, 0.85445, 0.381, 0.00019, 87.6987),
    (630, 0.6424, 0.265, 5e-05, 83.2886),
    (640, 0.4479, 0.175, 2e-05, 83.6992),
    (650, 0.2835, 0.107, 2.11758e-22, 80.0268),
    (660, 0.1649, 0.061, 0, 80.2146),
    (670, 0.0874, 0.032, 0, 82.2778),
    (680, 0.04677, 0.017, 0, 78.2842),
    (690, 0.0227, 0.00821, 0, 69.7213),
    (700, 0.0113592, 0.004102, 0, 71.6091),
    (710, 0.00579035, 0.002091, 0, 74.349),
    (720, 0.00289933, 0.001047, 0, 61.604),
    (730, 0.00143997, 0.00052, 0, 69.8856),
    (740, 0.000690079, 0.0002492, 0, 75.087),
    (750, 0.000332301, 0.00012, 0, 63.5927),
    (760, 0.000166151, 6e-05, 0, 46.4182),
    (770, 8.30753e-05, 3e-05, 0, 66.8054),
    (780, 4.15099e-05, 1.499e-05, 0, 63.3828)
])
WAVELENGTHS = CIE_D65[:, 0]
# CIE XYZ (D65 white) -> linear ACEScg (AP1, D60 white), Bradford adaptation
XYZ_D65_TO_ACESCG = np.array([[1.6605853, -0.3152956, -0.2415093],
                              [-0.6599261, 1.6083915, 0.0172986],
                              [0.0090026, -0.0035669, 0.9136433]])


def reflectance_to_acescg(wavelengths, reflectance) -> np.ndarray:
    """Reflectance spectra (..., n) at ``wavelengths`` (nm, 0..1 or 0..100 %) -> ACEScg albedo (..., 3)
    under D65. A perfect white reflector maps to (1, 1, 1)."""
    wl = np.asarray(wavelengths, float)
    r = np.asarray(reflectance, float)
    if np.nanmax(r) > 1.5:
        r = r / 100.0
    order = np.argsort(wl)
    wl, r = wl[order], r[..., order]
    rs = np.stack([np.interp(WAVELENGTHS, wl, row) for row in r.reshape(-1, r.shape[-1])])
    w = CIE_D65[:, 1:4] * CIE_D65[:, 4:5]
    xyz = rs @ w / w[:, 1].sum()
    out = xyz @ XYZ_D65_TO_ACESCG.T
    return out.reshape(r.shape[:-1] + (3,))


@dataclass
class SkinFit:
    base: np.ndarray        # (3,)
    sigma_m: np.ndarray     # (3,)
    sigma_b: np.ndarray     # (3,)
    melanin: np.ndarray     # (people,)
    blood: np.ndarray       # (people,)
    rms_log: float          # fit error in log albedo
    worst_rel: float        # worst per-channel relative error over the people

    def albedo(self, m, b):
        m = np.asarray(m, float)[..., None]
        b = np.asarray(b, float)[..., None]
        return self.base * np.exp(-(m * self.sigma_m + b * self.sigma_b))


def fit(albedo: np.ndarray, iterations: int = 200, init=None) -> SkinFit:
    """Fit base, sigma_m, sigma_b and per-person (m, b) to (people, 3) ACEScg albedo."""
    a = np.clip(np.asarray(albedo, float), 1e-4, None)
    y = np.log(a)                                  # (P, 3)
    p = len(y)
    if p < 3:
        raise ValueError("need at least three people to fit")
    if init is None:
        from .texstack import BASE_ALBEDO, BLOOD_SIGMA, MELANIN_SIGMA
        init = (BASE_ALBEDO, MELANIN_SIGMA, BLOOD_SIGMA)
    lb, sm, sb = (np.log(np.asarray(init[0], float)), np.asarray(init[1], float), np.asarray(init[2], float))
    for _ in range(iterations):
        # people: y - lb = -(m sm + b sb)  -> 3 equations, 2 unknowns each
        A = -np.stack([sm, sb], 1)                 # (3, 2)
        mb, *_ = np.linalg.lstsq(A, (y - lb).T, rcond=None)
        m, b = mb
        # channels: y_c = lb_c - m sm_c - b sb_c -> one regression per channel
        X = np.stack([np.ones(p), -m, -b], 1)      # (P, 3)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        lb, sm, sb = coef
    A = -np.stack([sm, sb], 1)
    m, b = np.linalg.lstsq(A, (y - lb).T, rcond=None)[0]
    # gauge: melanin spans 0.05..0.95 over the people, mean blood 0.5 (shifts go into the base)
    lo, hi = np.percentile(m, 1), np.percentile(m, 99)
    k = (hi - lo) / 0.9
    m2 = (m - lo) / k + 0.05
    lb = lb - sm * (lo - 0.05 * k)
    sm = sm * k
    kb = b.mean() / 0.5 if abs(b.mean()) > 1e-9 else 1.0
    b2 = b / kb
    sb = sb * kb
    pred = lb - np.outer(m2, sm) - np.outer(b2, sb)
    rms = float(np.sqrt(np.mean((pred - y) ** 2)))
    worst = float(np.max(np.abs(np.exp(pred) / a - 1)))
    return SkinFit(np.exp(lb), sm, sb, m2, b2, rms, worst)
