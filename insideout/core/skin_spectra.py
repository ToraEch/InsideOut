# SPDX-License-Identifier: GPL-3.0-or-later
"""Skin colour fitted to measured skin.

Measured reflectance spectra (for example NIST's Reference Data Set of Human Skin
Reflectance, US public-domain data) are turned into ACEScg albedo under D65 with the
CIE 1931 observer, and the texture stack's melanin / blood absorption model
(``texstack.skin_albedo``) is fitted to them:

    albedo = base * exp(-(m * sigma_m + b * sigma_b))

Per person: melanin m and blood b. Shared: base, sigma_m, sigma_b (per channel).

``fit_spectral`` is the one to use: it pins the two absorption shapes to the literature
(melanin's lambda^-3.33 power law, haemoglobin's measured extinction) and solves the
amounts per person, so the blood axis behaves physically. ``fit`` is the plain RGB
version (bilinear, alternating least squares); on real data it can trade blood for overall
brightness, which is why the film uses the spectral fit."""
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


# Oxy- and deoxy-haemoglobin molar extinction (cm^-1 / M), coarse samples of Prahl's 1999
# compilation (OMLC); only the spectral shape matters here, the amounts are fitted.
HB_TABLE = np.array([
    # nm, HbO2, Hb
    (380, 112000, 117000), (390, 166000, 168000), (400, 266232, 223296), (410, 466840, 303956),
    (420, 480360, 407560), (430, 214120, 528600), (440, 64188, 413280), (450, 62816, 103292),
    (460, 44480, 23388), (470, 33209, 16156), (480, 26629, 14550), (490, 23684, 16684),
    (500, 20932, 20862), (510, 20035, 25773), (520, 24202, 31589), (530, 39956, 39036),
    (540, 53236, 46592), (550, 43016, 53412), (560, 32613, 53788), (570, 44496, 45072),
    (576, 55540, 41000), (580, 50104, 37020), (590, 14400, 28324), (600, 3200, 14677),
    (610, 1506, 9443), (620, 942, 6509), (630, 610, 5148), (640, 442, 4345), (650, 368, 3750),
    (660, 320, 3227), (670, 294, 2795), (680, 277, 2407), (690, 276, 2052), (700, 290, 1794),
    (720, 348, 1348), (740, 446, 1102), (760, 586, 1548), (780, 710, 1075),
], float)


def melanin_absorption(wl) -> np.ndarray:
    """Melanin absorption shape, the lambda^-3.33 power law (Jacques 1998), 1 at 500 nm."""
    return (np.asarray(wl, float) / 500.0) ** -3.33


def blood_absorption(wl, oxygen: float = 0.75) -> np.ndarray:
    """Whole-blood absorption shape at the given oxygen saturation, 1 at its mean over 380-780 nm.
    Skin capillaries average about 75% saturation."""
    wl = np.asarray(wl, float)
    oxy = np.interp(wl, HB_TABLE[:, 0], HB_TABLE[:, 1])
    deo = np.interp(wl, HB_TABLE[:, 0], HB_TABLE[:, 2])
    k = oxygen * oxy + (1 - oxygen) * deo
    return k / np.interp(WAVELENGTHS, HB_TABLE[:, 0], oxygen * HB_TABLE[:, 1] + (1 - oxygen) * HB_TABLE[:, 2]).mean()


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


def _anchored_fit(m, b, y, sm_phys, sb_phys, pull: float = 0.02):
    """Least squares y = lb - m*sm - b*sb, pulled towards the physical slopes (ridge with
    weight ``pull`` per person) and kept within half to twice of them, so blood stays the
    pigment that reddens skin while melanin is free to reach the darkest people."""
    n = len(m)
    X = np.stack([np.ones_like(m), -m, -b], 1)
    R = np.diag([0.0, 1.0, 1.0]) * pull * n
    prior = np.array([0.0, sm_phys, sb_phys])
    sol = np.linalg.solve(X.T @ X + R, X.T @ y + R @ prior)
    lb, sm, sb = sol
    sm = float(np.clip(sm, 0.5 * sm_phys, 2.0 * sm_phys))
    sb = float(np.clip(sb, 0.5 * sb_phys, 2.0 * sb_phys))
    lb = float(np.mean(y + m * sm + b * sb))
    return lb, sm, sb


def fit_spectral(wavelengths, reflectance, oxygen: float = 0.75) -> tuple["SkinFit", dict]:
    """Physically pinned fit: in log reflectance, every person is a shared base spectrum minus
    melanin times the melanin absorption shape minus blood times the haemoglobin shape. The
    shapes are fixed from the literature, so the two axes mean what they say (more blood never
    brightens skin). The amounts per person and the base spectrum are solved together by linear
    least squares; then the RGB model's coefficients are fitted to those amounts.
    Returns (RGB fit, spectral detail)."""
    wl = np.asarray(wavelengths, float)
    r = np.asarray(reflectance, float)
    if np.nanmax(r) > 1.5:
        r = r / 100.0
    vis = (wl >= WAVELENGTHS[0]) & (wl <= WAVELENGTHS[-1])
    wl, r = wl[vis], np.clip(r[:, vis], 1e-4, None)
    p, nl = r.shape
    if p < 3:
        raise ValueError("need at least three people to fit")
    km, kb = melanin_absorption(wl), blood_absorption(wl, oxygen)
    y = np.log(r).ravel()
    # unknowns: c (nl), m (p), b (p)
    rows = p * nl
    A = np.zeros((rows, nl + 2 * p))
    pi = np.repeat(np.arange(p), nl)
    li = np.tile(np.arange(nl), p)
    A[np.arange(rows), li] = 1.0
    A[np.arange(rows), nl + pi] = -km[li]
    A[np.arange(rows), nl + p + pi] = -kb[li]
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    c, m, b = sol[:nl], sol[nl:nl + p], sol[nl + p:]
    # gauge: the fairest person 0.05 melanin, the 99th percentile 0.95; the least blood 0.1 and mean 0.5
    lo, hi = np.percentile(m, 0), np.percentile(m, 99)
    km_s = (hi - lo) / 0.9
    c = c - km * (lo - 0.05 * km_s)
    m = (m - lo) / km_s + 0.05
    km = km * km_s
    blo = b.min()
    c = c - kb * blo
    b = b - blo
    kb_s = b.mean() / 0.4 if b.mean() > 0 else 1.0
    b = b / kb_s + 0.1
    c = c + kb * (0.1 * kb_s)
    kb = kb * kb_s
    model = np.exp(c[None] - np.outer(m, km) - np.outer(b, kb))
    spec_rms = float(np.sqrt(np.mean((np.log(model) - np.log(r)) ** 2)))
    # RGB: project the spectral model itself. Each coefficient is the slope of log RGB albedo
    # against the amount, around the average person, so every sigma keeps the sign of its
    # absorption spectrum (always positive). Regressing measured RGB on the amounts instead
    # let melanin and blood trade off and gave blood negative red and green.
    alb = np.clip(reflectance_to_acescg(wl, r), 1e-4, None)
    mm, bm = float(m.mean()), float(b.mean())

    def slope(shape, amounts, other):
        spec = np.exp(c[None] - other[None] - np.outer(amounts, shape))
        rgb = np.log(np.clip(reflectance_to_acescg(wl, spec), 1e-6, None))
        return -np.polyfit(amounts, rgb, 1)[0]

    db = np.linspace(max(bm - 0.3, 0.0), bm + 0.3, 7)
    dm = np.linspace(max(mm - 0.3, 0.0), mm + 0.3, 7)
    sb_phys = slope(kb, db, mm * km)
    sm_phys = slope(km, dm, bm * kb)
    # then fit the measured RGB per channel, anchored to those slopes: the slopes alone are
    # taken at the average person and missed the darkest skin by a third; a free fit traded
    # blood against melanin and flipped blood's sign
    ya = np.log(alb)
    lb, sm, sb = np.zeros(3), np.zeros(3), np.zeros(3)
    for ch in range(3):
        lb[ch], sm[ch], sb[ch] = _anchored_fit(m, b, ya[:, ch], sm_phys[ch], sb_phys[ch])
    pred = lb - np.outer(m, sm) - np.outer(b, sb)
    rms = float(np.sqrt(np.mean((pred - np.log(alb)) ** 2)))
    worst = float(np.max(np.abs(np.exp(pred) / alb - 1)))
    # deoxygenated blood (cold, pale, bruise): same amounts, the deoxy-haemoglobin shape
    kd = blood_absorption(wl, 0.0) * (kb.mean() / blood_absorption(wl, oxygen).mean())
    sigma_deoxy = sb * slope(kd, db, mm * km) / np.maximum(sb_phys, 1e-6)
    detail = dict(wavelengths=wl, base_spectrum=np.exp(c), melanin_shape=km, blood_shape=kb, spectral_rms_log=spec_rms,
                  albedo=alb, sigma_deoxy=sigma_deoxy)
    return SkinFit(np.exp(lb), sm, sb, m, b, rms, worst), detail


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
