# SPDX-License-Identifier: GPL-3.0-or-later
"""Skin colour fitted to measured spectra: colour maths and the melanin/blood fit."""
import numpy as np
import pytest

from insideout.core import skin_spectra as ss


def test_white_and_grey_reflectors():
    wl = np.arange(350, 900, 5)
    out = ss.reflectance_to_acescg(wl, np.stack([np.ones(len(wl)), np.full(len(wl), 0.18)]))
    np.testing.assert_allclose(out[0], 1.0, atol=2e-3)
    np.testing.assert_allclose(out[1], 0.18, atol=1e-3)
    # percent input is recognised
    np.testing.assert_allclose(ss.reflectance_to_acescg(wl, np.full(len(wl), 50.0)), 0.5, atol=1e-3)


def test_red_reflector_is_red():
    wl = np.arange(380, 781, 10)
    r = np.where(wl > 600, 0.8, 0.05)
    c = ss.reflectance_to_acescg(wl, r)
    assert c[0] > 3 * c[1] and c[0] > 3 * c[2]


def test_fit_recovers_a_known_model():
    rng = np.random.default_rng(4)
    true = ss.SkinFit(np.array([0.8, 0.7, 0.62]), np.array([1.4, 2.2, 3.4]), np.array([0.2, 1.1, 1.0]),
                      None, None, 0, 0)
    m = rng.uniform(0.05, 0.95, 80)
    b = rng.uniform(0.2, 0.8, 80)
    alb = true.albedo(m, b) * np.exp(rng.normal(0, 0.005, (80, 3)))
    f = ss.fit(alb)
    assert f.rms_log < 0.01 and f.worst_rel < 0.05
    np.testing.assert_allclose(f.albedo(f.melanin, f.blood), alb, rtol=0.05)
    # melanin order is preserved (darker people get more melanin)
    assert np.corrcoef(f.melanin, m)[0, 1] > 0.98
    assert f.melanin.min() >= 0.0 and f.melanin.max() <= 1.0 + 1e-9
    assert np.mean(f.blood) == pytest.approx(0.5)


def test_fit_needs_people():
    with pytest.raises(ValueError):
        ss.fit(np.ones((2, 3)) * 0.5)


def test_read_nist_layout(tmp_path):
    """The NIST file: notes, a subject row, a header row of R1,R2,R3,Average per person, cp1252."""
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location(
        "fit_skin_nist", os.path.join(os.path.dirname(__file__), "..", "..", "tools", "fit_skin_nist.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    wl = np.arange(250, 2501, 3)
    rng = np.random.default_rng(2)
    people = 5
    lines = ["Skin reflectance" + "," * 24, "“notes”" + "," * 24, "," * 24,
             "," + ",".join(f"Subject {k + 1},,," for k in range(people)),
             "Wavelength (nm)," + ",".join("R1,R2,R3,Average" for _ in range(people)) + ",,,"]
    true = rng.uniform(0.1, 0.6, (people, len(wl)))
    for i, w in enumerate(wl):
        vals = []
        for k in range(people):
            vals += [f"{true[k, i] + 0.01:.4f}", f"{true[k, i] - 0.01:.4f}", f"{true[k, i]:.4f}", f"{true[k, i]:.4f}"]
        lines.append(f"{w}," + ",".join(vals) + ",,,")
    p = tmp_path / "nist.txt"
    p.write_bytes("\r\n".join(lines).encode("cp1252"))
    w2, s2 = mod.read_nist(str(p))
    np.testing.assert_array_equal(w2, wl)
    np.testing.assert_allclose(s2, true, atol=6e-5)
    out = tmp_path / "fit.json"
    mod.main([str(p), "--out", str(out)])
    import json
    rep = json.loads(out.read_text())
    assert rep["people"] == people and len(rep["sigma_m"]) == 3


def test_absorption_shapes():
    wl = np.arange(380, 781, 5)
    km = ss.melanin_absorption(wl)
    assert km[0] > 5 * km[-1] and ss.melanin_absorption(500) == pytest.approx(1.0)
    kb = ss.blood_absorption(wl)
    # Soret band in the violet, Q bands in the green, almost nothing in the red
    assert kb[wl == 415 - 415 % 5].item() > kb[wl == 545].item() > kb[wl == 650].item() * 20
    assert kb[wl == 575].item() > kb[wl == 600].item() * 3


def test_spectral_fit_recovers_amounts_and_keeps_blood_physical():
    rng = np.random.default_rng(7)
    wl = np.arange(250, 2501, 3)
    base = 0.55 + 0.2 * (wl - 380) / 400.0
    m = rng.uniform(0.0, 1.5, 60)
    b = rng.uniform(0.2, 1.2, 60)
    spec = base * np.exp(-(np.outer(m, 0.6 * ss.melanin_absorption(wl)) + np.outer(b, 0.3 * ss.blood_absorption(wl))))
    spec *= np.exp(rng.normal(0, 0.003, spec.shape))
    f, detail = ss.fit_spectral(wl, spec)
    assert detail["spectral_rms_log"] < 0.01 and f.rms_log < 0.02
    assert np.corrcoef(f.melanin, m)[0, 1] > 0.99 and np.corrcoef(f.blood, b)[0, 1] > 0.98
    # physical signs: both pigments absorb in every channel; melanin most in blue, blood most in green
    assert (f.sigma_m > 0).all() and (f.sigma_b > 0).all()
    assert f.sigma_m[2] > f.sigma_m[1] > f.sigma_m[0]
    assert f.sigma_b[1] > f.sigma_b[0]
    assert f.blood.min() == pytest.approx(0.1) and f.melanin.min() == pytest.approx(0.05)
    with pytest.raises(ValueError):
        ss.fit_spectral(wl, spec[:2])


def test_spectral_fit_keeps_signs_when_pigments_correlate():
    """Real people: darker skin tends to read as less blood. The RGB coefficients must still
    come out physical (the first NIST run regressed blood to negative red and green)."""
    rng = np.random.default_rng(11)
    wl = np.arange(380.0, 781.0, 3.0)
    m = rng.uniform(0.05, 1.0, 60)
    b = np.clip(0.6 - 0.45 * m + rng.normal(0, 0.03, 60), 0.05, None)
    base = 0.6 + 0.0004 * (wl - 380)
    spec = base * np.exp(-(np.outer(m, 0.6 * ss.melanin_absorption(wl)) + np.outer(b, 0.3 * ss.blood_absorption(wl))))
    spec *= np.exp(rng.normal(0, 0.02, spec.shape) + rng.normal(0, 0.05, (60, 1)))   # scatter + gloss per person
    f, detail = ss.fit_spectral(wl, spec)
    assert (f.sigma_b > 0).all() and (detail["sigma_deoxy"] > 0).all()
    assert f.sigma_b[1] > 1.3 * f.sigma_b[0]          # green (Q bands) over red; blue gets the Soret band
    assert (f.sigma_m > 0).all() and f.rms_log < 0.1
