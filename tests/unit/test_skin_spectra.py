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
