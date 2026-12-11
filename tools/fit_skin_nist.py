# SPDX-License-Identifier: GPL-3.0-or-later
"""Fit the melanin / blood skin colour model to NIST's measured skin reflectance.

    python tools/fit_skin_nist.py nist_skinrefl_v3.txt [--out insideout/data/skin_fit.json]

Data: NIST Reference Data Set of Human Skin Reflectance (100 people, 250-2500 nm,
public-domain US government data, https://doi.org/10.18434/M38597). Only the fitted
coefficients and a per-person summary are written; the spectra themselves stay local."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from insideout.core import skin_spectra as ss  # noqa: E402


def read_nist(path):
    """-> wavelengths (n,), average spectra (people, n)."""
    with open(path, encoding="cp1252") as f:
        rows = [line.rstrip("\r\n").split(",") for line in f]
    head = next(i for i, r in enumerate(rows) if r and r[0].strip().lower().startswith("wavelength"))
    cols = [j for j, c in enumerate(rows[head]) if c.strip().lower() == "average"]
    data = [r for r in rows[head + 1:] if r and r[0].strip()]
    wl = np.array([float(r[0]) for r in data])
    spec = np.array([[float(r[j]) for j in cols] for r in data]).T
    return wl, spec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "insideout", "data", "skin_fit.json"))
    a = ap.parse_args(argv)
    wl, spec = read_nist(a.data)
    f, detail = ss.fit_spectral(wl, spec)
    alb = detail["albedo"]
    order = np.argsort(f.melanin)
    rep = {
        "source": "NIST Reference Data Set of Human Skin Reflectance, doi:10.18434/M38597 (public domain)",
        "people": int(len(alb)),
        "model": "albedo = base * exp(-(melanin * sigma_m + blood * sigma_b)), linear ACEScg, D65",
        "base": f.base.round(5).tolist(), "sigma_m": f.sigma_m.round(5).tolist(),
        "sigma_b": f.sigma_b.round(5).tolist(), "sigma_deoxy": np.round(detail["sigma_deoxy"], 5).tolist(),
        "rms_log": round(f.rms_log, 5), "worst_rel": round(f.worst_rel, 4),
        "spectral_rms_log": round(detail["spectral_rms_log"], 5),
        "method": "fit_spectral: melanin lambda^-3.33 (Jacques 1998), haemoglobin at 75% saturation (Prahl 1999)",
        "melanin_range": [round(float(f.melanin.min()), 3), round(float(f.melanin.max()), 3)],
        "blood_range": [round(float(f.blood.min()), 3), round(float(f.blood.max()), 3)],
        # a few measured people across the range, as test anchors (albedo, fitted m, b)
        "anchors": [{"albedo": alb[i].round(4).tolist(), "melanin": round(float(f.melanin[i]), 4),
                     "blood": round(float(f.blood[i]), 4)} for i in order[np.linspace(0, len(order) - 1, 7).astype(int)]],
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps({k: rep[k] for k in ("people", "base", "sigma_m", "sigma_b", "sigma_deoxy", "rms_log", "worst_rel",
                                          "spectral_rms_log", "melanin_range", "blood_range")}))


if __name__ == "__main__":
    main()
