# SPDX-License-Identifier: GPL-3.0-or-later
"""Real-world readouts for the sliders: years, centimetres, kilograms.

The plan's UI rule is that every slider shows its real value and units.
"""
from __future__ import annotations

import numpy as np

# MakeHuman's age mapping (slider 0..1 -> years): 0 -> 1, 0.1875 -> 11, 0.5 -> 25, 1 -> 90.
_AGE_KNOTS = np.array([0.0, 0.1875, 0.5, 1.0])
_AGE_YEARS = np.array([1.0, 11.0, 25.0, 90.0])
BODY_DENSITY = 1010.0  # kg/m^3, average whole-body density (lean ~1100, fat ~900)


def age_years(value: float) -> float:
    return float(np.interp(float(value), _AGE_KNOTS, _AGE_YEARS))


def age_value(years: float) -> float:
    """Inverse of :func:`age_years`."""
    return float(np.interp(float(years), _AGE_YEARS, _AGE_KNOTS))


def height_m(vertices: np.ndarray, up_axis: int = 2) -> float:
    v = np.asarray(vertices)
    return float(v[:, up_axis].max() - v[:, up_axis].min())


def triangulate_quads(faces: np.ndarray) -> np.ndarray:
    f = np.asarray(faces)
    return np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])


def volume_m3(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Enclosed volume by the divergence theorem (sum of signed tetrahedra).

    The Anny body is open at a few places (eyes, mouth), so this is a close
    estimate rather than an exact one; it is stable and fast (< 2 ms)."""
    v = np.asarray(vertices, dtype=np.float64)
    tri = triangulate_quads(faces) if np.asarray(faces).shape[1] == 4 else np.asarray(faces)
    a, b, c = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
    return float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


def mass_kg(vertices, faces, density: float = BODY_DENSITY) -> float:
    return volume_m3(vertices, faces) * density


def bmi(mass: float, height: float) -> float:
    return mass / max(height, 1e-6) ** 2


def readout(vertices, faces, phenotypes: dict) -> dict:
    """Everything the header strip shows, rounded for display."""
    h = height_m(vertices)
    m = mass_kg(vertices, faces)
    return {
        "height_cm": round(h * 100.0, 1),
        "mass_kg": round(m, 1),
        "bmi": round(bmi(m, h), 1),
        "age_years": round(age_years(phenotypes.get("age", 0.5)), 1),
    }
