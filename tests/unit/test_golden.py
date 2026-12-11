# SPDX-License-Identifier: GPL-3.0-or-later
"""Golden bodies: fixed slider settings must keep giving the same body.

Any change to the evaluator, the bake or the slider maths that moves a vertex
shows up here. If the change is intended, refresh the numbers with
``python -m pytest tests/unit/test_golden.py --update-goldens`` and say why in the PR.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from insideout.core import measure
from insideout.core.anny_eval import DEFAULT_DATA, AnnyBase

pytestmark = pytest.mark.skipif(not DEFAULT_DATA.exists(), reason="baked base data missing")
GOLDEN = Path(__file__).resolve().parent.parent / "golden" / "bodies.json"

BODIES = {
    "default": ({}, {}),
    "tall_muscular": ({"height": 0.95, "muscle": 0.9, "weight": 0.4, "gender": 0.0}, {}),
    "heavy_older": ({"weight": 0.95, "age": 0.85, "gender": 1.0}, {}),
    "child": ({"age": 0.08, "height": 0.4}, {}),
    "slim_young_female": ({"gender": 1.0, "age": 0.4, "weight": 0.1, "cupsize": 0.8, "firmness": 0.9}, {}),
    "ancestry_mix": ({"african": 0.7, "asian": 0.2, "caucasian": 0.1}, {}),
    "face_locals": ({}, {"nose-width1-incr": 1.0, "chin-prominent-incr": -0.6, "l-ear-flap-incr": 0.8}),
    "limits": ({k: 1.0 for k in ("gender", "age", "muscle", "weight", "height", "proportions")}, {}),
}


def _stats(base, phen, local):
    v = base.rest_vertices(phen, local)
    heads, tails = base.rest_bones(phen, local)
    tris = base.faces()
    return {
        "height_cm": round(measure.height_m(v) * 100, 4),
        "mass_kg": round(measure.mass_kg(v, tris), 4),
        "centroid": [round(float(x), 6) for x in v.mean(0)],
        "bbox_min": [round(float(x), 6) for x in v.min(0)],
        "bbox_max": [round(float(x), 6) for x in v.max(0)],
        "vert_l2": round(float(np.linalg.norm(v)), 5),
        "probe": [round(float(x), 6) for x in v[::997].ravel()],
        "bone_l2": round(float(np.linalg.norm(heads) + np.linalg.norm(tails)), 5),
    }


@pytest.fixture(scope="module")
def base():
    return AnnyBase.load()


@pytest.fixture(scope="module")
def actual(base):
    return {name: _stats(base, *spec) for name, spec in BODIES.items()}


def test_golden_bodies(actual, update_goldens):
    if update_goldens or not GOLDEN.exists():
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(actual, indent=1, sort_keys=True) + "\n")
        if update_goldens:
            pytest.skip("goldens rewritten")
    want = json.loads(GOLDEN.read_text())
    assert set(want) == set(BODIES), "golden list changed: run with --update-goldens"
    for name, stats in actual.items():
        for key, value in stats.items():
            np.testing.assert_allclose(value, want[name][key], atol=2e-4, rtol=1e-5,
                                       err_msg=f"{name}.{key} moved")


def test_goldens_are_distinct(actual):
    heights = [s["height_cm"] for s in actual.values()]
    assert len(set(heights)) >= 6  # the presets really are different bodies
