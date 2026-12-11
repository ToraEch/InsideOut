# SPDX-License-Identifier: GPL-3.0-or-later
import json
import os

import numpy as np
import pytest

from insideout.core import measure, poses, presets, roadmap, catalogue
from insideout.core.anny_eval import DEFAULT_DATA as DATA


def test_age_mapping_roundtrip():
    assert measure.age_years(0.0) == pytest.approx(1)
    assert measure.age_years(0.5) == pytest.approx(25)
    assert measure.age_years(1.0) == pytest.approx(90)
    for y in (1, 5, 11, 18, 25, 40, 70, 90):
        assert measure.age_years(measure.age_value(y)) == pytest.approx(y)


def test_volume_of_unit_cube():
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    f = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    assert measure.volume_m3(v, f) == pytest.approx(1.0)
    assert measure.volume_m3(v * 2, f) == pytest.approx(8.0)


@pytest.mark.skipif(not os.path.exists(DATA), reason="baked base data missing")
def test_default_body_readout_is_human():
    from insideout.core.anny_eval import AnnyBase
    b = AnnyBase.load(DATA)
    r = measure.readout(b.rest_vertices(), b.faces(), {"age": 0.5})
    assert 150 < r["height_cm"] < 185
    assert 40 < r["mass_kg"] < 90
    assert 17 < r["bmi"] < 28
    heavy = measure.readout(b.rest_vertices({"weight": 1.0}), b.faces(), {})
    assert heavy["mass_kg"] > r["mass_kg"] + 5


def test_preset_roundtrip(tmp_path):
    p = tmp_path / "b.json"
    presets.save(p, {"age": 0.3, "nose-trans-up": -0.25}, "Test")
    assert presets.load(p) == {"age": 0.3, "nose-trans-up": -0.25}
    assert json.loads(p.read_text())["format"] == presets.FORMAT
    with pytest.raises(ValueError):
        presets.from_json(json.dumps({"format": "other", "values": {}}))


def test_randomise_respects_locks_bounds_and_symmetry():
    vals = {"age": 0.5, "gender": 0.5, "l-upperarm-fat-incr": 0.0, "r-upperarm-fat-incr": 0.0, "nose-trans-up": 0.9}
    kinds = {"age": "PHENOTYPE", "gender": "PHENOTYPE"}
    out = presets.randomise(vals, kinds, amount=1.0, seed=3, locked={"gender"})
    assert out["gender"] == 0.5
    assert 0 <= out["age"] <= 1
    assert -1 <= out["nose-trans-up"] <= 1
    assert out["l-upperarm-fat-incr"] == out["r-upperarm-fat-incr"]
    assert out == presets.randomise(vals, kinds, amount=1.0, seed=3, locked={"gender"})
    only = presets.randomise(vals, kinds, 1.0, 4, only={"age"})
    assert only["nose-trans-up"] == 0.9


@pytest.mark.skipif(not os.path.exists(DATA), reason="baked base data missing")
def test_pose_bones_exist():
    from insideout.core.anny_eval import AnnyBase
    bones = set(AnnyBase.load(DATA).bone_labels)
    for pid, label, icon, rots in poses.POSES:
        for bone, axis, deg in rots:
            assert bone in bones, (pid, bone)
            assert axis in "XYZ" and -180 <= deg <= 180


def test_roadmap_tabs_exist():
    assert set(roadmap.PLANNED) <= set(catalogue.TAB_IDS)
