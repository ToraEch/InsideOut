# SPDX-License-Identifier: GPL-3.0-or-later
"""Property-based tests (Hypothesis) for the numpy core."""
import json
import os

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from insideout.core import catalogue, measure, presets
from insideout.core.anny_eval import DEFAULT_DATA, AnnyBase, interpolation_coefficients

needs_data = pytest.mark.skipif(not os.path.exists(DEFAULT_DATA), reason="baked base data missing")
unit = st.floats(0.0, 1.0, allow_nan=False)
bipolar = st.floats(-1.0, 1.0, allow_nan=False)
SETTINGS = settings(max_examples=int(os.environ.get("INSIDEOUT_HYPOTHESIS_EXAMPLES", 40)), deadline=None,
                    suppress_health_check=[HealthCheck.too_slow])


@pytest.fixture(scope="module")
def base():
    return AnnyBase.load(DEFAULT_DATA)


@given(st.lists(st.floats(-5, 5, allow_nan=False), min_size=2, max_size=8, unique=True), st.floats(-10, 10))
def test_interpolation_is_a_partition_of_unity(anchors, value):
    a = np.sort(np.array(anchors))
    if np.min(np.diff(a)) < 1e-6:
        return
    w = interpolation_coefficients(value, a)
    assert w.sum() == pytest.approx(1.0)
    assert (w >= -1e-12).all()
    v = float(np.clip(value, a[0], a[-1]))
    assert float(w @ a) == pytest.approx(v, abs=1e-9)


@given(st.floats(1.0, 90.0))
def test_age_mapping_inverts(years):
    assert measure.age_years(measure.age_value(years)) == pytest.approx(years, abs=1e-6)


@given(st.floats(0.0, 1.0), st.floats(0.0, 1.0))
def test_age_mapping_is_monotonic(a, b):
    if a < b:
        assert measure.age_years(a) <= measure.age_years(b)


@given(st.floats(0.1, 10.0))
def test_volume_scales_with_the_cube(k):
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    f = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    assert measure.volume_m3(v * k, f) == pytest.approx(k ** 3, rel=1e-9)


names = st.text(st.characters(min_codepoint=33, max_codepoint=0x2FF), min_size=1, max_size=30)


@given(st.dictionaries(names, st.floats(-1, 1, allow_nan=False), max_size=30), names)
def test_preset_json_roundtrip(values, name):
    out = presets.from_json(presets.to_json(values, name))
    assert set(out) == set(values)
    for k in values:
        assert out[k] == pytest.approx(values[k], abs=1e-5)
    json.loads(presets.to_json(values, name))


@given(st.dictionaries(st.sampled_from(["age", "gender", "l-a-incr", "r-a-incr", "nose-x-up", "chin-y-incr"]),
                       bipolar, min_size=1),
       st.floats(0, 1), st.integers(0, 2 ** 31), st.sets(st.sampled_from(["age", "nose-x-up"])))
def test_randomise_invariants(values, amount, seed, locked):
    kinds = {"age": "PHENOTYPE", "gender": "PHENOTYPE"}
    values = {k: (abs(v) if kinds.get(k) else v) for k, v in values.items()}
    out = presets.randomise(values, kinds, amount, seed, locked)
    assert set(out) == set(values)
    for k, v in out.items():
        lo, hi = (0, 1) if kinds.get(k) else (-1, 1)
        assert lo <= v <= hi
        if k in locked:
            assert v == values[k]
        assert abs(v - values[k]) <= amount + 1e-12
    if "l-a-incr" in values and "r-a-incr" in values and values["l-a-incr"] == values["r-a-incr"]:
        assert out["l-a-incr"] == out["r-a-incr"]
    assert out == presets.randomise(values, kinds, amount, seed, locked)


@needs_data
@SETTINGS
@given(st.data())
def test_any_body_is_finite_and_human_sized(base, data):
    phen = {k: data.draw(unit, label=k) for k in base.phenotype_labels}
    picks = data.draw(st.lists(st.sampled_from(base.local_change_labels), max_size=20, unique=True))
    local = {k: data.draw(bipolar, label=k) for k in picks}
    v = base.rest_vertices(phen, local)
    assert np.isfinite(v).all()
    h = measure.height_m(v)
    assert 0.3 < h < 2.7, h  # Anny spans a baby (~0.5 m) to ~2.3 m; local scale changes add a little
    heads, tails = base.rest_bones(phen, local)
    assert np.isfinite(heads).all() and np.isfinite(tails).all()
    # bones stay inside the body's bounding box (with a small margin)
    lo, hi = v.min(0) - 0.05, v.max(0) + 0.05
    assert ((heads >= lo) & (heads <= hi)).all()


@pytest.fixture(scope="module")
def mirror(base):
    """Index of each vertex's mirror image across X (the base mesh is symmetric)."""
    t = base.arrays["template_vertices"].astype(np.float64)
    key = {tuple(np.round(p, 4)): i for i, p in enumerate(t)}
    m = np.array([key.get((round(-p[0], 4) + 0.0, round(p[1], 4), round(p[2], 4)), -1) for p in t])
    if (m < 0).mean() > 0.01:
        pytest.skip("template is not exactly symmetric")
    return m


@needs_data
@SETTINGS
@given(st.data())
def test_symmetric_settings_give_a_symmetric_body(base, mirror, data):
    """Phenotypes and paired L/R local changes with equal values keep the body mirror-symmetric."""
    phen = {k: data.draw(unit, label=k) for k in base.phenotype_labels}
    pairs = sorted({l[2:] for l in base.local_change_labels if l.startswith("l-")})
    chosen = data.draw(st.lists(st.sampled_from(pairs), max_size=8, unique=True))
    local = {}
    for p in chosen:
        v = data.draw(bipolar, label=p)
        local["l-" + p] = v
        local["r-" + p] = v
    raw = base.rest_vertices(phen, local)
    v = base.rest_vertices(phen, local, symmetric=True)
    ok = mirror >= 0
    mv = v[mirror[ok]] * np.array([-1, 1, 1])
    assert np.abs(mv - v[ok]).max() < 1e-9  # exact with symmetry on
    # the raw MakeHuman data is only nearly symmetric (up to ~1 cm at a few extreme vertices)
    assert np.abs(raw[mirror[ok]] * np.array([-1, 1, 1]) - raw[ok]).max() < 0.015
    # symmetrising moves nothing much
    assert np.abs(v - raw).max() < 0.008
    heads, tails = base.rest_bones(phen, local, symmetric=True)
    bm = base.bone_mirror
    assert (bm >= 0).all()
    np.testing.assert_allclose(heads[bm] * np.array([-1, 1, 1]), heads, atol=1e-9)


@needs_data
@SETTINGS
@given(st.data())
def test_catalogue_values_roundtrip_to_parameters(base, data):
    sl = catalogue.build_catalogue(base.phenotype_labels, base.local_change_labels)
    keys = data.draw(st.lists(st.sampled_from([s.key for s in sl]), max_size=15, unique=True))
    vals = {k: data.draw(bipolar if not k in base.phenotype_labels else unit, label=k) for k in keys}  # noqa: E713
    phen, local = catalogue.to_parameters(sl, vals)
    bykey = {s.key: s for s in sl}
    for k, v in vals.items():
        for p in bykey[k].params:
            if bykey[k].kind == "phenotype":
                assert phen[p] == v
            elif v != 0:
                assert local[p] == v
