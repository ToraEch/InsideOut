# SPDX-License-Identifier: GPL-3.0-or-later
import os

import pytest

from insideout.core import catalogue
from insideout.core.anny_eval import AnnyBase
from insideout.core.anny_eval import DEFAULT_DATA as DATA

PHEN = ["gender", "age", "muscle", "weight", "height", "proportions", "cupsize", "firmness",
        "african", "asian", "caucasian"]
LOCAL = ["l-upperarm-fat-incr", "r-upperarm-fat-incr", "nose-trans-up", "measure-waist-circ-incr",
         "bulge-incr", "l-ear-lobe-incr", "r-ear-lobe-incr", "head-age-incr"]


def test_humanise():
    assert catalogue.humanise("l-ear-lobe-incr") == ("L", "ear", "Lobe", ("less", "more"))
    side, region, text, d = catalogue.humanise("nose-trans-up")
    assert (side, region, text, d) == ("", "nose", "Move down to up", ("down", "up"))
    assert catalogue.humanise("nose-trans-out")[2] == "Shift sideways"
    assert catalogue.humanise("l-ear-trans-out")[2] == "Move in to out"
    assert catalogue.humanise("l-upperarm-fat-incr", "Arms")[2] == "Upper arm fat"
    assert catalogue.humanise("neck-scale-vert-incr")[2] == "Height"
    assert catalogue.humanise("l-eye-corner1-up")[2] == "Outer corner height"
    assert catalogue.humanise("measure-waist-circ-incr")[2] == "Waist circumference"
    assert catalogue.humanise("bulge-incr")[2] == "Groin volume"


def test_symmetric_pairs_merge():
    s = catalogue.build_catalogue(PHEN, LOCAL, symmetric=True)
    keys = [x.key for x in s]
    assert "lr:upperarm-fat-incr" in keys
    pair = next(x for x in s if x.key == "lr:upperarm-fat-incr")
    assert pair.params == ("l-upperarm-fat-incr", "r-upperarm-fat-incr")
    assert len(keys) == len(set(keys))


def test_asymmetric_split():
    s = catalogue.build_catalogue(PHEN, LOCAL, symmetric=False)
    l = next(x for x in s if x.key == "l-upperarm-fat-incr")
    r = next(x for x in s if x.key == "r-upperarm-fat-incr")
    assert l.side == "L" and r.side == "R" and l.lr_pair == r.lr_pair


def test_every_parameter_covered_once():
    for sym in (True, False):
        s = catalogue.build_catalogue(PHEN, LOCAL, symmetric=sym)
        params = [p for x in s for p in x.params]
        assert sorted(params) == sorted(PHEN + LOCAL)


def test_routing():
    s = {x.key: x for x in catalogue.build_catalogue(PHEN, LOCAL)}
    assert s["nose-trans-up"].tab == "FACE"
    assert s["bulge-incr"].tab == "ANATOMY"
    assert s["measure-waist-circ-incr"].group == "Measurements"
    assert s["cupsize"].group == "Chest"
    assert s["age"].kind == "phenotype" and s["age"].soft_min == 0.0
    assert s["african"].default == pytest.approx(1 / 3)


def test_search_crosses_tabs_and_needs_all_words():
    s = catalogue.build_catalogue(PHEN, LOCAL)
    g = catalogue.groups(s, "BODY", "nose")
    assert [x.name for x in g] == ["Nose"]
    g = catalogue.groups(s, "BODY", "arm fat")
    assert [x.key for x in g[0].sliders] == ["lr:upperarm-fat-incr"]
    assert catalogue.groups(s, "BODY", "zzz") == []


def test_to_parameters():
    s = catalogue.build_catalogue(PHEN, LOCAL)
    phen, local = catalogue.to_parameters(s, {"age": 0.7, "lr:upperarm-fat-incr": 0.5, "nose-trans-up": 0.0})
    assert phen == {"age": 0.7}
    assert local == {"l-upperarm-fat-incr": 0.5, "r-upperarm-fat-incr": 0.5}


@pytest.mark.skipif(not os.path.exists(DATA), reason="baked base data missing")
def test_full_catalogue_has_no_unrouted_sliders():
    b = AnnyBase.load(DATA)
    s = catalogue.build_catalogue(b.phenotype_labels, b.local_change_labels)
    assert not [x for x in s if x.group == "Other"]
    assert {x.tab for x in s} <= set(catalogue.TAB_IDS)
    params = [p for x in s for p in x.params]
    assert sorted(params) == sorted(b.phenotype_labels + b.local_change_labels)
    labels = [x.label for x in s]
    assert all(l and l[0].isupper() for l in labels)
    # no two sliders in one group share a name (the first screenshots had three "Move" sliders)
    for g in {x.group for x in s}:
        names = [x.label for x in s if x.group == g]
        assert len(names) == len(set(names)), (g, sorted(names))
    for sym in (False,):
        split = catalogue.build_catalogue(b.phenotype_labels, b.local_change_labels, symmetric=sym)
        for g in {x.group for x in split}:
            names = [x.label for x in split if x.group == g]
            assert len(names) == len(set(names)), g
