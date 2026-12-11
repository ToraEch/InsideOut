# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from insideout.core import texstack as ts

TILES = {1001: 8192, 1002: 4096, 1003: 4096, 1004: 4096}


def test_map_specs():
    assert len(set(ts.MAP_IDS)) == len(ts.MAP_IDS)
    for m in ts.MAPS:
        assert len(m.default) == m.channels and m.bits in (16, 32)
        assert m.colorspace in (ts.ACESCG, ts.RAW)
    # colour in ACEScg, data stays raw (plan: "Colour and output")
    assert ts.SPEC["albedo_detail"].colorspace == ts.ACESCG and ts.SPEC["roughness"].colorspace == ts.RAW
    assert ts.SPEC["displacement"].bits == 32


def test_default_stack_and_roundtrip():
    st = ts.default_stack("HeroA", TILES)
    assert {la.map for la in st.layers} == set(ts.MAP_IDS)
    st.add(ts.Layer("Views", "AI_PAINT", "albedo_detail", source="/t/HeroA_albedo_detail.<UDIM>.exr",
                    meta={"model": "RealVisXL", "seed": 7}))
    st.add(ts.Layer("Scar", "HAND_PAINT", "albedo_detail", "MULTIPLY", 0.8, source="/t/scar.<UDIM>.exr"))
    back = ts.from_json(ts.to_json(st))
    assert back.tiles == TILES
    assert [la.name for la in back.for_map("albedo_detail")] == ["Base", "Views", "Scar"]
    assert back.for_map("albedo_detail")[1].meta["seed"] == 7


def test_layers_sort_by_kind_not_insertion():
    st = ts.Stack("H", TILES)
    st.add(ts.Layer("Dirt", "WEAR", "roughness"))
    st.add(ts.Layer("Base", "PROCEDURAL", "roughness"))
    assert [la.name for la in st.for_map("roughness")] == ["Base", "Dirt"]


@pytest.mark.parametrize("bad", [dict(map="nope"), dict(kind="GLOW"), dict(blend="SCREEN"), dict(opacity=1.5),
                                 dict(kind="HAND_PAINT", source="/t/flat.exr")])
def test_bad_layers_refused(bad):
    kw = dict(name="x", kind="PROCEDURAL", map="roughness")
    kw.update(bad)
    with pytest.raises(ValueError):
        ts.Stack("H", TILES).add(ts.Layer(**kw))


def test_duplicate_layer_name():
    st = ts.default_stack("H", TILES)
    with pytest.raises(ValueError, match="already"):
        st.add(ts.Layer("Base", "PROCEDURAL", "roughness"))


def test_concept_only_layers_are_flagged():
    st = ts.default_stack("H", TILES)
    st.add(ts.Layer("Qwen look", "AI_PAINT", "albedo_detail", source="/t/q.<UDIM>.exr", shipping=False))
    assert st.shipping_ok() == ["albedo_detail/Qwen look"]
    st.layers[-1].enabled = False
    assert st.shipping_ok() == []


@pytest.mark.parametrize("text", ["", "[]", '{"format": "x"}', '{"format": "insideout.texstack/1", "layers": [{"name": "a",'
                                  ' "kind": "BAD", "map": "roughness"}]}'])
def test_bad_json(text):
    with pytest.raises((ValueError, TypeError)):
        ts.from_json(text)


def test_udim_path():
    assert ts.udim_path("/tex/", "HeroA", "roughness", "v003") == "/tex/HeroA_v003_roughness.<UDIM>.exr"


def test_skin_albedo_behaves_like_skin():
    fair, dark = ts.skin_albedo(0.05, 0.5), ts.skin_albedo(0.95, 0.5)
    assert (fair > dark).all() and fair.max() < 0.85 and dark.min() > 0.0
    for m in np.linspace(0, 1, 11):
        c = ts.skin_albedo(m, 0.5)
        assert c[0] >= c[1] >= c[2]  # skin is always redder than it is blue
    flushed = ts.skin_albedo(0.3, *ts.blood_controls(0.5, flush=1.0))
    base = ts.skin_albedo(0.3, 0.5)
    assert flushed[0] / flushed[1] > base[0] / base[1]  # flushing reddens
    pale = ts.skin_albedo(0.3, *ts.blood_controls(0.5, pale=1.0))
    assert pale[0] / pale[1] < base[0] / base[1]
    cold = ts.skin_albedo(0.3, *ts.blood_controls(0.5, cold=1.0))
    assert cold[2] / cold[0] > base[2] / base[0]  # cold skin turns bluish
    # vectorised over a texture
    img = ts.skin_albedo(np.full((4, 4), 0.3), np.full((4, 4), 0.5))
    assert img.shape == (4, 4, 3)


def test_skin_fit_file_is_validated(tmp_path, monkeypatch):
    import json
    saved = (ts.MELANIN_SIGMA, ts.BLOOD_SIGMA, ts.DEOXY_SIGMA, ts.BASE_ALBEDO, ts.SKIN_SOURCE)
    try:
        good = tmp_path / "fit.json"
        good.write_text(json.dumps(dict(sigma_m=[1, 2, 3], sigma_b=[0.1, 0.5, 0.3], sigma_deoxy=[0.2, 0.4, 0.3],
                                        base=[0.6, 0.5, 0.4], source="test data")))
        assert ts._load_skin_fit(good) and ts.SKIN_SOURCE == "test data"
        np.testing.assert_allclose(ts.skin_albedo(0, 0), (0.6, 0.5, 0.4))
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps(dict(sigma_m=[1, 2, 3], sigma_b=[-0.1, 0.5, 0.3], sigma_deoxy=[0, 0, 0],
                                       base=[0.6, 0.5, 0.4])))
        assert not ts._load_skin_fit(bad)          # blood that brightens skin is refused
        assert not ts._load_skin_fit(tmp_path / "missing.json")
    finally:
        ts.MELANIN_SIGMA, ts.BLOOD_SIGMA, ts.DEOXY_SIGMA, ts.BASE_ALBEDO, ts.SKIN_SOURCE = saved
