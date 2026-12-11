# SPDX-License-Identifier: GPL-3.0-or-later
"""Crash cases: bad input must give a clear error, never a traceback or a broken scene."""
import json
import os

import bpy
import numpy as np
import pytest

import cc4_fixture
from insideout import cli
from insideout.base import builder
from insideout.core import presets

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "insideout", "data", "anny_base.npz")
needs_base = pytest.mark.skipif(not os.path.exists(DATA), reason="baked base data missing")


def _char(name="C"):
    assert bpy.ops.insideout.character_add(name=name) == {'FINISHED'}
    return bpy.context.view_layer.objects.active


BAD_PRESETS = ["", "{", "[]", "null", "42", '"text"', '{"format": "other"}',
               '{"format": "insideout.body/1"}', '{"format": "insideout.body/1", "values": []}',
               '{"format": "insideout.body/1", "values": {"age": "old"}}',
               '{"format": "insideout.body/1", "values": {"age": NaN}}',
               '{"format": "insideout.body/1", "values": {"age": Infinity}}',
               '{"format": "insideout.body/1", "values": {"age": true}}',
               "[" * 5000 + "]" * 5000]


@pytest.mark.parametrize("text", BAD_PRESETS, ids=range(len(BAD_PRESETS)))
def test_bad_preset_text_raises_valueerror(text):
    with pytest.raises(ValueError):
        presets.from_json(text)


def test_preset_not_utf8(tmp_path):
    p = tmp_path / "bin.json"
    p.write_bytes(b"\xff\xfe\x00garbage")
    with pytest.raises(ValueError):
        presets.load(p)


@needs_base
@pytest.mark.parametrize("text", BAD_PRESETS[:9], ids=range(9))
def test_bad_preset_file_leaves_body_untouched(tmp_path, text):
    rig = _char()
    before = {p.name: (p.uni, p.bi) for p in rig.insideout.params}
    p = tmp_path / "bad.json"
    p.write_text(text)
    with pytest.raises(RuntimeError, match="Error"):
        bpy.ops.insideout.preset_load('EXEC_DEFAULT', filepath=str(p))
    assert {p.name: (p.uni, p.bi) for p in rig.insideout.params} == before


@needs_base
def test_preset_with_unknown_and_out_of_range_values(tmp_path):
    rig = _char()
    p = tmp_path / "odd.json"
    p.write_text(json.dumps({"format": presets.FORMAT, "values": {"not-a-slider": 1, "age": 7.0, "nose-width1-incr": -9}}))
    assert bpy.ops.insideout.preset_load('EXEC_DEFAULT', filepath=str(p)) == {'FINISHED'}
    c = rig.insideout
    assert c.params["age"].uni == 1.0 and c.params["nose-width1-incr"].bi == -1.0


def test_missing_preset_file():
    with pytest.raises(OSError):
        presets.load("/nonexistent/dir/body.json")


@needs_base
def test_deleted_body_does_not_break_sliders():
    rig = _char()
    bpy.data.objects.remove(rig.insideout.body)
    rig.insideout.params["age"].uni = 0.9  # must not raise
    for op in (bpy.ops.insideout.refit_rig, bpy.ops.insideout.randomise, bpy.ops.insideout.reset):
        op()
    assert bpy.ops.insideout.pose_test(pose="SQUAT") in ({'FINISHED'}, {'CANCELLED'})


@needs_base
def test_deleted_rig_leaves_body_alone():
    rig = _char()
    body = rig.insideout.body
    bpy.data.objects.remove(rig)
    assert builder.characters(bpy.context) == []
    assert body.name in bpy.data.objects


@needs_base
def test_rig_in_edit_mode_rejects_ops():
    rig = _char()
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        assert not bpy.ops.insideout.character_add.poll()
        rig.insideout.params["age"].uni = 0.2  # slider edits during edit mode must not crash
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.insideout.refit_rig()
    assert rig.insideout.body is not None


@needs_base
def test_missing_base_data_is_reported(monkeypatch):
    monkeypatch.setattr(builder, "_BASE", None)
    def missing(cls, path=None):
        raise FileNotFoundError("x")
    monkeypatch.setattr(builder.AnnyBase, "load", classmethod(missing))
    with pytest.raises(RuntimeError, match="Base body data missing"):
        bpy.ops.insideout.character_add(name="X")
    assert builder.characters(bpy.context) == []


def test_corrupt_base_data_is_reported(tmp_path):
    from insideout.core.anny_eval import AnnyBase
    p = tmp_path / "anny_base.npz"
    p.write_bytes(b"PK\x03\x04 not really a zip")
    with pytest.raises((ValueError, OSError)):
        AnnyBase.load(p)


@pytest.mark.parametrize("argv", [[], ["nonsense"], ["rebuild-lookdev"], ["new-character", "--bogus"]])
def test_cli_bad_args_exit_cleanly(argv):
    with pytest.raises(SystemExit):
        cli.main(argv)


def test_cli_unknown_rig():
    with pytest.raises(SystemExit, match="no object named"):
        cli.main(["rebuild-lookdev", "--rig", "Nobody"])


def test_cli_bad_recipe(tmp_path):
    cc4_fixture.build("HeroA")
    for text in ("{", '{"no_such_field": 1}', "[]"):
        p = tmp_path / "r.json"
        p.write_text(text)
        with pytest.raises(SystemExit, match="recipe"):
            cli.main(["rebuild-lookdev", "--rig", "HeroA", "--recipe", str(p), "--no-groom"])


@needs_base
def test_cli_bad_preset(tmp_path):
    p = tmp_path / "b.json"
    p.write_text("[]")
    with pytest.raises(SystemExit, match="preset"):
        cli.main(["new-character", "--preset", str(p)])


def test_lookdev_on_cc4_missing_parts():
    rig = cc4_fixture.build("HeroA")
    for name in ("CC_Base_Eye", "CC_Base_Eyebrow"):
        o = bpy.data.objects.get(name)
        if o:
            bpy.data.objects.remove(o)
    bpy.context.view_layer.objects.active = rig
    try:
        r = bpy.ops.insideout.lookdev_rebuild()
    except RuntimeError as e:
        assert "Lookdev failed" in str(e)  # reported, not a crash
    else:
        assert r == {'FINISHED'}


def test_lookdev_on_plain_armature_is_refused():
    arm = bpy.data.objects.new("Plain", bpy.data.armatures.new("Plain"))
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    assert not bpy.ops.insideout.lookdev_rebuild.poll()


def test_missing_film_tools(monkeypatch, tmp_path):
    from insideout.wrap import film
    monkeypatch.setattr(film, "_bundled_dir", lambda: str(tmp_path), raising=False)
    monkeypatch.setattr(film, "_prefs_dir", lambda: str(tmp_path), raising=False)
    film._MODULES.clear() if hasattr(film, "_MODULES") else None
    with pytest.raises((FileNotFoundError, ImportError)):
        film.load("nb_does_not_exist")


@needs_base
def test_nan_never_reaches_mesh():
    rig = _char()
    p = rig.insideout.params["age"]
    for v in (float("nan"), float("inf"), -float("inf")):
        try:
            p.uni = v
        except (ValueError, TypeError):
            pass
    me = rig.insideout.body.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    assert np.isfinite(co).all()
