# SPDX-License-Identifier: GPL-3.0-or-later
"""Face shapes from ICT-FaceKit on an InsideOut character."""
import os

import bpy
import numpy as np
import pytest

from insideout.core import face_transfer as ft

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "insideout", "data")
pytestmark = pytest.mark.skipif(
    not (os.path.exists(os.path.join(DATA, "anny_base.npz")) and os.path.exists(os.path.join(DATA, "ict_face.npz"))),
    reason="baked base or ICT face data missing")


@pytest.fixture(scope="module")
def ict():
    return ft.IctFace.load()


def _char():
    assert bpy.ops.insideout.character_add(name="HeroA") == {'FINISHED'}
    return bpy.context.view_layer.objects.active


def _key_co(obj, name):
    kb = obj.data.shape_keys.key_blocks[name]
    a = np.empty(len(kb.data) * 3, np.float32)
    kb.data.foreach_get("co", a)
    return a.reshape(-1, 3)


def test_build_face_shapes(ict):
    from insideout.wrap import face
    rig = _char()
    rep = face.build(rig, ict)
    assert rep["shapes"] == 53 and rep["residual_mm"] < 1.0
    body = rig.insideout.body
    names = face.shape_names(rig)
    assert "jawOpen" in names and "eyeBlinkLeft" in names and "mouthSmileRight" in names
    basis = _key_co(body, "Basis")
    d = _key_co(body, "jawOpen") - basis
    moved = np.linalg.norm(d, axis=1)
    assert 0.02 < moved.max() < 0.06            # the chin drops a few centimetres
    assert d[moved.argmax(), 2] < 0             # downwards
    # nothing below the neck moves
    feet = basis[:, 2] < 0.5
    assert np.abs(d[feet]).max() == 0
    # blinks are one-sided: the left blink moves the character's left (+X) eye
    bl = np.linalg.norm(_key_co(body, "eyeBlinkLeft") - basis, axis=1)
    i = bl.argmax()
    assert basis[i, 0] > 0.01 and bl.max() > 0.004
    # face parts: eyes, teeth, tongue, lashes, driven by the body's keys
    parts = bpy.data.objects[rig.name + face.PARTS_SUFFIX]
    assert len(parts.data.materials) == len(face.PART_SET)
    assert face.EYE_UV in parts.data.uv_layers
    assert bpy.data.materials["IO_Face_eyeball_l"].get("io_eye")
    # the strip that closed the base lips is see-through, and only a strip
    slot = body.data.materials.find(face.SEAM_MATERIAL)
    assert slot >= 0
    mi = np.empty(len(body.data.polygons), np.int32)
    body.data.polygons.foreach_get("material_index", mi)
    assert 4 <= (mi == slot).sum() < 200
    assert {g.name for g in parts.vertex_groups} == {"head", "eye.L", "eye.R"}
    kb = parts.data.shape_keys.key_blocks["jawOpen"]
    assert kb.driver_add("value").driver.variables[0].targets[0].id == body.data.shape_keys
    body.data.shape_keys.key_blocks["jawOpen"].value = 1.0
    bpy.context.view_layer.update()
    # the base mesh's own eyes and teeth are masked
    mod = body.modifiers[face.MASK_NAME]
    assert mod.type == 'MASK' and mod.invert_vertex_group and body.modifiers[0].name == face.MASK_NAME
    assert bpy.ops.insideout.face_reset() == {'FINISHED'}
    assert body.data.shape_keys.key_blocks["jawOpen"].value == 0.0


def test_reshape_keeps_face_offsets(ict):
    from insideout.base import builder
    from insideout.wrap import face
    rig = _char()
    face.build(rig, ict)
    assert {"height", "weight"} <= set(rig.insideout.params.keys())
    body = rig.insideout.body
    before = _key_co(body, "jawOpen") - _key_co(body, "Basis")
    from insideout.ui.ops import _set_values
    _set_values(rig, {"height": 0.9, "weight": 0.8})
    after = _key_co(body, "jawOpen") - _key_co(body, "Basis")
    np.testing.assert_allclose(after, before, atol=1e-6)
    v, _, _ = builder.evaluate(rig.insideout)
    np.testing.assert_allclose(_key_co(body, "Basis"), v, atol=1e-5)


def test_operator_and_missing_data(monkeypatch):
    from insideout.wrap import face
    _char()
    assert bpy.ops.insideout.face_build() == {'FINISHED'}

    def missing(*a, **k):
        raise FileNotFoundError("x")
    monkeypatch.setattr(ft.IctFace, "load", classmethod(lambda cls, *a: missing()))
    with pytest.raises(RuntimeError):
        bpy.ops.insideout.face_build()
    assert face.shape_names(bpy.context.view_layer.objects.active)
