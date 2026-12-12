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
    keys = body.data.shape_keys.key_blocks
    assert all(keys[n].value == 0.0 for n in names)     # a fresh face is neutral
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
    assert len(parts.data.materials) == len(face.PART_SET) + 1    # + the clear cornea
    assert face.EYE_UV in parts.data.uv_layers
    assert bpy.data.materials["IO_Face_eyeball_l"].get("io_eye")
    # the base mouth lining is see-through (ICT's socket shows), and only that
    slot = body.data.materials.find(face.SEAM_MATERIAL)
    lining = body.data.materials.find(face.LINING_MATERIAL)
    assert slot >= 0 and lining >= 0
    mi = np.empty(len(body.data.polygons), np.int32)
    body.data.polygons.foreach_get("material_index", mi)
    assert 50 <= (mi == slot).sum() + (mi == lining).sum() < 1500 and (mi == lining).sum() > 0
    assert parts.data.materials.find("IO_Face_cornea") >= 0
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


def test_gaze_turns_the_eyeballs(ict):
    from mathutils import Vector
    from insideout.wrap import face
    rig = _char()
    rep = face.build(rig, ict)
    assert rep["gaze_drivers"] == 2
    keys = rig.insideout.body.data.shape_keys.key_blocks

    def gaze(bone):
        bpy.context.view_layer.update()
        ev = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
        pb = ev.pose.bones[bone]
        fc = rig.animation_data.drivers.find(f'pose.bones["{bone}"].rotation_axis_angle', index=0)
        assert fc.driver.is_simple_expression          # runs without Python auto-run
        rest = pb.bone.matrix_local.to_3x3()
        rot = rest @ pb.matrix_basis.to_3x3() @ rest.inverted()     # the head stays at rest here
        return rot @ Vector((0.0, -1.0, 0.0))

    assert gaze("eye.L").x == pytest.approx(0.0, abs=1e-6)
    keys["eyeLookOutLeft"].value = 1.0
    assert gaze("eye.L").x > 0.4                       # the character's left eye looks to its left (+X)
    keys["eyeLookOutLeft"].value = 0.0
    keys["eyeLookInRight"].value = 1.0
    assert gaze("eye.R").x > 0.4                       # the right eye looks in, also toward +X
    keys["eyeLookInRight"].value = 0.0
    keys["eyeLookUpLeft"].value = 1.0
    assert gaze("eye.L").z > 0.3


def test_face_rig_has_no_dependency_cycles(ict, capfd):
    from insideout.wrap import face
    rig = _char()
    face.build(rig, ict)
    capfd.readouterr()
    bpy.context.view_layer.depsgraph.update()
    bpy.context.evaluated_depsgraph_get()
    rig.update_tag()
    rig.insideout.body.update_tag()
    bpy.context.view_layer.update()
    bpy.context.scene.frame_set(bpy.context.scene.frame_current + 1)
    out = capfd.readouterr()
    assert "cycle" not in (out.out + out.err).lower(), out
    # the gaze reads the shape-key datablock: the body object depends on the armature, so
    # reading it from the eye bones made a cycle in the full scene (seen in Blender's log)
    key = rig.insideout.body.data.shape_keys
    for fc in rig.animation_data.drivers:
        for v in fc.driver.variables:
            for t in v.targets[:1]:
                assert t.id_type == 'KEY' and t.id == key, (fc.data_path, t.id_type)


def test_blink_closes_the_eye(ict):
    """The transferred blink left the eye showing at the inner corner (gate 6)."""
    from insideout.base import builder
    from insideout.wrap import face
    rig = _char()
    face.build(rig, ict)
    body = rig.insideout.body
    verts, _, _ = builder.evaluate(rig.insideout)
    h = face.head(verts)
    for key, eye in (("eyeBlinkLeft", "eye_l"), ("eyeBlinkRight", "eye_r")):
        co = _key_co(body, key)[h.vertices]
        shown = ft.eye_showing(co, h.faces, h.anchors[eye], h.anchors[f"{eye}_radius"])
        assert len(shown) <= 2, (key, len(shown))
        rest = ft.eye_showing(verts[h.vertices], h.faces, h.anchors[eye], h.anchors[f"{eye}_radius"])
        assert len(rest) > 100                                   # open at rest


def test_lip_line_is_creased_for_subdivision(ict):
    """Subdivision drew the lips' meeting line apart and showed a dark slit at rest."""
    from insideout.wrap import face
    rig = _char()
    face.build(rig, ict)
    me = rig.insideout.body.data
    cr = np.zeros(len(me.edges), np.float32)
    me.attributes["crease_edge"].data.foreach_get("value", cr)
    mouth = {i for i, m in enumerate(me.materials) if m and m.name in (face.SEAM_MATERIAL, face.LINING_MATERIAL)}
    creased = set(np.nonzero(cr > 0.99)[0].tolist())
    assert len(creased) > 20
    sides = {e: set() for e in creased}
    keys = {tuple(sorted(e.vertices)): e.index for e in me.edges}
    for p in me.polygons:
        for k in p.edge_keys:
            e = keys[tuple(sorted(k))]
            if e in sides:
                sides[e].add(p.material_index in mouth)
    assert all(s == {True, False} for s in sides.values())
