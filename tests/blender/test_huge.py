# SPDX-License-Identifier: GPL-3.0-or-later
"""Big scenes and time budgets: a crowd of characters must stay responsive.

Budgets are generous for slow CI runners; ``--nightly`` runs the larger crowd."""
import os
import time

import bpy
import pytest

from insideout.base import builder

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "insideout", "data", "anny_base.npz")
pytestmark = pytest.mark.skipif(not os.path.exists(DATA), reason="baked base data missing")
SLOW = float(os.environ.get("INSIDEOUT_BUDGET_SCALE", 1.0))


def _crowd(n):
    rigs = []
    for i in range(n):
        bpy.context.scene.cursor.location = (i % 10, i // 10, 0)
        assert bpy.ops.insideout.character_add(name=f"Crowd{i}") == {'FINISHED'}
        rigs.append(bpy.context.view_layer.objects.active)
    return rigs


def _crowd_test(n, add_budget, edit_budget):
    t = time.perf_counter()
    rigs = _crowd(n)
    add = (time.perf_counter() - t) / n
    assert add < add_budget * SLOW, f"adding a character took {add:.2f} s"
    assert len(builder.characters(bpy.context)) == n
    # one slider edit on one character must not scale with the crowd
    rig = rigs[-1]
    bpy.context.view_layer.objects.active = rig
    t = time.perf_counter()
    for k in range(10):
        rig.insideout.params["muscle"].uni = k / 10
    edit = (time.perf_counter() - t) / 10
    assert edit < edit_budget * SLOW, f"a slider edit took {edit * 1000:.0f} ms with {n} characters"
    heights = {round(r.insideout.height_cm, 1) for r in rigs[:-1]}
    assert heights == {162.6}, "editing one character changed another"


def test_ten_characters():
    _crowd_test(10, add_budget=2.0, edit_budget=0.25)


@pytest.mark.nightly
def test_fifty_characters():
    _crowd_test(50, add_budget=2.0, edit_budget=0.25)


def test_slider_burst_budget():
    """Dragging a slider fires many updates; 60 of them must finish within 6 s."""
    assert bpy.ops.insideout.character_add(name="Drag") == {'FINISHED'}
    rig = bpy.context.view_layer.objects.active
    p = rig.insideout.params["nose-width1-incr"]
    t = time.perf_counter()
    for k in range(60):
        p.bi = (k % 20) / 10 - 1
    assert time.perf_counter() - t < 6.0 * SLOW


def test_save_and_reload_crowd(tmp_path):
    _crowd(5)
    path = str(tmp_path / "crowd.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    t = time.perf_counter()
    bpy.ops.wm.open_mainfile(filepath=path)
    assert time.perf_counter() - t < 10 * SLOW
    rigs = builder.characters(bpy.context)
    assert len(rigs) == 5
    rigs[0].insideout.params["age"].uni = 0.8  # still live after reload
    assert rigs[0].insideout.height_cm != rigs[1].insideout.height_cm
