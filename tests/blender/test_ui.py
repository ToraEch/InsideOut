# SPDX-License-Identifier: GPL-3.0-or-later
"""Panels and workspace: registration and draw logic that runs headless."""
import bpy

from insideout.core import catalogue
from insideout.ui import panels, workspace


def test_panels_registered():
    for cls in panels.CLASSES:
        assert hasattr(bpy.types, cls.__name__)
    assert all(c.bl_category == "InsideOut" for c in panels.CLASSES)


def test_operators_registered():
    for op in ("character_add", "reset", "randomise", "refit_rig", "pose_test", "preset_save", "preset_load",
               "floating_editor", "workspace_open", "lookdev_rebuild", "lookdev_apply", "groom_build",
               "texture_pass", "gen_texture", "gen_refresh"):
        assert hasattr(bpy.ops.insideout, op), op


def test_tab_enum_matches_catalogue():
    from insideout.base import builder
    rig = builder.create_character(bpy.context, "T")
    for t in catalogue.TAB_IDS:
        rig.insideout.tab = t
        assert rig.insideout.tab == t


def test_layout_plan():
    assert workspace.LAYOUT["library"]["ui_type"] == 'ASSETS'
    assert 0.1 < workspace.LAYOUT["library"]["factor"] < 0.35
    assert workspace.LAYOUT["viewport"]["category"] == panels.CATEGORY


def test_panel_polls_follow_tab():
    from insideout.base import builder
    rig = builder.create_character(bpy.context, "P")
    bpy.context.view_layer.objects.active = rig
    rig.insideout.tab = "RIG"
    assert panels.IO_PT_rig.poll(bpy.context)
    assert not panels.IO_PT_sliders.poll(bpy.context)
    rig.insideout.tab = "FACE"
    assert panels.IO_PT_sliders.poll(bpy.context)
    rig.insideout.tab = "SKIN"
    assert panels.IO_PT_skin.poll(bpy.context)
    rig.insideout.tab = "BODY"
    rig.insideout.search = "nose"
    assert panels.IO_PT_sliders.poll(bpy.context)
