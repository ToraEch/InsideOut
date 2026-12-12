# SPDX-License-Identifier: GPL-3.0-or-later
"""Panels and workspace: registration and draw logic that runs headless."""
import bpy
import pytest

from insideout.core import catalogue
from insideout.ui import panels, workspace


def test_panels_registered():
    for cls in panels.CLASSES:
        assert hasattr(bpy.types, cls.__name__)
    assert all(c.bl_category == "InsideOut" for c in panels.CLASSES)


def test_operators_registered():
    for op in ("character_add", "reset", "randomise", "refit_rig", "pose_test", "preset_save", "preset_load",
               "floating_editor", "workspace_open", "lookdev_rebuild", "lookdev_apply", "groom_build",
               "texture_pass", "gen_texture", "gen_refresh", "viewpaint", "viewpaint_bake", "viewpaint_guides",
               "face_build", "face_reset", "body_fit", "body_fit_clear",
               "corrective_add", "correctives_solve", "micro_detail", "split_pigments"):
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


def _icons():
    return set(bpy.types.UILayout.bl_rna.functions["prop"].parameters["icon"].enum_items.keys())


def test_every_icon_exists_in_blender():
    from insideout.core import poses
    icons = _icons()
    used = {t[2] for t in catalogue.TABS} | {p[2] for p in poses.POSES}
    used |= set(catalogue.GROUP_ICON.values()) | set(catalogue.GROUP_ICON_OVERRIDE.values())
    used |= {v[2] for v in catalogue.REGION_GROUP.values()} | {catalogue.MEASURE_GROUP[2]}
    missing = used - icons
    assert not missing, missing


def test_percent_sliders_drive_values():
    from insideout.base import builder
    rig = builder.create_character(bpy.context, "Pct")
    c = rig.insideout
    c.params["muscle"].pct_uni = 80
    assert c.params["muscle"].uni == pytest.approx(0.8)
    c.params["nose-hump-incr"].pct_bi = -40
    assert c.params["nose-hump-incr"].bi == pytest.approx(-0.4)
    c.params["nose-hump-incr"].pct_bi = 500  # clamped
    assert c.params["nose-hump-incr"].bi == pytest.approx(1.0)


def test_slider_captions_show_units():
    from insideout.base import builder
    rig = builder.create_character(bpy.context, "Cap")
    sl = {s.key: s for s in builder.sliders()}
    assert panels.slider_text(rig.insideout, sl["height"]).endswith(" cm)")
    assert "BMI" in panels.slider_text(rig.insideout, sl["weight"])
    assert "female" in panels.slider_text(rig.insideout, sl["gender"])


def test_frame_aims_views_at_head_and_body():
    from insideout.base import builder
    rig = builder.create_character(bpy.context, "Frame")
    screen = next((s for s in bpy.data.screens if any(a.type == 'VIEW_3D' for a in s.areas)), None)
    if screen is None:
        pytest.skip("no screen with a 3D view in this Blender build")
    main, _ = workspace.view_areas(screen)
    workspace.frame(screen, rig, "FACE")
    r3d = main.spaces.active.region_3d
    head_z = rig.data.bones["head"].head_local.z
    assert r3d.view_location.z == pytest.approx(head_z + 0.09, abs=1e-3)
    assert r3d.view_distance < 1.0
    workspace.frame(screen, rig, "BODY")
    assert r3d.view_distance > 2.0
