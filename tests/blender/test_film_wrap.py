# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase 1 gate on a synthetic CC4 stand-in: the whole lookdev rebuilds from one button."""
import bpy
import pytest

import cc4_fixture


def _rig():
    rig = cc4_fixture.build("HeroA")
    bpy.context.view_layer.objects.active = rig
    return rig


def test_detects_cc4():
    from insideout.wrap import film
    rig = _rig()
    assert film.is_cc4_rig(rig)
    assert film.active_rig(bpy.context) == rig


def test_one_button_rebuild():
    rig = _rig()
    assert bpy.ops.insideout.lookdev_rebuild() == {'FINISHED'}
    for k in ("nb_lod", "nb_realism", "nb_wet", "nb_sweat", "nb_frizz", "nb_flyaways"):
        assert k in rig.keys()
    names = set(bpy.data.objects.keys())
    assert {"NB_SweatDrops", "NB_Fuzz", "NB_TearDrop_L", "NB_TearDrop_R", "NB_Brows_HeroA",
            "NB_Groom_Hair_Base", "NB_Groom_Bang"} <= names
    m = bpy.data.materials["Std_Skin_Head"]
    assert m.node_tree.nodes.get("NB_SkinLayer") is not None
    body = bpy.data.objects["CC_Base_Body"]
    assert body.data.attributes.get("nb_sweat_zone") is not None


def test_rebuild_is_repeatable():
    _rig()
    assert bpy.ops.insideout.lookdev_rebuild() == {'FINISHED'}
    n = len(bpy.data.objects)
    assert bpy.ops.insideout.lookdev_rebuild() == {'FINISHED'}
    assert len(bpy.data.objects) == n


def test_parts_and_recipe():
    from insideout.wrap import film
    rig = _rig()
    r = rig.insideout_groom
    r.parts = {"ZONES", "SKIN"}
    rep = film.rebuild_lookdev(rig, r, groom=False)
    assert list(rep["lookdev"]) == ["zones", "skin"]
    assert "NB_SweatDrops" not in bpy.data.objects
    kw = r.as_kwargs("HeroA")
    assert kw["root"] == "#5E2210" and kw["boost"] == {"Bun": 2.6, "Bang": 1.3}


def test_texture_pass_operator():
    me = bpy.data.meshes.new("box")
    me.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    m = bpy.data.materials.new("Plain")
    m.use_nodes = True
    me.materials.append(m)
    ob = bpy.data.objects.new("Prop", me)
    bpy.context.scene.collection.objects.link(ob)
    assert bpy.ops.insideout.texture_pass() == {'FINISHED'}
    assert m.get("nb_texpass") is True


def test_gen_refuses_research_models_for_shipping():
    from insideout.wrap import film
    film.workflow_items()
    g = bpy.context.scene.insideout_gen
    g.workflow = "qwen_t2i"
    g.for_shipping = True
    with pytest.raises(RuntimeError):
        bpy.ops.insideout.gen_texture()


def test_workflow_items_flag_licences():
    from insideout.wrap import film
    items = {i[0]: i for i in film.workflow_items()}
    assert "commercial OK" in items["sdxl_union_ipadapter"][1]
    assert "concept only" in items["qwen_t2i"][1]


def test_headless_cli(tmp_path):
    from insideout import cli
    _rig()
    out = str(tmp_path / "ld.blend")
    rep = cli.main(["rebuild-lookdev", "--rig", "HeroA", "--out", out])
    assert rep["lookdev"]["skin"] and rep["brows"] > 0
    import os
    assert os.path.getsize(out) > 0
