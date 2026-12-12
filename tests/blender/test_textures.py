# SPDX-License-Identifier: GPL-3.0-or-later
"""Texture stack in Blender: UDIM image sets, the skin material, saving EXRs."""
import os

import bpy
import numpy as np
import pytest

from insideout.core import texstack as ts
from insideout.wrap import textures

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "insideout", "data", "anny_base.npz")
pytestmark = pytest.mark.skipif(not os.path.exists(DATA), reason="baked base data missing")
SMALL = 1 / 256  # 32 px head tile, 16 px others: fast


def _char():
    assert bpy.ops.insideout.character_add(name="HeroA") == {'FINISHED'}
    return bpy.context.view_layer.objects.active


def test_material_alone_creates_no_images():
    rig = _char()
    mat, images = textures.build(rig)
    assert images == {} and not [i for i in bpy.data.images if i.get("insideout_map")]
    assert mat.node_tree.nodes["map:roughness"].type == 'RGB'


def test_painted_maps_get_every_tile():
    rig = _char()
    images = textures.ensure_images(rig, textures.stack(rig), SMALL)
    mat, used = textures.build(rig)
    assert set(images) == set(ts.MAP_IDS) == set(used)
    assert mat.node_tree.nodes["map:roughness"].type == 'TEX_IMAGE'
    for map_id, im in images.items():
        assert im.source == 'TILED'
        assert sorted(t.number for t in im.tiles) == [1001, 1002, 1003, 1004]
        assert im.colorspace_settings.name == ts.SPEC[map_id].colorspace
        assert im.is_float
    assert rig.insideout.body.data.materials[0] == mat
    assert ts.from_json(rig[textures.PROP]).tiles[1001] == 8192


def test_material_is_wired_for_film_skin():
    rig = _char()
    mat, _ = textures.build(rig)
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    assert bsdf.subsurface_method == 'RANDOM_WALK_SKIN'
    for socket in ("Base Color", "Roughness", "Subsurface Radius", "Specular IOR Level"):
        assert bsdf.inputs[socket].is_linked, socket
    # no normal map painted: nothing on Normal, so the displacement bump (micro-detail) shows
    assert not bsdf.inputs["Normal"].is_linked
    assert not any(n.type == 'NORMAL_MAP' for n in nt.nodes)
    out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
    assert out.inputs["Surface"].is_linked and out.inputs["Displacement"].is_linked
    uv_nodes = [n for n in nt.nodes if n.type == 'UVMAP']
    assert uv_nodes and all(n.uv_map == "UDIM" for n in uv_nodes)
    # the lookdev controls drive the blood model
    for prop in ("nb_flush", "nb_pale", "nb_cold"):
        assert prop in rig.keys()
        assert nt.nodes[prop].outputs[0].default_value == 0.0
    rig["nb_flush"] = 0.7
    bpy.context.view_layer.update()
    fc = [d for d in mat.node_tree.animation_data.drivers if 'nb_flush' in d.data_path]
    assert fc and fc[0].driver.variables[0].targets[0].id == rig


def test_rebuild_is_idempotent_and_layers_compose():
    rig = _char()
    textures.build(rig)
    st = textures.stack(rig)
    st.add(ts.Layer("Scar", "HAND_PAINT", "albedo_detail", "MULTIPLY", 0.6, source="//missing.<UDIM>.exr"))
    textures.save_stack(rig, st)
    mat, images = textures.build(rig)
    n_images = len([i for i in bpy.data.images if i.get("insideout_map")])
    mat2, _ = textures.build(rig)
    assert mat2 == mat and len([i for i in bpy.data.images if i.get("insideout_map")]) == n_images
    mixes = [n for n in mat.node_tree.nodes if n.type == 'MIX' and n.label == "Scar"]
    assert len(mixes) == 1 and mixes[0].blend_type == 'MULTIPLY'
    assert mixes[0].inputs["Factor"].default_value == pytest.approx(0.6)


def test_save_writes_udim_exrs(tmp_path):
    rig = _char()
    textures.ensure_images(rig, textures.stack(rig), SMALL)
    textures.build(rig)
    paths = textures.save_textures(rig, str(tmp_path), version="v001")
    assert set(paths) == set(ts.MAP_IDS)
    for map_id, pattern in paths.items():
        for tile in (1001, 1002, 1003, 1004):
            f = pattern.replace("<UDIM>", str(tile))
            assert os.path.exists(f), f
            assert open(f, "rb").read(4) == b"\x76\x2f\x31\x01"  # OpenEXR magic
    # reloads with the right default values
    im = bpy.data.images.load(paths["roughness"].replace("<UDIM>", "1001"))
    px = np.array(im.pixels[:]).reshape(-1, 4)
    assert px[:, 0].mean() == pytest.approx(ts.SPEC["roughness"].default[0], abs=1e-3)


def test_operators():
    rig = _char()
    assert bpy.ops.insideout.textures_create() == {'FINISHED'}
    assert not bpy.ops.insideout.textures_save.poll()  # nothing painted yet
    assert bpy.ops.insideout.textures_paint('EXEC_DEFAULT', map="albedo_detail") == {'FINISHED'}
    im = bpy.data.images.get(f"{rig.name}_albedo_detail")
    assert im is not None and im.colorspace_settings.name == "ACEScg"
    assert bpy.data.images.get(f"{rig.name}_melanin") is None


def _bake_skin_colour(rig, mat):
    """Bake the node graph's skin colour (what feeds Base Color) on a quad at tile 1001."""
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    src = bsdf.inputs["Base Color"].links[0].from_socket
    out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(src, em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    me = bpy.data.meshes.new("q")
    me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new(name="UDIM")
    for i, c in enumerate([(0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6)]):
        uv.data[i].uv = c
    me.materials.append(mat)
    q = bpy.data.objects.new("q", me)
    bpy.context.scene.collection.objects.link(q)
    target = bpy.data.images.new("bake", 4, 4, float_buffer=True)
    target.colorspace_settings.name = "Non-Color"
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = target
    nt.nodes.active = tex
    for o in bpy.context.selected_objects:
        o.select_set(False)
    q.select_set(True)
    bpy.context.view_layer.objects.active = q
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.samples = 1
    sc.cycles.device = 'CPU'
    bpy.ops.object.bake(type='EMIT')
    px = np.array(target.pixels[:]).reshape(-1, 4)[:, :3]
    return px.mean(0)


def test_node_skin_colour_matches_the_numpy_model():
    rig = _char()
    mat, _ = textures.build(rig)
    got = _bake_skin_colour(rig, mat)
    want = ts.skin_albedo(ts.SPEC["melanin"].default[0], ts.SPEC["blood"].default[0])
    np.testing.assert_allclose(got, want, atol=2e-3)
    for prop, val in (("nb_flush", 0.8), ("nb_cold", 1.0)):
        rig[prop] = val
        rig.update_tag()  # a scripted ID-property change does not tag the depsgraph by itself
        bpy.context.scene.frame_set(bpy.context.scene.frame_current)
        assert mat.node_tree.nodes[prop].outputs[0].default_value == pytest.approx(val)
        got = _bake_skin_colour(rig, mat)
        b, o = ts.blood_controls(ts.SPEC["blood"].default[0], flush=rig["nb_flush"], cold=rig.get("nb_cold", 0.0))
        np.testing.assert_allclose(got, ts.skin_albedo(ts.SPEC["melanin"].default[0], b, o), atol=2e-3)


def test_saved_textures_travel_with_the_usd_package(tmp_path):
    from insideout.core import usd_package as up
    from insideout.wrap import package
    rig = _char()
    textures.ensure_images(rig, textures.stack(rig), SMALL, maps={"roughness", "albedo_detail"})
    textures.build(rig)
    textures.save_textures(rig, str(tmp_path / "tex"))
    ch = package.gather(rig)
    skin = next(m for m in ch.materials if m.name.startswith(textures.MATERIAL_PREFIX))
    assert set(skin.textures) == {"roughness", "albedo_detail"}
    assert skin.textures["albedo_detail"][1] == "ACEScg"
    np.testing.assert_allclose(skin.base_color, ts.skin_albedo(0.25, 0.5), atol=1e-6)
    pub = up.publish(ch, tmp_path / "usd")
    tex = sorted(p.name for p in (pub.path.parent / "textures").iterdir())
    assert len(tex) == 8 and all(n.endswith(".exr") for n in tex)  # 2 maps x 4 tiles


def test_painted_normal_map_keeps_the_displacement_bump():
    rig = _char()
    st = textures.stack(rig)
    st.add(ts.Layer(name="sculpt", kind="SCULPT_BAKE", map="normal", source="//missing.<UDIM>.exr"))
    textures.save_stack(rig, st)
    mat, _ = textures.build(rig)
    bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bump = bsdf.inputs["Normal"].links[0].from_node
    assert bump.type == 'BUMP'
    assert bump.inputs["Height"].is_linked and bump.inputs["Normal"].links[0].from_node.type == 'NORMAL_MAP'
    assert mat.displacement_method == 'DISPLACEMENT'


def test_painted_colour_layer_reaches_the_shader_unchanged(tmp_path):
    """A colour EXR layer must come through at its saved value: saving through a colour
    space once put an sRGB curve on it (0.5 -> 0.735) and washed out every painting."""
    from insideout.wrap import viewpaint as wvp
    rig = _char()
    st = textures.stack(rig)
    path = ts.udim_path(str(tmp_path), rig.name, "albedo_detail_grey")
    for t in sorted(st.tiles):
        wvp._save_exr(np.full((8, 8, 3), 0.5 if t == 1001 else 1.0), path.replace("<UDIM>", str(t)))
    st.add(ts.Layer(name="grey", kind="AI_PAINT", map="albedo_detail", blend="MULTIPLY", source=path))
    textures.save_stack(rig, st)
    mat, _ = textures.build(rig)
    got = _bake_skin_colour(rig, mat)
    want = ts.skin_albedo(ts.SPEC["melanin"].default[0], ts.SPEC["blood"].default[0]) * 0.5
    np.testing.assert_allclose(got, want, atol=3e-3)
