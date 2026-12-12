# SPDX-License-Identifier: GPL-3.0-or-later
"""Skin micro-detail baked into displacement and cavity layers."""
import os

import bpy
import numpy as np
import pytest

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "insideout", "data")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "anny_base.npz")),
                                reason="baked base data missing")


def _char(name="HeroA"):
    assert bpy.ops.insideout.character_add(name=name) == {'FINISHED'}
    return bpy.context.view_layer.objects.active


def test_texel_size_is_physical():
    from insideout.wrap import microdetail as wm
    from insideout.wrap import viewpaint as wvp
    rig = _char()
    pts, tris, corner, uv = wvp.mesh_arrays(rig.insideout.body)
    t1 = wm.texel_size(pts, tris, corner, uv, 1001, 1024)
    t2 = wm.texel_size(pts, tris, corner, uv, 1001, 2048)
    assert t1 == pytest.approx(2 * t2)
    assert 50e-6 < t1 < 1e-3          # a head on a 1K tile: tenths of a millimetre per texel
    with pytest.raises(ValueError):
        wm.texel_size(pts, tris, corner, uv, 1099, 1024)


def test_generate_layers(tmp_path):
    from insideout.core import texstack as ts
    from insideout.wrap import microdetail as wm
    from insideout.wrap import textures
    rig = _char("HeroB")
    rep = wm.generate(rig, res=256, seed=3, tiles=[1001, 1003], folder=str(tmp_path))
    assert set(rep) == {1001, 1003}
    assert all(r["depth_um"] > 5 for r in rep.values())
    st = textures.stack(rig)
    la = [la for la in st.layers if la.name == wm.LAYER]
    assert {x.map for x in la} == {"displacement", "cavity"} and all(x.kind == "MICRO_DETAIL" for x in la)
    path = ts.udim_path(str(tmp_path), rig.name, "displacement_micro").replace("<UDIM>", "1001")
    im = bpy.data.images.load(path)
    px = np.array(im.pixels[:]).reshape(im.size[1], im.size[0], 4)
    assert px[..., 0].max() <= 1e-9 and px[..., 0].min() < -5e-6     # heights in metres, into the skin
    assert os.path.exists(os.path.join(str(tmp_path), "micro.json"))
    # head regions: lips get no pores
    pore, fur = wm.head_regions(np.zeros((2, 2, 3)) + (0, -0.02, 0), np.ones((2, 2), bool),
                                dict(nose_tip=(0, -0.1, 0.1), eye_l=(0.03, 0, 0.2), eye_r=(-0.03, 0, 0.2),
                                     teeth=(0, 0, 0)))
    assert pore.max() == 0.0 and fur.min() == pytest.approx(0.4)
    assert bpy.ops.insideout.micro_detail.poll()


def test_coarse_tiles_get_no_micro_detail(tmp_path):
    from insideout.wrap import microdetail as wm
    assert wm.coarse_fade(0.000145, 0.000145) == 1.0
    assert wm.coarse_fade(0.000377, 0.000145) == 0.0        # the body tile next to the head
    rig = _char("HeroC")
    rep = wm.generate(rig, res=256, seed=3, tiles=[1001, 1002], folder=str(tmp_path))
    assert rep[1002].get("skipped") and rep[1002]["depth_um"] == 0.0
    assert rep[1001]["depth_um"] > 5
