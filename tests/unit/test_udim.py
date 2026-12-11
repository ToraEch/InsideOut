# SPDX-License-Identifier: GPL-3.0-or-later
"""UDIM layout of the base mesh: islands kept whole, on the right tiles, never overlapping."""
import numpy as np
import pytest

from insideout.core import udim
from insideout.core.anny_eval import DEFAULT_DATA, AnnyBase

needs_base = pytest.mark.skipif(not DEFAULT_DATA.exists(), reason="baked base data missing")


@pytest.fixture(scope="module")
def base():
    return AnnyBase.load()


@pytest.fixture(scope="module")
def laid(base):
    bones, weights = base.skin()
    vb = bones[np.arange(len(bones)), weights.argmax(1)]
    return udim.layout(base.faces(), base.arrays["uv"], base.arrays["face_uv"], vb, base.bone_labels)


def test_bone_regions():
    assert udim.bone_region("head") == "head" and udim.bone_region("eye.L") == "head"
    assert udim.bone_region("finger2-3.R") == "hands" and udim.bone_region("toe1-1.L") == "feet"
    assert udim.bone_region("spine03") == "body" and udim.bone_region("upperarm01.L") == "body"


def test_islands_on_a_toy_mesh():
    # two quads sharing UV corners 1 and 2, and a third quad on its own
    fuv = np.array([[0, 1, 2, 3], [1, 4, 5, 2], [6, 7, 8, 9]])
    ids = udim.islands(fuv)
    assert ids[0] == ids[1] != ids[2]


@needs_base
def test_every_region_has_islands_on_its_tile(laid):
    packed, ids, regions = laid
    assert set(regions) == set(udim.TILES)
    assert regions.count("hands") == 2 and regions.count("feet") == 2
    for i, r in enumerate(regions):
        assert packed.tile_of_island[i] == udim.TILES[r]


@needs_base
def test_islands_stay_inside_their_tile_with_margin(base, laid):
    packed, ids, regions = laid
    fuv = base.arrays["face_uv"]
    for i, r in enumerate(regions):
        c = np.unique(fuv[ids == i])
        t = udim.TILES[r] - 1001
        local = packed.uv[c] - (t % 10, t // 10)
        assert local.min() >= udim.MARGIN - 1e-6 and local.max() <= 1 - udim.MARGIN + 1e-6


@needs_base
def test_no_island_bounding_boxes_overlap(base, laid):
    packed, ids, regions = laid
    fuv = base.arrays["face_uv"]
    boxes = []
    for i in range(len(regions)):
        c = np.unique(fuv[ids == i])
        boxes.append((packed.uv[c].min(0), packed.uv[c].max(0)))
    for a in range(len(boxes)):
        for b in range(a + 1, len(boxes)):
            (lo1, hi1), (lo2, hi2) = boxes[a], boxes[b]
            assert (hi1 < lo2).any() or (hi2 < lo1).any(), f"islands {a} and {b} overlap"


@needs_base
def test_islands_are_moved_rigidly(base, laid):
    """Each island is only scaled and shifted, so no stretching and no new seams."""
    packed, ids, regions = laid
    fuv = base.arrays["face_uv"]
    for i, r in enumerate(regions):
        c = np.unique(fuv[ids == i])
        src, dst = base.arrays["uv"][c].astype(float), packed.uv[c]
        s = packed.scale[r]
        np.testing.assert_allclose(dst - dst[0], (src - src[0]) * s, atol=1e-5)


@needs_base
def test_texel_density(base, laid):
    packed, _, _ = laid
    res = {udim.TILES[r]: udim.TILE_RES[r] for r in udim.TILES}
    d = udim.texel_density(base.arrays["template_vertices"], base.faces(), base.arrays["face_uv"], packed.uv, res)
    old = udim.texel_density(base.arrays["template_vertices"], base.faces(), base.arrays["face_uv"],
                             base.arrays["uv"], {1001: 4096})[1001]
    assert set(d) == {1001, 1002, 1003, 1004}
    assert d[1001] > 4 * old  # the face gets far more pixels than in the single 4K atlas
    assert min(d.values()) >= old  # no region is worse off than before
