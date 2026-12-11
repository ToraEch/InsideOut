# SPDX-License-Identifier: GPL-3.0-or-later
"""The numpy evaluator must match Anny itself (parity samples stored by the bake)."""
import os

import numpy as np
import pytest

from insideout.core.anny_eval import AnnyBase, interpolation_coefficients
from insideout.core.anny_eval import DEFAULT_DATA as DATA

needs_data = pytest.mark.skipif(not os.path.exists(DATA), reason="baked base data missing")


def test_interpolation_coefficients_partition_of_unity():
    anchors = np.array([0.0, 0.5, 1.0])
    for v in np.linspace(-0.2, 1.2, 29):
        w = interpolation_coefficients(v, anchors)
        assert w.sum() == pytest.approx(1.0)
        assert (w >= 0).all()
    assert interpolation_coefficients(0.25, anchors) == pytest.approx([0.5, 0.5, 0.0])
    assert interpolation_coefficients(-1.0, anchors) == pytest.approx([1.0, 0.0, 0.0])


def test_extrapolation():
    w = interpolation_coefficients(1.5, np.array([0.0, 1.0]), extrapolate=True)
    assert w == pytest.approx([-0.5, 1.5])


@pytest.fixture(scope="module")
def base():
    return AnnyBase.load(DATA)


@needs_data
def test_parity_with_anny(base):
    a = base.arrays
    stride = base.meta["parity_stride"]
    for i in range(len(a["parity_phen"])):
        phen = dict(zip(base.phenotype_labels, a["parity_phen"][i].astype(float)))
        local = {l: float(v) for l, v in zip(base.local_change_labels, a["parity_local"][i]) if v != 0}
        v = base.rest_vertices(phen, local)
        heads, _ = base.rest_bones(phen, local)
        assert np.abs(v[::stride] - a["parity_verts"][i]).max() < 1e-5  # 0.01 mm
        assert np.abs(heads - a["parity_heads"][i]).max() < 1e-5


@needs_data
def test_shapes_and_labels(base):
    assert base.vertex_count == 13718
    assert base.faces().shape == (13710, 4)
    assert base.face_uvs().shape == (13710, 4, 2)
    assert len(base.bone_labels) == 104
    assert "gender" in base.phenotype_labels and "cupsize" in base.phenotype_labels
    bones, w = base.skin()
    assert np.allclose(w.sum(1), 1.0, atol=1e-3)
    assert bones.max() < len(base.bone_labels)


@needs_data
def test_no_noncommercial_topology(base):
    assert base.meta["topology"] == "anny-quads"
    assert "smpl" not in base.meta["topology"]


@needs_data
def test_unknown_labels_raise(base):
    with pytest.raises(KeyError):
        base.rest_vertices({"nope": 1.0})
    with pytest.raises(KeyError):
        base.rest_vertices(None, {"nope": 1.0})


@needs_data
def test_local_change_is_signed(base):
    lab = "nose-trans-up"
    up = base.rest_vertices(None, {lab: 1.0})
    down = base.rest_vertices(None, {lab: -1.0})
    rest = base.rest_vertices()
    assert np.abs(up - rest).max() > 1e-4
    assert np.abs(down - rest).max() > 1e-4
    assert not np.allclose(up, down)


@needs_data
def test_height_grows_with_height_slider(base):
    lo = base.rest_vertices({"height": 0.0})
    hi = base.rest_vertices({"height": 1.0})
    assert np.ptp(hi[:, 2]) > np.ptp(lo[:, 2]) + 0.1
