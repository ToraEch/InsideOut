# SPDX-License-Identifier: GPL-3.0-or-later
"""Split an AI-painted colour layer into melanin and blood layers."""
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


def _painted_layer(rig, folder):
    """A stand-in for a view painting: a freckle spot and a red band on tile 1001."""
    from insideout.core import texstack as ts
    from insideout.wrap import textures
    from insideout.wrap import viewpaint as wvp
    n = 64
    yy, xx = np.mgrid[:n, :n] / n
    m = 0.25 + 0.3 * np.exp(-((xx - 0.3) ** 2 + (yy - 0.3) ** 2) / 0.002)
    b = 0.5 + 0.4 * np.exp(-((yy - 0.8) ** 2) / 0.002)
    detail = ts.skin_albedo(m, b) / ts.skin_albedo(0.25, 0.5)
    detail[:4] = 1.0                                       # unpainted rows
    st = textures.stack(rig)
    path = ts.udim_path(str(folder), rig.name, "albedo_detail_test")
    for t in sorted(st.tiles):
        wvp._save_exr(detail if t == 1001 else np.ones((16, 16, 3)), path.replace("<UDIM>", str(t)))
    st.add(ts.Layer(name="views", kind="AI_PAINT", map="albedo_detail", blend="MULTIPLY", source=path,
                    meta=dict(tile=1001)))
    textures.save_stack(rig, st)
    textures.build(rig)
    return m, b


def test_split_makes_pigment_layers(tmp_path):
    from insideout.wrap import pigments as wp
    from insideout.wrap import textures
    rig = _char()
    m, b = _painted_layer(rig, tmp_path)
    rep = wp.split(rig)
    assert rep["residual"] < 0.2 * rep["painted"], rep
    st = textures.stack(rig)
    orig = [la for la in st.layers if la.name == "views"][0]
    assert not orig.enabled
    new = {la.map: la for la in st.layers if la.name == "views" + wp.SUFFIX}
    assert set(new) == {"melanin", "blood", "albedo_detail"}
    assert all(la.blend == "MULTIPLY" and la.enabled for la in new.values())
    mel = wp._load_raw(rep["paths"]["melanin"].replace("<UDIM>", "1001"))[..., 0]
    bl = wp._load_raw(rep["paths"]["blood"].replace("<UDIM>", "1001"))[..., 0]
    spot = np.unravel_index(np.argmax(m), m.shape)
    band = np.unravel_index(np.argmax(b), b.shape)
    assert mel[spot] > 1.8 and abs(bl[spot] - 1) < 0.1           # the freckle is melanin
    assert bl[band] > 1.5 and abs(mel[band] - 1) < 0.1           # the red band is blood
    assert np.allclose(mel[:4], 1.0, atol=1e-3)                  # unpainted texels stay 1
    other = wp._load_raw(rep["paths"]["melanin"].replace("<UDIM>", "1002"))
    assert np.allclose(other, 1.0)
    # the material picked the new layers up
    mat = rig.insideout.body.active_material
    labels = {n.label for n in mat.node_tree.nodes}
    assert any(lab.endswith("views" + wp.SUFFIX) for lab in labels), labels
    # splitting again replaces the pigment layers instead of adding more
    wp.split(rig, name="views")
    st = textures.stack(rig)
    assert sum(la.name == "views" + wp.SUFFIX for la in st.layers) == 3


def test_split_needs_a_painting():
    _char("HeroB")
    with pytest.raises(RuntimeError):
        bpy.ops.insideout.split_pigments()


def test_flush_shows_on_cheeks_more_than_forehead(tmp_path):
    from insideout.base import builder
    from insideout.core import texstack as ts
    from insideout.core import udim
    from insideout.core import viewpaint as vp
    from insideout.wrap import face
    from insideout.wrap import pigments as wp
    from insideout.wrap import textures
    from insideout.wrap import viewpaint as wvp
    rig = _char("HeroF")
    path = wp.bake_flush(rig, res=256, folder=str(tmp_path))
    st = textures.stack(rig)
    assert [la.kind for la in st.layers if la.map == "flush"].count("MASK") == 1
    m = wp._load_raw(path.replace("<UDIM>", str(udim.TILES["head"])))[..., 0]
    body = wp._load_raw(path.replace("<UDIM>", str(udim.TILES["body"])))[..., 0]
    assert np.allclose(body, wp.FLUSH_BODY)
    points, tris, corner, uv = wvp.mesh_arrays(rig.insideout.body)
    tx = vp.texels(points, tris, corner, uv, udim.TILES["head"], 256)
    verts, _, _ = builder.evaluate(rig.insideout)
    a = face.head(verts).anchors
    shift = points.mean(0) - verts.mean(0)

    def at(p):
        d = np.linalg.norm(tx.pos - (np.asarray(p) + shift), axis=-1)
        d[~tx.mask] = np.inf
        return m[np.unravel_index(np.argmin(d), d.shape)]
    cheek = at(np.asarray(a["eye_l"]) + (0, -0.01, -0.035))
    forehead = at(0.5 * (np.asarray(a["eye_l"]) + np.asarray(a["eye_r"])) + (0, 0, 0.05))
    assert cheek > 0.8 and forehead < 0.4, (cheek, forehead)
    # the material multiplies nb_flush by the mask
    b, _ = ts.blood_controls(0.5, flush=1.0, flush_mask=0.25)
    assert b == pytest.approx(0.5 * 1.3)
