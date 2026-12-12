# SPDX-License-Identifier: GPL-3.0-or-later
"""AI view painting in Blender: guides on disk, a fake nb_gen paints the views, the bake
becomes an albedo_detail layer of the texture stack and the material picks it up."""
import json
import os

import bpy
import numpy as np
import pytest

from insideout.core import viewpaint as vp
from insideout.wrap import textures
from insideout.wrap import viewpaint as wvp

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "insideout", "data", "anny_base.npz")
pytestmark = pytest.mark.skipif(not os.path.exists(DATA), reason="baked base data missing")
SIZE = 96


def _char():
    assert bpy.ops.insideout.character_add(name="HeroA") == {'FINISHED'}
    return bpy.context.view_layer.objects.active


def _settings(tmp_path):
    g, s = bpy.context.scene.insideout_gen, bpy.context.scene.insideout_viewpaint
    g.out_dir = str(tmp_path)
    g.size = "1024"
    s.views = "5"
    s.resolution = "1024"
    return g, s


def _field(p):
    return np.stack([0.6 + 0.2 * np.sin(p[:, 0] * 60), 0.45 + 0.1 * np.cos(p[:, 2] * 50), np.full(len(p), 0.35)], 1)


class FakeNb:
    """Paints each view with a colour field over the surface, like a consistent model would."""

    def __init__(self, job):
        self.job, self.calls = job, []

    def generate(self, workflow, out_path, depth, normal, lines, refs, size, **kw):
        assert os.path.exists(depth) and os.path.exists(normal) and os.path.exists(lines)
        self.calls.append(dict(out=out_path, refs=list(refs), size=size))
        name = os.path.basename(out_path)[len("painted_"):-4]
        g = self.job.guides[name]
        tris = self.job.tris
        img = np.zeros(g.mask.shape + (3,))
        m = g.mask
        img[m] = _field((g.bary[m][:, :, None] * self.job.points[tris[g.tri[m]]]).sum(1))
        wvp._save_png(img, out_path)
        meta = os.path.splitext(out_path)[0] + ".json"
        with open(meta, "w") as f:
            json.dump(dict(workflow=workflow, seed=kw.get("seed")), f)
        return dict(images=[out_path], meta=meta)


def test_png_round_trip(tmp_path):
    a = np.random.default_rng(0).uniform(0, 1, (8, 12, 3))
    p = str(tmp_path / "t.png")
    wvp._save_png(a, p)
    b = wvp._load_png(p)
    assert b.shape == (8, 12, 3)
    np.testing.assert_allclose(a, b, atol=1 / 255 + 1e-6)
    assert not [i for i in bpy.data.images if i.name.startswith("io_vp")]


def test_job_frames_the_head_and_writes_guides(tmp_path):
    rig = _char()
    job = wvp.Job(rig, 1001, wvp.VIEW_SETS["5"], SIZE, str(tmp_path))
    job.write_guides()
    for v in job.views:
        for kind in ("depth", "normal", "lines"):
            assert os.path.exists(job.path(kind, v.name))
        m = job.guides[v.name].mask
        assert 0.1 < m.mean() < 0.9
    # every point of the head tile is inside every frame (the neck and body may run out of it)
    on = vp.tile_faces(job.corner, job.uv, 1001)
    head = job.points[np.unique(job.tris[on])]
    for v in job.views:
        x, y, z = v.project(head)
        assert (x > 0).all() and (x < SIZE).all() and (y > 0).all() and (y < SIZE).all() and (z > 0).all()
    seam = wvp._seam_triangles(job.tris, job.corner, job.uv)
    assert 0 < seam.mean() < 0.5


def test_job_refuses_an_empty_tile(tmp_path):
    rig = _char()
    with pytest.raises(ValueError):
        wvp.Job(rig, 1009, ("front",), SIZE, str(tmp_path))


def test_paint_and_bake_builds_a_layer(tmp_path):
    rig = _char()
    job = wvp.Job(rig, 1001, wvp.VIEW_SETS["5"], SIZE, str(tmp_path / "run"))
    job.write_guides()
    nb = FakeNb(job)
    meta = wvp.run_views(nb, job, "sdxl_union_ipadapter", "p", "n", 7)
    assert len(nb.calls) == 5 and nb.calls[0]["refs"] == []
    assert all(c["refs"] == [job.path("painted", "front")] for c in nb.calls[1:])  # front is the style ref
    assert meta["meta"].endswith(".json")
    b, path = wvp.bake(rig, job, 128, "AI paint test", meta={"workflow": "sdxl_union_ipadapter"})
    assert b.coverage > 0.6
    for tile in (1001, 1002, 1003, 1004):
        assert os.path.exists(path.replace("<UDIM>", str(tile)))
    st = textures.stack(rig)
    la = [la for la in st.layers if la.kind == "AI_PAINT"]
    assert len(la) == 1 and la[0].map == "albedo_detail" and la[0].blend == "MULTIPLY"
    assert la[0].meta["tile"] == 1001 and la[0].meta["workflow"] == "sdxl_union_ipadapter"
    mat = bpy.data.materials[textures.MATERIAL_PREFIX + rig.name]
    imgs = [n for n in mat.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image and n.image.source == 'TILED']
    assert any(path.split("/")[-1].split(".")[0] in n.image.filepath for n in imgs)
    # baking again under the same name replaces the layer
    wvp.bake(rig, job, 128, "AI paint test")
    assert len([la for la in textures.stack(rig).layers if la.kind == "AI_PAINT"]) == 1
    # the saved detail keeps the painting's pattern (red follows the field, blue stays flatter)
    m = b.texels.mask & (b.confidence > 0.9)     # where the painting is kept in full
    d = b.detail[m]
    truth = _field(b.texels.pos[m])
    assert np.corrcoef(d[:, 0], truth[:, 0])[0, 1] > 0.6
    assert d[:, 0].std() > 1.5 * d[:, 2].std()


def test_operator_blocking_run_with_fake_model(tmp_path, monkeypatch):
    from insideout.wrap import film
    rig = _char()
    g, s = _settings(tmp_path)
    monkeypatch.setattr(wvp.Job, "__init__", _small_job(wvp.Job.__init__))
    made = {}

    class Nb:
        def generate(self, **kw):
            return made["nb"].generate(**kw)


    real_write = wvp.Job.write_guides

    def write(self):
        made["nb"] = FakeNb(self)
        return real_write(self)

    monkeypatch.setattr(wvp.Job, "write_guides", write)
    monkeypatch.setattr(wvp, "_nb", Nb)
    film.workflow_items()
    g.workflow = "sdxl_union_ipadapter"
    g.for_shipping = True
    assert bpy.ops.insideout.viewpaint(blocking=True) == {'FINISHED'}
    assert "Painted 5 views" in s.status and not s.busy
    la = [la for la in textures.stack(rig).layers if la.kind == "AI_PAINT"]
    assert la and la[0].shipping
    # bake again from the files on disk
    assert bpy.ops.insideout.viewpaint_bake() == {'FINISHED'}
    assert bpy.ops.insideout.viewpaint_guides() == {'FINISHED'}


def test_operator_refuses_research_models_for_shipping(tmp_path):
    from insideout.wrap import film
    _char()
    g, _ = _settings(tmp_path)
    film.workflow_items()
    g.workflow = "qwen_t2i"
    g.for_shipping = True
    with pytest.raises(RuntimeError):
        bpy.ops.insideout.viewpaint(blocking=True)


def test_bake_without_paintings_fails_cleanly(tmp_path):
    _char()
    _settings(tmp_path)
    with pytest.raises(RuntimeError):
        bpy.ops.insideout.viewpaint_bake()


def _small_job(init):
    def wrapped(self, rig, tile, names, size, folder):
        return init(self, rig, tile, names, SIZE, folder)
    return wrapped


def test_turntable_frames_the_head(tmp_path):
    from insideout.wrap import turntable
    rig = _char()
    cam, center, dist = turntable.setup(rig, "head", "studio", size=64, samples=1)
    assert 0.2 < dist < 1.5
    assert len([o for o in bpy.data.collections[turntable.COLLECTION].objects if o.type == 'LIGHT']) == 3
    turntable.place_camera(cam, center, dist, 90)
    assert cam.location.x > center.x  # 90 degrees = the character's left
    # set up again: the old rig is replaced, not duplicated
    turntable.setup(rig, "hands", "back", size=64, samples=1)
    assert len(bpy.data.collections[turntable.COLLECTION].objects) == 3
    bpy.context.scene.render.engine = 'BLENDER_EEVEE' if 'BLENDER_EEVEE' in {
        e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items} else 'CYCLES'
    paths = turntable.render(rig, str(tmp_path), frames=2, size=32, samples=1, region="head")
    assert len(paths) == 2 and all(os.path.exists(p) for p in paths)
    with pytest.raises(ValueError):
        turntable.render(rig, str(tmp_path), frames=0)


def test_cli_paint_views_bake_only(tmp_path, monkeypatch):
    from insideout import cli
    rig = _char()
    g, s = _settings(tmp_path)
    job = wvp.Job(rig, 1001, wvp.VIEW_SETS["5"], 96, wvp.job_folder(g, rig, "1001", 0))
    job.write_guides()
    nb = FakeNb(job)
    wvp.run_views(nb, job, "hand", "", "", 0)
    for f in os.listdir(job.folder):  # hand-painted: no model sidecar
        if f.endswith(".json"):
            os.remove(os.path.join(job.folder, f))
    monkeypatch.setattr(wvp.Job, "__init__", _small_job(wvp.Job.__init__))
    from insideout.wrap import film
    monkeypatch.setattr(film, "workflow_items", lambda: [("sdxl_union_ipadapter", "", "", 'NONE', 0)])
    with pytest.raises(SystemExit):
        cli.main(["paint-views", "--rig", "Nope", "--dir", str(tmp_path)])
    rep = cli.main(["paint-views", "--rig", rig.name, "--dir", str(tmp_path), "--views", "5", "--res", "1024",
                    "--bake-only"])
    assert rep["result"] == ["FINISHED"] and "Baked 5 views" in rep["status"]
    la = [la for la in textures.stack(rig).layers if la.kind == "AI_PAINT"]
    assert la and la[0].shipping  # hand-painted views ship


def test_view_prompts_keep_faces_off_the_back():
    p, n = wvp.view_prompt("back", "skin", "blurry")
    assert "no face" in p and p.endswith("skin") and "face" in n and n.startswith("blurry")
    p, n = wvp.view_prompt("front", "skin", "blurry")
    assert p.startswith("front view") and n == "blurry"
    assert set(wvp.VIEW_SETS["5"]) & set(wvp.NO_FACE) == set()


def test_renders_use_the_gpu_when_there_is_one():
    from insideout.wrap import turntable
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    got = turntable.use_gpu(sc)
    assert got in turntable.GPU_BACKENDS + ("CPU",)
    assert sc.cycles.device == ('CPU' if got == "CPU" else 'GPU')


def test_lid_fade_reaches_the_upper_lid():
    """The upper lid lies 13 to 20 mm from the eye centre: all of it must be faded, the
    cheek, brow and nose must not."""
    from insideout.base import builder
    from insideout.wrap import face
    from insideout.wrap import viewpaint as wvp
    rig = _char()
    verts, _, _ = builder.evaluate(rig.insideout)
    a = face.head(verts).anchors
    c, r = np.asarray(a["eye_l"]), a["eye_l_radius"]
    skin = verts[(np.linalg.norm(verts - c, axis=1) > r + 0.001)]
    rel = skin - c
    dist = np.linalg.norm(rel, axis=1)
    m = wvp.lid_mask(skin, a)
    upper = (dist > 0.013) & (dist < r + 0.006) & (rel[:, 2] > 0.004) & (rel[:, 1] < -0.004)
    assert upper.any() and (m[upper] > 0.5).mean() > 0.9, (m[upper].min(), upper.sum())
    dist_r = np.linalg.norm(skin - np.asarray(a["eye_r"]), axis=1)
    far = (dist > r + 0.02) & (dist_r > a["eye_r_radius"] + 0.02)   # cheek, brow, nose, ears
    assert (m[far] == 0).all()
