# SPDX-License-Identifier: GPL-3.0-or-later
"""Skin micro-detail on an InsideOut character: pores and the fine wrinkle network
(core.microdetail) baked per UDIM tile into the displacement and cavity maps as layers.

Pores vary by region on the head: largest on the nose and cheeks, faint on the lids, none
on the lips. Texel size comes from the mesh, so the grooves are in real millimetres at
any resolution."""
import json
import os

import bpy
import numpy as np

from ..base import builder
from ..core import microdetail as md
from ..core import texstack as ts
from ..core import udim
from ..core import viewpaint as vp
from . import viewpaint as wvp

LAYER = "Skin micro-detail"


def texel_size(points, tris, corner, uv, tile: int, res: int) -> float:
    """Metres per texel on ``tile``: sqrt(surface area / UV area in texels)."""
    on = vp.tile_faces(corner, uv, tile)
    if not on.any():
        raise ValueError(f"nothing on UDIM tile {tile}")
    t, c = tris[on], corner[on]
    a3 = 0.5 * np.linalg.norm(np.cross(points[t[:, 1]] - points[t[:, 0]], points[t[:, 2]] - points[t[:, 0]]), axis=1)
    u = uv[c]
    a2 = 0.5 * np.abs((u[:, 1, 0] - u[:, 0, 0]) * (u[:, 2, 1] - u[:, 0, 1])
                      - (u[:, 2, 0] - u[:, 0, 0]) * (u[:, 1, 1] - u[:, 0, 1]))
    return float(np.sqrt(a3.sum() / max(a2.sum() * res * res, 1e-12)))


def head_regions(pos, mask, anchors):
    """Pore and furrow weights (res, res) on the head tile from texel world positions."""
    def near(p, r):
        return np.clip(1 - np.linalg.norm(pos - np.asarray(p), axis=-1) / r, 0, 1)

    pore = np.full(mask.shape, 0.55)
    pore = np.maximum(pore, near(anchors["nose_tip"], 0.03))
    cheeks = [np.asarray(anchors[e]) + (0, -0.01, -0.035) for e in ("eye_l", "eye_r")]
    pore = np.maximum(pore, 0.85 * np.maximum(near(cheeks[0], 0.035), near(cheeks[1], 0.035)))
    lids = np.maximum(near(anchors["eye_l"], 0.022), near(anchors["eye_r"], 0.022))
    lips = near(np.asarray(anchors["teeth"]) + (0, -0.02, 0), 0.022)
    pore = pore * (1 - lids) * (1 - lips)
    fur = np.clip(1 - 0.6 * lips, 0, 1)
    return np.where(mask, pore, 0.0), np.where(mask, fur, 0.0)


def coarse_fade(texel_m: float, finest_m: float, full: float = 1.4, none: float = 2.0) -> float:
    """1 on tiles whose texels are within ``full`` times the finest tile's, 0 beyond
    ``none`` times. The body tile has ~2.6 times the head's texel size: drawn there, the
    same pores came out several texels wide, and the cavity step drew a seam at the neck."""
    return float(np.clip((none - texel_m / finest_m) / (none - full), 0.0, 1.0))


def generate(rig, res: int = 4096, seed: int = 1, tiles=None, folder: str | None = None):
    """Bake micro-detail layers for ``tiles`` (default: every tile). Returns a report."""
    body = rig.insideout.body
    if body is None:
        raise ValueError("the character has no body")
    points, tris, corner, uv = wvp.mesh_arrays(body)
    st = wvp._stack(rig)
    tiles = sorted(tiles or st.tiles)
    folder = folder or os.path.join(bpy.path.abspath("//") or bpy.app.tempdir, "insideout_micro")
    os.makedirs(folder, exist_ok=True)
    anchors = None
    if udim.TILES["head"] in tiles:
        from . import face
        verts, _, _ = builder.evaluate(rig.insideout)
        anchors = face.head(verts).anchors
        # anchors are in the body's rest space; texels are in the evaluated mesh's world space
        shift = points.mean(0) - verts.mean(0)
        anchors = {k: (np.asarray(v) + shift if np.ndim(v) else v) for k, v in anchors.items()}
    disp_path = ts.udim_path(folder, rig.name, "displacement_micro")
    cav_path = ts.udim_path(folder, rig.name, "cavity_micro")
    rep = {}
    sizes = {t: texel_size(points, tris, corner, uv, t, res) for t in tiles}
    finest = min(sizes.values()) if sizes else 1.0
    for tile in sorted(st.tiles):
        if tile not in tiles:
            h = np.zeros((16, 16))
        else:
            tx_m = sizes[tile]
            k = coarse_fade(tx_m, finest)
            if k <= 0:
                # texels too big for pores (the body tile at 4K is ~0.38 mm): a groove was
                # several texels wide there, and its cavity drew a hard seam at the neck
                h = np.zeros((16, 16))
                rep[tile] = dict(texel_um=round(tx_m * 1e6, 2), depth_um=0.0, skipped="texels too coarse")
                wvp._save_exr(np.repeat(h[..., None], 3, -1), disp_path.replace("<UDIM>", str(tile)), data=True)
                wvp._save_exr(np.ones((16, 16, 3)), cav_path.replace("<UDIM>", str(tile)), data=True)
                continue
            pore_w = fur_w = None
            if tile == udim.TILES["head"] and anchors is not None:
                tx = vp.texels(points, tris, corner, uv, tile, res)
                pore_w, fur_w = head_regions(tx.pos, tx.mask, anchors)
            h = md.skin(res, tx_m, seed=seed + tile, pore_density=pore_w, furrow_density=fur_w) * k
            rep[tile] = dict(texel_um=round(tx_m * 1e6, 2), depth_um=round(-float(h.min()) * 1e6, 1))
        wvp._save_exr(np.repeat(h[..., None], 3, -1), disp_path.replace("<UDIM>", str(tile)), data=True)
        cav = md.cavity(h, md.Furrows().depth) if h.any() else np.ones_like(h)
        wvp._save_exr(np.repeat(cav[..., None], 3, -1), cav_path.replace("<UDIM>", str(tile)), data=True)
    st.layers = [la for la in st.layers if la.name != LAYER]
    meta = dict(seed=seed, res=res, tiles=tiles, method="pores + furrow graph (core.microdetail)")
    st.add(ts.Layer(name=LAYER, kind="MICRO_DETAIL", map="displacement", blend="ADD", source=disp_path,
                    meta=meta))
    st.add(ts.Layer(name=LAYER, kind="MICRO_DETAIL", map="cavity", blend="MULTIPLY", source=cav_path,
                    meta=meta))
    from . import textures
    textures.save_stack(rig, st)
    textures.build(rig)
    with open(os.path.join(folder, "micro.json"), "w") as f:
        json.dump(dict(meta, tiles_report=rep), f, indent=1)
    return rep


class IO_OT_micro_detail(bpy.types.Operator):
    """Bake pores and fine skin wrinkles into the displacement and cavity maps (slow at 4K)"""
    bl_idname = "insideout.micro_detail"
    bl_label = "Bake Skin Micro-detail"
    bl_options = {'REGISTER', 'UNDO'}

    res: bpy.props.EnumProperty(name="Texels", default="4096", items=[
        ("1024", "1K", "Preview"), ("2048", "2K", ""), ("4096", "4K", "Close-ups"), ("8192", "8K", "Hero close-ups; slow")])
    seed: bpy.props.IntProperty(name="Seed", default=1, min=0)

    @classmethod
    def poll(cls, context):
        rig = builder.active_character(context)
        return rig is not None and rig.insideout.body is not None

    def execute(self, context):
        try:
            rep = generate(builder.active_character(context), int(self.res), self.seed)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        t = next(iter(rep.values()), {})
        self.report({'INFO'}, f"Micro-detail on {len(rep)} tiles ({t.get('texel_um', '?')} um texels)")
        return {'FINISHED'}


CLASSES = (IO_OT_micro_detail,)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
