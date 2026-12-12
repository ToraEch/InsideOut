# SPDX-License-Identifier: GPL-3.0-or-later
"""Split an AI-painted colour layer into melanin and blood (core.pigments).

The painted ``albedo_detail`` layer is turned off; in its place come three MULTIPLY
layers: melanin and blood multipliers (so freckles follow a tan and lips and cheeks
follow flush, pallor and cold) and a much smaller colour residual with the grey shade
of pores and cavities. Turn the painted layer back on (and the three off) to undo."""
import os

import bpy
import numpy as np

from ..core import pigments
from ..core import texstack as ts
from . import viewpaint as wvp

SUFFIX = " pigments"


def _read(path: str) -> np.ndarray:
    im = bpy.data.images.load(path, check_existing=False)
    try:
        im.colorspace_settings.name = ts.RAW
        w, h = im.size
        px = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(px)
    finally:
        bpy.data.images.remove(im)
    return px.reshape(h, w, 4)[::-1, :, :3].astype(float)


def _load_raw(path: str) -> np.ndarray:
    """An EXR written by viewpaint._save_exr, back as the array that was saved."""
    return _read(path)


def painted_layers(st):
    return [la for la in st.layers if la.map == wvp.LAYER_MAP and la.kind == "AI_PAINT" and la.source
            and not la.name.endswith(SUFFIX)]


def split(rig, name: str | None = None, melanin: float | None = None, blood: float | None = None):
    """Split the AI layer ``name`` (default: the newest enabled one). Returns a short report."""
    from . import textures
    st = wvp._stack(rig)
    cands = [la for la in painted_layers(st) if (la.name == name if name else la.enabled)]
    if not cands:
        raise ValueError("no AI-painted colour layer to split; paint from views first")
    la = cands[-1]
    tile = int(la.meta.get("tile", min(st.tiles)))
    src = bpy.path.abspath(la.source.replace("<UDIM>", str(tile)))
    if not os.path.exists(src):
        raise ValueError(f"the painted layer's image is missing: {src}")
    detail = _load_raw(src)
    mask = np.abs(detail - 1.0).max(-1) > 1e-4
    p = pigments.decompose(detail, mask, melanin=melanin, blood=blood)
    folder = os.path.dirname(src)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in la.name)
    out = {}
    for map_id, arr, data in (("melanin", p.melanin_scale, True), ("blood", p.blood_scale, True),
                              (wvp.LAYER_MAP, pigments.detail_after(p), False)):
        path = ts.udim_path(folder, rig.name, f"{map_id}_{safe}_pigments")
        for t in sorted(st.tiles):
            tex = (np.repeat(arr[..., None], 3, -1) if arr.ndim == 2 else arr) if t == tile else np.ones((16, 16, 3))
            wvp._save_exr(tex, path.replace("<UDIM>", str(t)), data=data)
        out[map_id] = path
        lname = la.name + SUFFIX
        st.layers = [x for x in st.layers if not (x.map == map_id and x.name == lname)]
        st.add(ts.Layer(name=lname, kind="AI_PAINT", map=map_id, blend="MULTIPLY", source=path,
                        shipping=la.shipping, meta=dict(la.meta, split_from=la.name, tile=tile)))
    la.enabled = False
    textures.save_stack(rig, st)
    textures.build(rig)
    if not any(x.map == "flush" and x.name == FLUSH_LAYER for x in st.layers):
        try:
            bake_flush(rig, folder=folder)       # the blood is per texel now: say where it flushes
        except (ValueError, FileNotFoundError, KeyError):
            pass
    m = mask if mask.any() else np.ones_like(mask)
    return dict(layer=la.name, tile=tile, paths=out,
                melanin_range=[float(np.percentile(p.melanin[m], 2)), float(np.percentile(p.melanin[m], 98))],
                blood_range=[float(np.percentile(p.blood[m], 2)), float(np.percentile(p.blood[m], 98))],
                residual=float(np.abs(p.residual[m] - 1).mean()),
                painted=float(np.abs(detail[m] - 1).mean()))


FLUSH_LAYER = "Flush regions"
FLUSH_BODY = 0.2        # the body barely flushes


def flush_regions(pos, mask, anchors) -> np.ndarray:
    """0..1 per head texel: where blushing shows. Cheeks most, then nose and ears, the lips
    and neck a little, the rest of the face faintly (after where facial blood flow rises
    most in blushing: cheeks, ears, nose, forehead less)."""
    def near(p, r):
        return np.clip(1 - np.linalg.norm(pos - np.asarray(p), axis=-1) / r, 0, 1)

    out = np.full(mask.shape, 0.25)
    for e in ("eye_l", "eye_r"):
        out = np.maximum(out, near(np.asarray(anchors[e]) + (0, -0.01, -0.035), 0.04) ** 0.7)
    out = np.maximum(out, 0.8 * near(anchors["nose_tip"], 0.025) ** 0.7)
    lips = near(np.asarray(anchors["teeth"]) + (0, -0.02, 0), 0.02)
    out = np.maximum(out, 0.45 * lips)
    ez = 0.5 * (np.asarray(anchors["eye_l"])[2] + np.asarray(anchors["eye_r"])[2])
    if mask.any():
        side = np.abs(pos[..., 0])
        wide = np.percentile(side[mask], 97)
        ears = np.clip((side - 0.85 * wide) / (0.1 * wide), 0, 1) * np.clip(1 - np.abs(pos[..., 2] - ez + 0.01) / 0.04, 0, 1)
        out = np.maximum(out, 0.8 * ears)
    return np.where(mask, out, FLUSH_BODY)


def bake_flush(rig, res: int = 1024, folder: str | None = None) -> str:
    """Bake the flush mask (head tile from the face anchors, the rest FLUSH_BODY) as a MASK
    layer of the flush map; returns its path."""
    from ..base import builder
    from ..core import udim
    from ..core import viewpaint as vp
    from . import face, textures
    body = rig.insideout.body
    points, tris, corner, uv = wvp.mesh_arrays(body)
    st = wvp._stack(rig)
    verts, _, _ = builder.evaluate(rig.insideout)
    anchors = face.head(verts).anchors
    shift = points.mean(0) - verts.mean(0)
    anchors = {k: (np.asarray(v) + shift if np.ndim(v) else v) for k, v in anchors.items()}
    folder = folder or os.path.join(bpy.path.abspath("//") or bpy.app.tempdir, "insideout_flush")
    os.makedirs(folder, exist_ok=True)
    path = ts.udim_path(folder, rig.name, "flush_regions")
    head = udim.TILES["head"]
    for t in sorted(st.tiles):
        if t == head:
            tx = vp.texels(points, tris, corner, uv, t, res)
            m = flush_regions(tx.pos, tx.mask, anchors)
        else:
            m = np.full((16, 16), FLUSH_BODY)
        wvp._save_exr(np.repeat(m[..., None], 3, -1), path.replace("<UDIM>", str(t)), data=True)
    st.layers = [la for la in st.layers if not (la.map == "flush" and la.name == FLUSH_LAYER)]
    st.add(ts.Layer(name=FLUSH_LAYER, kind="MASK", map="flush", blend="MIX", source=path,
                    meta=dict(res=res, method="face anchors (wrap.pigments.flush_regions)")))
    textures.save_stack(rig, st)
    textures.build(rig)
    return path


class IO_OT_split_pigments(bpy.types.Operator):
    """Turn the AI-painted skin colour into melanin and blood maps (freckles follow a tan, lips follow flush and pallor)"""
    bl_idname = "insideout.split_pigments"
    bl_label = "Split into Pigments"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        from ..base import builder
        rig = builder.active_character(context)
        return rig is not None and rig.insideout.body is not None

    def execute(self, context):
        from ..base import builder
        try:
            rep = split(builder.active_character(context))
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Split '{rep['layer']}': colour left over {rep['residual']:.3f} "
                              f"(was {rep['painted']:.3f})")
        return {'FINISHED'}


CLASSES = (IO_OT_split_pigments,)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
