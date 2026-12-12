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
    m = mask if mask.any() else np.ones_like(mask)
    return dict(layer=la.name, tile=tile, paths=out,
                melanin_range=[float(np.percentile(p.melanin[m], 2)), float(np.percentile(p.melanin[m], 98))],
                blood_range=[float(np.percentile(p.blood[m], 2)), float(np.percentile(p.blood[m], 98))],
                residual=float(np.abs(p.residual[m] - 1).mean()),
                painted=float(np.abs(detail[m] - 1).mean()))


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
