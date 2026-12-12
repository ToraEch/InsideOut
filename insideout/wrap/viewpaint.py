# SPDX-License-Identifier: GPL-3.0-or-later
"""AI view painting in Blender.

1. Orbit cameras frame one UDIM tile's part of the body (the head by default).
2. Each view gets depth, normal and line guides (core.viewpaint), written as PNGs.
3. nb_gen paints every view on the local ComfyUI. The first painted view is the
   IP-Adapter reference of the others, so the views agree on the person.
4. The painted views are projected back onto the tile's texels, gaps are filled,
   painted-in light is divided out, and the result becomes an ``albedo_detail``
   layer (multiply) of the texture stack, saved as a UDIM EXR set.

The colour detail is normalised so the skin tone stays with the melanin and blood
maps (and the flush / pale / cold controls keep working); "Keep painted tone" keeps
the painted tone instead."""
import json
import os
import threading

import bpy
import numpy as np

from ..core import texstack as ts
from ..core import udim
from ..core import viewpaint as vp

LAYER_MAP = "albedo_detail"
DEFAULT_PROMPT = ("photograph of a person's head with a completely bald scalp, bare neck and shoulders, "
                  "natural defined eyebrows, "
                  "realistic skin with pores, fine freckles and natural colour variation, natural lip colour, "
                  "flat even overcast lighting, no shadows, no shine, neutral expression, plain grey background")
DEFAULT_NEGATIVE = ("scalp hair, hairstyle, stubble, beard, buzz cut, hat, glasses, makeup, clothing, turtleneck, "
                    "shirt, collar, scarf, jewellery, scars, scratches, lines, shaved hair shadow, harsh shadows, "
                    "specular highlights, rim light, "
                    "coloured light, text, watermark, cartoon, painting, blurry, extra face")
# The model knows faces too well: views that look at the back or top of a head still get a face
# painted in. The head sets therefore only use views that see the face; what they miss is filled.
VIEW_SETS = {"3": ("front", "three_quarter_l", "three_quarter_r"),
             "5": ("front", "three_quarter_l", "three_quarter_r", "profile_l", "profile_r"),
             "8": vp.DEFAULT_VIEWS}
VIEW_TEXT = {"front": "front view, looking straight at the camera",
             "three_quarter_l": "three-quarter view, head turned to the side",
             "three_quarter_r": "three-quarter view, head turned to the side",
             "profile_l": "side profile view", "profile_r": "side profile view",
             "back": "view from directly behind, back of the head only, no face visible",
             "top": "view from directly above, top of the head only, no face visible",
             "under": "view from below the chin"}
NO_FACE = ("back", "top")


def view_prompt(name: str, prompt: str, negative: str) -> tuple[str, str]:
    """The prompt for one view: where the camera is, then the user's prompt."""
    p = f"{VIEW_TEXT.get(name, '')}, {prompt}".strip(", ")
    n = f"{negative}, face, eyes, nose, mouth, lips" if name in NO_FACE else negative
    return p, n
TILE_ITEMS = [(str(t), f"{r.title()} ({t})", f"Paint the {r} tile") for r, t in udim.TILES.items()]


# ---- mesh and images ---------------------------------------------------------------


def mesh_arrays(body):
    """World-space points, triangles, per-corner UV indices and UDIM UVs of the evaluated body."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        uv_layer = me.uv_layers.get("UDIM") or me.uv_layers.active
        if uv_layer is None:
            raise ValueError(f"{body.name} has no UV map")
        n = len(me.vertices)
        co = np.empty(n * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        mw = np.array(body.matrix_world)
        pts = co @ mw[:3, :3].T + mw[:3, 3]
        me.calc_loop_triangles()
        t = len(me.loop_triangles)
        tris = np.empty(t * 3, np.int64)
        loops = np.empty(t * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", tris)
        me.loop_triangles.foreach_get("loops", loops)
        uv = np.empty(len(me.loops) * 2)
        uv_layer.data.foreach_get("uv", uv)
    finally:
        ev.to_mesh_clear()
    return pts, tris.reshape(-1, 3), loops.reshape(-1, 3), uv.reshape(-1, 2)


def _save_png(arr: np.ndarray, path: str):
    """(h, w) or (h, w, 3) array in 0..1, row 0 at the top -> 8-bit PNG."""
    a = np.asarray(arr, float)
    if a.ndim == 2:
        a = a[..., None].repeat(3, 2)
    h, w = a.shape[:2]
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = np.clip(a[..., :3], 0, 1)
    im = bpy.data.images.new("io_vp_tmp", w, h, alpha=False)
    try:
        im.colorspace_settings.name = 'Non-Color'  # write the numbers as they are
        im.pixels.foreach_set(rgba[::-1].ravel())
        im.filepath_raw = path
        im.file_format = 'PNG'
        im.save()
    finally:
        bpy.data.images.remove(im)


def _load_png(path: str) -> np.ndarray:
    """8-bit image -> (h, w, 3) float array of its stored (sRGB-encoded) values, row 0 at the top."""
    im = bpy.data.images.load(path, check_existing=False)
    try:
        im.colorspace_settings.name = 'Non-Color'
        w, h = im.size
        px = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(px)
    finally:
        bpy.data.images.remove(im)
    return px.reshape(h, w, 4)[::-1, :, :3].astype(float)


def _save_exr(arr: np.ndarray, path: str, data: bool = False):
    """Write ``arr`` to an EXR exactly as the numbers are. Colour arrays are ACEScg values
    and the material reads them as ACEScg; ``data`` (heights, multipliers) is read raw.
    The buffer is always tagged Non-Color while saving: a float image tagged with a colour
    space is converted on save (it came out with an sRGB curve: 0.5 -> 0.735, which
    flattened every painted colour layer)."""
    h, w = arr.shape[:2]
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = arr[..., :3]
    im = bpy.data.images.new("io_vp_exr", w, h, alpha=False, float_buffer=True)
    try:
        im.colorspace_settings.name = ts.RAW
        im.pixels.foreach_set(rgba[::-1].ravel())
        im.use_half_precision = True
        im.update()  # see textures.save_textures: the format only sticks once the buffer exists
        im.file_format = 'OPEN_EXR'
        im.filepath_raw = path
        im.save()
    finally:
        bpy.data.images.remove(im)


def _colorspaces():
    try:
        return {i.identifier for i in bpy.types.ColorManagedInputColorspaceSettings.bl_rna.properties["name"].enum_items}
    except (KeyError, AttributeError):
        return set()


# ---- the three steps -------------------------------------------------------------------


class Job:
    """Everything one view-painting run needs, on disk under ``folder``."""

    def __init__(self, rig, tile: int, names, size: int, folder: str):
        self.rig_name = rig.name
        self.tile = int(tile)
        self.size = int(size)
        self.folder = folder
        self.points, self.tris, self.corner, self.uv = mesh_arrays(rig.insideout.body)
        on = vp.tile_faces(self.corner, self.uv, self.tile)
        if not on.any():
            raise ValueError(f"nothing of {rig.name} is on UDIM tile {self.tile}")
        center, radius = vp.framing(self.points[np.unique(self.tris[on])])
        self.views = vp.orbit_views(center, radius, tuple(names), size=(self.size, self.size))
        self.guides = {}

    def path(self, kind: str, view: str) -> str:
        return os.path.join(self.folder, f"{kind}_{view}.png")

    def write_guides(self):
        """Depth, normal and line PNGs per view (seam lines too, so the model keeps edges clean)."""
        os.makedirs(self.folder, exist_ok=True)
        seam = _seam_triangles(self.tris, self.corner, self.uv)
        for v in self.views:
            g = vp.guides(self.points, self.tris, seam, v)
            self.guides[v.name] = g
            _save_png(g.depth_img, self.path("depth", v.name))
            _save_png(g.normal_img, self.path("normal", v.name))
            _save_png(g.lines_img, self.path("lines", v.name))
        return self.guides

    def painted(self):
        """(guides, linear ACEScg image) for every view that has a painted PNG."""
        out = []
        for v in self.views:
            p = self.path("painted", v.name)
            if not os.path.exists(p):
                continue
            g = self.guides.get(v.name) or vp.guides(self.points, self.tris, None, v)
            img = vp.srgb_to_acescg(_load_png(p))
            if img.shape[:2] != g.mask.shape:
                raise ValueError(f"{os.path.basename(p)} is {img.shape[1]}x{img.shape[0]}, "
                                 f"the guides are {self.size}x{self.size}")
            out.append((g, img))
        return out


def _seam_triangles(tris, corner, uv):
    """Triangles that touch a UV seam (a vertex used with two different UVs)."""
    v = tris.ravel()
    c = uv[corner.ravel()]
    key = np.round(c * 1e5).astype(np.int64)
    order = np.lexsort((key[:, 1], key[:, 0], v))
    vs, ks = v[order], key[order]
    new = np.r_[True, (vs[1:] != vs[:-1]) | (ks[1:] != ks[:-1]).any(1)]
    per_vertex = np.bincount(vs[new], minlength=v.max() + 1)
    return (per_vertex[tris] > 1).any(1)


def run_views(nb, job: Job, workflow: str, prompt: str, negative: str, seed: int, refs=(), progress=None,
              wait_s: int = 300) -> dict:
    """Paint every view with nb_gen (safe to run off the main thread: files only).
    The first painted view becomes the style reference of the rest. Returns the last sidecar."""
    meta = {}
    refs = list(refs)
    for i, v in enumerate(job.views):
        if progress:
            progress(i, len(job.views), v.name)
        vprompt, vneg = view_prompt(v.name, prompt, negative)
        res = nb.generate(workflow=workflow, out_path=job.path("painted", v.name), prompt=vprompt,
                          negative=vneg, refs=refs[:1], depth=job.path("depth", v.name),
                          normal=job.path("normal", v.name), lines=job.path("lines", v.name),
                          seed=seed, size=(job.size, job.size), holder="InsideOut", wait_s=wait_s)
        meta = res
        if not refs:
            refs = [job.path("painted", v.name)]
    return meta


def bake(rig, job: Job, res: int, name: str, keep_tone: bool = False, shipping: bool = True,
         meta: dict | None = None):
    """Painted views -> an albedo_detail UDIM EXR set and a texture-stack layer."""
    painted = job.painted()
    if not painted:
        raise ValueError("no painted views to bake")
    albedo = ts.skin_albedo(ts.SPEC["melanin"].default[0], ts.SPEC["blood"].default[0]) if keep_tone else None
    b = vp.bake_tile(job.points, job.tris, job.corner, job.uv, job.tile, res, painted, albedo=albedo)
    _fade_lids(rig, job, b)
    st = _stack(rig)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
    path = ts.udim_path(job.folder, rig.name, f"{LAYER_MAP}_{safe}")
    for tile in sorted(st.tiles):
        tex = b.detail if tile == job.tile else np.ones((16, 16, 3))
        _save_exr(tex, path.replace("<UDIM>", str(tile)))
    first = path.replace("<UDIM>", str(min(st.tiles)))
    for im in bpy.data.images:
        if im.filepath and bpy.path.abspath(im.filepath) == first:
            im.reload()
    st.layers = [la for la in st.layers if not (la.map == LAYER_MAP and la.name == name)]
    st.add(ts.Layer(name=name, kind="AI_PAINT", map=LAYER_MAP, blend="MULTIPLY", source=path,
                    shipping=shipping, meta=dict(meta or {}, coverage=round(b.coverage, 4), tile=job.tile,
                                                 views=[v.name for v in job.views])))
    from . import textures
    textures.save_stack(rig, st)
    textures.build(rig)
    with open(os.path.join(job.folder, "bake.json"), "w") as f:
        json.dump(dict(layer=name, source=path, coverage=b.coverage, res=res, keep_tone=keep_tone), f, indent=1)
    return b, path


def _fade_lids(rig, job, b, reach: float = 0.007, soft: float = 0.005):
    """On the head tile, fade painted detail out over the eyelids: the views paint lashes
    there, which smear into ridges once the lids close (the lashes come from the groom).
    The lids are the skin over the front of the eyeball: within ``reach`` of its surface
    (fully faded) plus ``soft`` (fading back in), in front of its centre, and from just
    below the eye to the lid crease. Measured from the eye centre alone, the upper lid
    (13 to 20 mm away) got almost none of the fade."""
    if job.tile != udim.TILES["head"]:
        return
    try:
        from ..base import builder
        from . import face
        verts, _, _ = builder.evaluate(rig.insideout)
        anchors = face.head(verts).anchors
    except (ValueError, FileNotFoundError):
        return
    shift = job.points.mean(0) - verts.mean(0)
    b.detail[:] = 1.0 + (b.detail - 1.0) * (1.0 - lid_mask(b.texels.pos, anchors, shift, reach, soft)[..., None])


def lid_mask(pos, anchors, shift=0.0, reach: float = 0.007, soft: float = 0.005) -> np.ndarray:
    """0..1 per texel position: 1 on the eyelids (see _fade_lids)."""
    lid = np.zeros(pos.shape[:-1])
    for e in ("eye_l", "eye_r"):
        c = np.asarray(anchors[e], float) + shift
        r = float(anchors.get(f"{e}_radius", 0.012))
        rel = pos - c
        d = np.linalg.norm(rel, axis=-1) - r                 # height above the eyeball
        shell = np.clip(1 - (d - reach) / soft, 0, 1)
        front = np.clip(1 - (rel[..., 1] + 0.2 * r) / (0.3 * r), 0, 1)       # -Y is the front
        band = np.clip(1 - (np.abs(rel[..., 2] - 0.25 * r) - 0.95 * r) / (0.3 * r), 0, 1)
        lid = np.maximum(lid, shell * front * band)
    return lid


def _sidecar(folder):
    """nb_gen's sidecar of the first painted view, and whether its model may ship.
    Views painted by hand (no sidecar) ship; an unknown model does not."""
    meta = {}
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else ():
        if name.startswith("painted_") and name.endswith(".json"):
            with open(os.path.join(folder, name)) as f:
                meta = json.load(f)
            break
    if not meta.get("workflow"):
        return meta, True
    try:
        from . import film
        ver = film.verdicts().get(meta["workflow"])
    except Exception:
        ver = None
    return meta, bool(ver and ver.shippable)


def _nb():
    from . import film
    return film.load("nb_gen")


def _stack(rig):
    from . import textures
    return textures.stack(rig)


def job_folder(g, rig, tile, seed) -> str:
    return os.path.join(bpy.path.abspath(g.out_dir), "viewpaint", f"{rig.name}_{tile}_s{seed}")


# ---- settings and operators ---------------------------------------------------------------


class IO_ViewPaintSettings(bpy.types.PropertyGroup):
    tile: bpy.props.EnumProperty(name="Tile", items=TILE_ITEMS, default="1001")
    views: bpy.props.EnumProperty(name="Views", default="5", items=[
        ("3", "3 views", "Front and both three-quarters: fastest"),
        ("5", "5 views", "Adds both profiles: the face and ears (recommended for the head)"),
        ("8", "8 views", "Adds back, top and under: for the body tiles; on a head the model tends to paint "
                         "extra faces")])
    resolution: bpy.props.EnumProperty(name="Texels", default="2048", items=[
        ("1024", "1K", "Quick look"), ("2048", "2K", "Matches what 1024 px views can resolve"),
        ("4096", "4K", "Slow; only with 1536 or 2048 px views")])
    keep_tone: bpy.props.BoolProperty(
        name="Keep painted tone", default=False,
        description="Keep the painted skin tone instead of leaving tone to the melanin and blood maps")
    status: bpy.props.StringProperty(default="")
    busy: bpy.props.BoolProperty(default=False, options={'SKIP_SAVE'})


def _poll(context):
    from ..base import builder
    rig = builder.active_character(context)
    return rig is not None and rig.insideout.body is not None


class IO_OT_viewpaint_guides(bpy.types.Operator):
    """Write the depth, normal and line guides of every view (to check framing, or paint elsewhere)"""
    bl_idname = "insideout.viewpaint_guides"
    bl_label = "Write Guides"

    @classmethod
    def poll(cls, context):
        return _poll(context)

    def execute(self, context):
        from ..base import builder
        rig = builder.active_character(context)
        g, s = context.scene.insideout_gen, context.scene.insideout_viewpaint
        try:
            job = Job(rig, s.tile, VIEW_SETS[s.views], int(g.size), job_folder(g, rig, s.tile, g.seed))
            job.write_guides()
        except (ValueError, OSError) as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        s.status = f"Guides for {len(job.views)} views in {job.folder}"
        self.report({'INFO'}, s.status)
        return {'FINISHED'}


class IO_OT_viewpaint_bake(bpy.types.Operator):
    """Project the painted views (painted_<view>.png in the run folder) onto the UDIM tile as a colour detail layer"""
    bl_idname = "insideout.viewpaint_bake"
    bl_label = "Bake Painted Views"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return _poll(context)

    def execute(self, context):
        from ..base import builder
        rig = builder.active_character(context)
        g, s = context.scene.insideout_gen, context.scene.insideout_viewpaint
        folder = job_folder(g, rig, s.tile, g.seed)
        meta, shipping = _sidecar(folder)
        try:
            job = Job(rig, s.tile, VIEW_SETS[s.views], int(g.size), folder)
            b, _ = bake(rig, job, int(s.resolution), f"AI paint {s.tile} s{g.seed}", s.keep_tone, shipping, meta)
        except (ValueError, OSError, RuntimeError) as e:
            self.report({'ERROR'}, f"Bake failed: {e}")
            return {'CANCELLED'}
        s.status = f"Baked {len(job.painted())} views, {b.coverage:.0%} of the tile seen directly"
        self.report({'INFO'}, s.status)
        return {'FINISHED'}


class IO_OT_viewpaint(bpy.types.Operator):
    """Paint the tile with nb_gen from every view (one GPU job at a time), then bake it into the texture stack"""
    bl_idname = "insideout.viewpaint"
    bl_label = "Paint From Views"

    blocking: bpy.props.BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    _thread = None
    _timer = None
    _result = None
    _progress = ""

    @classmethod
    def poll(cls, context):
        return _poll(context) and not context.scene.insideout_viewpaint.busy

    def execute(self, context):
        from ..base import builder
        from . import film
        rig = builder.active_character(context)
        g, s = context.scene.insideout_gen, context.scene.insideout_viewpaint
        try:
            ver = film.verdicts().get(g.workflow)
        except Exception as e:  # nb_gen missing
            self.report({'ERROR'}, f"nb_gen is not available: {e}")
            return {'CANCELLED'}
        if g.for_shipping and (ver is None or not ver.shippable):
            self.report({'ERROR'}, f"{g.workflow} is not cleared for shipped textures: {ver.reason if ver else 'unknown'}")
            return {'CANCELLED'}
        try:
            job = Job(rig, s.tile, VIEW_SETS[s.views], int(g.size), job_folder(g, rig, s.tile, g.seed))
            job.write_guides()
        except (ValueError, OSError) as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        nb = _nb()
        args = dict(workflow=g.workflow, prompt=g.prompt or DEFAULT_PROMPT, negative=g.negative or DEFAULT_NEGATIVE,
                    seed=g.seed)
        self._job, self._rig_name, self._shipping = job, rig.name, bool(ver and ver.shippable)

        def progress(i, n, name):
            IO_OT_viewpaint._progress = f"Painting view {i + 1} of {n} ({name.replace('_', ' ')})..."

        def run():
            try:
                IO_OT_viewpaint._result = ("ok", run_views(nb, job, progress=progress, **args))
            except Exception as e:
                IO_OT_viewpaint._result = ("error", str(e))

        IO_OT_viewpaint._result = None
        IO_OT_viewpaint._progress = "Starting..."
        if self.blocking:
            run()
            return self._finish(context)
        s.busy = True
        s.status = IO_OT_viewpaint._progress
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        self._timer = context.window_manager.event_timer_add(0.5, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        s = context.scene.insideout_viewpaint
        if self._thread.is_alive():
            if s.status != IO_OT_viewpaint._progress:
                s.status = IO_OT_viewpaint._progress
                for area in context.screen.areas if context.screen else ():
                    area.tag_redraw()
            return {'PASS_THROUGH'}
        context.window_manager.event_timer_remove(self._timer)
        return self._finish(context)

    def _finish(self, context):
        g, s = context.scene.insideout_gen, context.scene.insideout_viewpaint
        s.busy = False
        kind, res = IO_OT_viewpaint._result or ("error", "no result")
        if kind == "error":
            s.status = "Failed: " + res
            self.report({'ERROR'}, s.status)
            return {'CANCELLED'}
        meta, _ = _sidecar(self._job.folder)
        rig = bpy.data.objects.get(self._rig_name)
        if rig is None:
            s.status = "Failed: the character was deleted while painting"
            return {'CANCELLED'}
        try:
            b, _ = bake(rig, self._job, int(s.resolution), f"AI paint {self._job.tile} s{g.seed}", s.keep_tone,
                        self._shipping, meta)
        except (ValueError, OSError, RuntimeError) as e:
            s.status = f"Bake failed: {e}"
            self.report({'ERROR'}, s.status)
            return {'CANCELLED'}
        s.status = f"Painted {len(self._job.views)} views, {b.coverage:.0%} of the tile seen directly"
        self.report({'INFO'}, s.status)
        return {'FINISHED'}


CLASSES = (IO_ViewPaintSettings, IO_OT_viewpaint_guides, IO_OT_viewpaint_bake, IO_OT_viewpaint)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.insideout_viewpaint = bpy.props.PointerProperty(type=IO_ViewPaintSettings)


def unregister():
    del bpy.types.Scene.insideout_viewpaint
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
