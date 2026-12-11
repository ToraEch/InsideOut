# SPDX-License-Identifier: GPL-3.0-or-later
"""Wrap the film tool scripts (nb_lookdev, nb_groom, texture_pass, nb_gen).

The scripts are used as they are: this module only finds and imports them,
keeps a per-character groom recipe, and exposes them as operators. By default
the copy bundled in ``insideout/film_tools`` is used; the add-on preferences
can point at a live scripts folder instead.

Phase 1 gate: a CC4 character's whole lookdev (skin layer, zones, eyes,
tears, sweat, fuzz, strand groom, brows) rebuilds from one button, and
headless through ``tools/io_headless.py``.
"""

import importlib
import os
import sys
import threading
from pathlib import Path

import bpy

from .. import prefs
from ..core import licenses

BUNDLED = Path(__file__).resolve().parent.parent / "film_tools"
LOOKDEV_PARTS = ("zones", "skin", "eyes", "tears", "sweat", "fuzz")
_loaded_from: dict[str, str] = {}

# Rig properties nb_lookdev / nb_groom read (label, prop, group)
LOOKDEV_CONTROLS = [
    ("Look", [("Realism", "nb_realism"), ("Detail level", "nb_lod")]),
    ("Skin", [("Pores", "nb_pore"), ("Oil", "nb_oil"), ("Freckles", "nb_freckles"), ("Peach fuzz", "nb_fuzz")]),
    ("Wetness", [("Wet", "nb_wet"), ("Sweat", "nb_sweat"), ("Lip moisture", "nb_lip_moist")]),
    ("Colour", [("Flush", "nb_flush"), ("Pale", "nb_pale"), ("Cold", "nb_cold")]),
    ("Eyes", [("Watery eyes", "nb_watery"), ("Tear left", "nb_tear_L"), ("Tear right", "nb_tear_R")]),
    ("Hair", [("Frizz", "nb_frizz"), ("Flyaways", "nb_flyaways")]),
]
REALISM_NAMES = ("Clean", "Realistic", "Photoreal")
LOD_NAMES = ("Wide", "Mid", "Close-up")


# ---- loading ---------------------------------------------------------------
def _dirs():
    p = prefs.get()
    tools = Path(p.film_tools_dir) if p and p.film_tools_dir else BUNDLED
    gen = Path(p.nb_gen_dir) if p and p.nb_gen_dir else BUNDLED
    return tools, gen


def load(name: str):
    """Import one of the film modules from the configured folder."""
    tools, gen = _dirs()
    folder = gen if name == "nb_gen" else tools
    folder = str(folder)
    if not (Path(folder) / (name if name == "nb_gen" else name + ".py")).exists():
        raise FileNotFoundError(f"{name} not found in {folder}")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    mod = sys.modules.get(name)
    if mod is not None and _loaded_from.get(name) != folder:
        del sys.modules[name]
        mod = None
    if mod is None:
        mod = importlib.import_module(name)
        _loaded_from[name] = folder
    if name == "nb_gen":
        p = prefs.get()
        if p and p.comfy_url:
            os.environ["NB_COMFY"] = p.comfy_url
            core = sys.modules.get("nb_gen.core")
            if core is not None:
                core.URL = p.comfy_url
    return mod


def source_of(name: str) -> str:
    return "bundled copy" if _loaded_from.get(name, str(BUNDLED)) == str(BUNDLED) else _loaded_from[name]


# ---- character checks ----------------------------------------------------------
def is_cc4_rig(obj) -> bool:
    return bool(obj and obj.type == 'ARMATURE' and any(c.name.startswith("CC_Base_Body") for c in obj.children_recursive))


def active_rig(context):
    o = context.active_object
    while o is not None and o.type != 'ARMATURE':
        o = o.parent
    return o


def has_lookdev(rig) -> bool:
    return rig is not None and "nb_lod" in rig.keys()


# ---- groom recipe --------------------------------------------------------------
def _hex(col) -> str:
    def lin2srgb(c):
        return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
    return "#" + "".join(f"{max(0, min(255, round(lin2srgb(c) * 255))):02X}" for c in col[:3])


def _from_hex(h: str):
    h = h.lstrip("#")
    def srgb2lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return tuple(srgb2lin(int(h[i:i + 2], 16) / 255) for i in (0, 2, 4))


def parse_boost(text: str) -> dict:
    out = {}
    for part in text.replace(";", ",").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = float(v)
    return out


class IO_GroomRecipe(bpy.types.PropertyGroup):
    cards: bpy.props.StringProperty(name="Hair cards", default="Hair_Base, Real_Hair, Bang, Bun",
                                    description="Names of the CC4 hair-card objects to turn into strands")
    brows: bpy.props.StringProperty(name="Brow cards", default="Female_Angled")
    root: bpy.props.FloatVectorProperty(name="Root", subtype='COLOR', size=3, min=0, max=1,
                                        default=_from_hex("#5E2210"))
    tip: bpy.props.FloatVectorProperty(name="Tip", subtype='COLOR', size=3, min=0, max=1,
                                       default=_from_hex("#A5481B"))
    brow_root: bpy.props.FloatVectorProperty(name="Brow root", subtype='COLOR', size=3, min=0, max=1,
                                             default=_from_hex("#552210"))
    brow_tip: bpy.props.FloatVectorProperty(name="Brow tip", subtype='COLOR', size=3, min=0, max=1,
                                            default=_from_hex("#9A4A22"))
    per_cm: bpy.props.FloatProperty(name="Strands per cm", default=120.0, min=1.0, soft_max=400.0)
    boost: bpy.props.StringProperty(name="Density boost", default="Bun=2.6, Bang=1.3",
                                    description="Extra density per card, e.g. Bun=2.6, Bang=1.3")
    grow_brows: bpy.props.BoolProperty(name="Grow brows", default=True)
    brow_density: bpy.props.FloatProperty(name="Brow hairs per cm²", default=95.0, min=1.0)
    brow_seed: bpy.props.IntProperty(name="Brow seed", default=11)
    parts: bpy.props.EnumProperty(
        name="Lookdev parts", options={'ENUM_FLAG'},
        items=[(p.upper(), p.capitalize(), f"Build {p}") for p in LOOKDEV_PARTS],
        default={p.upper() for p in LOOKDEV_PARTS})

    def as_kwargs(self, rig_name):
        return dict(
            rig_name=rig_name,
            cards=tuple(c.strip() for c in self.cards.split(",") if c.strip()),
            brows=self.brows.strip(),
            root=_hex(self.root), tip=_hex(self.tip),
            brow_root=_hex(self.brow_root), brow_tip=_hex(self.brow_tip),
            per_cm=self.per_cm, boost=parse_boost(self.boost) or None,
        )


def prepare_cc4(rig) -> int:
    """Blender 5.3 compatibility shim, applied before the scripts run.

    Blender 5.3 hides "Subsurface IOR" unless the Principled BSDF already uses
    Random Walk (Skin), so ``nb_lookdev.skin`` failed on a material that had a
    different method. The script sets that method anyway; we set it first."""
    body = next((c for c in rig.children_recursive if c.name.startswith("CC_Base_Body")), None)
    n = 0
    for slot in (body.material_slots if body else []):
        m = slot.material
        if m and m.name.startswith("Std_Skin_") and m.node_tree:
            for node in m.node_tree.nodes:
                if node.type == 'BSDF_PRINCIPLED' and node.subsurface_method != 'RANDOM_WALK_SKIN':
                    node.subsurface_method = 'RANDOM_WALK_SKIN'
                    n += 1
    return n


def clear_groom(rig, cards) -> int:
    """Remove strands from an earlier groom build so a rebuild starts clean.

    nb_groom was written for one run on a fresh file: on a second run,
    grow_brows deletes and recreates the brow material, which leaves empty
    material slots on the earlier strand objects and makes build() fail."""
    names = {f"NB_Groom_{c}" for c in cards if c} | {f"NB_Brows_{rig.name}"}
    n = 0
    for name in names:
        ob = bpy.data.objects.get(name)
        if ob is not None and ob.parent == rig:
            data = ob.data
            bpy.data.objects.remove(ob)
            if data is not None and data.users == 0 and data.name in bpy.data.hair_curves:
                bpy.data.hair_curves.remove(data)
            n += 1
        orphan = bpy.data.hair_curves.get(name)  # grow_brows deletes its card object but keeps the data
        if orphan is not None and orphan.users == 0:
            bpy.data.hair_curves.remove(orphan)
    return n


def rebuild_lookdev(rig, recipe=None, groom=True, parts=None) -> dict:
    """Whole lookdev from one call: nb_lookdev.apply + nb_groom.build + grow_brows."""
    L = load("nb_lookdev")
    prepare_cc4(rig)
    parts = tuple(parts or (sorted(p.lower() for p in recipe.parts) if recipe else LOOKDEV_PARTS))
    parts = tuple(p for p in LOOKDEV_PARTS if p in parts)  # keep the scripts' order
    report = {"lookdev": L.apply(rig.name, parts=parts)}
    if groom:
        G = load("nb_groom")
        kw = recipe.as_kwargs(rig.name) if recipe else dict(rig_name=rig.name)
        clear_groom(rig, list(kw.get("cards", ())) + [kw.get("brows", "")])
        report["groom"] = G.build(**kw)
        if recipe is None or recipe.grow_brows:
            bkw = dict(rig_name=rig.name)
            if recipe:
                bkw.update(cards=recipe.brows.strip(), per_cm2=recipe.brow_density, seed=recipe.brow_seed)
            report["brows"] = G.grow_brows(**bkw)
    return report


# ---- operators ---------------------------------------------------------------
class IO_OT_lookdev_rebuild(bpy.types.Operator):
    """Rebuild the whole lookdev of the active CC4 character: skin layer, zones, eyes, tears, sweat, fuzz, strands and brows"""
    bl_idname = "insideout.lookdev_rebuild"
    bl_label = "Rebuild Lookdev"
    bl_options = {'REGISTER', 'UNDO'}

    groom: bpy.props.BoolProperty(name="Include hair", default=True)

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and is_cc4_rig(active_rig(context))

    def execute(self, context):
        rig = active_rig(context)
        try:
            rep = rebuild_lookdev(rig, rig.insideout_groom, groom=self.groom)
        except Exception as e:  # surface script errors in the UI, not a traceback
            self.report({'ERROR'}, f"Lookdev failed: {e}")
            return {'CANCELLED'}
        self.report({'INFO'}, "Lookdev rebuilt: " + ", ".join(rep))
        return {'FINISHED'}


class IO_OT_lookdev_apply(bpy.types.Operator):
    """Build only the selected lookdev parts on the active CC4 character"""
    bl_idname = "insideout.lookdev_apply"
    bl_label = "Build Parts"
    bl_options = {'REGISTER', 'UNDO'}

    poll = classmethod(lambda cls, c: c.mode == 'OBJECT' and is_cc4_rig(active_rig(c)))

    def execute(self, context):
        rig = active_rig(context)
        try:
            rep = rebuild_lookdev(rig, rig.insideout_groom, groom=False)
        except Exception as e:
            self.report({'ERROR'}, f"Lookdev failed: {e}")
            return {'CANCELLED'}
        self.report({'INFO'}, f"Built: {', '.join(rep['lookdev'])}")
        return {'FINISHED'}


class IO_OT_groom_build(bpy.types.Operator):
    """Turn the character's hair cards into strands that follow the rig"""
    bl_idname = "insideout.groom_build"
    bl_label = "Cards to Strands"
    bl_options = {'REGISTER', 'UNDO'}

    poll = classmethod(lambda cls, c: c.mode == 'OBJECT' and is_cc4_rig(active_rig(c)))

    def execute(self, context):
        rig = active_rig(context)
        r = rig.insideout_groom
        try:
            G = load("nb_groom")
            G.build(**r.as_kwargs(rig.name))
            if r.grow_brows:
                G.grow_brows(rig_name=rig.name, cards=r.brows.strip(), per_cm2=r.brow_density, seed=r.brow_seed)
        except Exception as e:
            self.report({'ERROR'}, f"Groom failed: {e}")
            return {'CANCELLED'}
        return {'FINISHED'}


class IO_OT_texture_pass(bpy.types.Operator):
    """Add roughness breakup, smudges, tone shift and micro-bump to plain props and gear (skips materials already done)"""
    bl_idname = "insideout.texture_pass"
    bl_label = "Prop Texture Pass"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        try:
            load("texture_pass").build()
        except Exception as e:
            self.report({'ERROR'}, f"Texture pass failed: {e}")
            return {'CANCELLED'}
        return {'FINISHED'}


# ---- nb_gen ------------------------------------------------------------------------------
class IO_GenSettings(bpy.types.PropertyGroup):
    workflow: bpy.props.EnumProperty(name="Workflow", items=lambda s, c: workflow_items())
    prompt: bpy.props.StringProperty(name="Prompt", default="")
    negative: bpy.props.StringProperty(name="Negative", default="")
    seed: bpy.props.IntProperty(name="Seed", default=0, min=0)
    size: bpy.props.EnumProperty(name="Size", items=[("1024", "1024", ""), ("1536", "1536", ""), ("2048", "2048", "")],
                                 default="1024")
    out_dir: bpy.props.StringProperty(name="Output", subtype='DIR_PATH', default="//textures/ai/")
    for_shipping: bpy.props.BoolProperty(
        name="For a shipped texture", default=True,
        description="Only allow models cleared for commercial use (research-only models are for concepts)")
    status: bpy.props.StringProperty(default="")
    busy: bpy.props.BoolProperty(default=False, options={'SKIP_SAVE'})


_WF_CACHE: list = []


def verdicts():
    nb = load("nb_gen")
    table = licenses.load_table(Path(_loaded_from["nb_gen"]) / "nb_gen" / "licenses.json")
    return licenses.judge_all(nb.workflows(), table)


def workflow_items():
    if not _WF_CACHE:
        try:
            v = verdicts()
            for i, (name, ver) in enumerate(sorted(v.items(), key=lambda kv: (not kv[1].shippable, kv[0]))):
                icon = 'CHECKMARK' if ver.shippable else 'ERROR'
                tag = "commercial OK" if ver.shippable else "concept only"
                _WF_CACHE.append((name, f"{name}  ({tag})", ver.reason, icon, i))
        except Exception as e:  # nb_gen missing
            _WF_CACHE.append(("NONE", "nb_gen not available", str(e), 'ERROR', 0))
    return _WF_CACHE


class IO_OT_gen_texture(bpy.types.Operator):
    """Paint an image with nb_gen on the local ComfyUI (one GPU job at a time; the licence is logged in a sidecar)"""
    bl_idname = "insideout.gen_texture"
    bl_label = "Generate"

    _thread = None
    _timer = None
    _result = None

    @classmethod
    def poll(cls, context):
        g = context.scene.insideout_gen
        return not g.busy and g.workflow != "NONE"

    def execute(self, context):
        g = context.scene.insideout_gen
        ver = verdicts().get(g.workflow)
        if g.for_shipping and (ver is None or not ver.shippable):
            self.report({'ERROR'}, f"{g.workflow} is not cleared for shipped textures: {ver.reason if ver else 'unknown'}")
            return {'CANCELLED'}
        nb = load("nb_gen")
        out_dir = bpy.path.abspath(g.out_dir)
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, f"{g.workflow}_{g.seed}.png")
        size = (int(g.size), int(g.size))
        args = dict(workflow=g.workflow, out_path=out, prompt=g.prompt, negative=g.negative, seed=g.seed,
                    size=size, holder="InsideOut", wait_s=0)

        def run():
            try:
                IO_OT_gen_texture._result = ("ok", nb.generate(**args))
            except Exception as e:
                IO_OT_gen_texture._result = ("error", str(e))

        IO_OT_gen_texture._result = None
        g.busy = True
        g.status = f"Generating with {g.workflow}..."
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        self._timer = context.window_manager.event_timer_add(0.5, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type != 'TIMER' or self._thread.is_alive():
            return {'PASS_THROUGH'}
        context.window_manager.event_timer_remove(self._timer)
        g = context.scene.insideout_gen
        g.busy = False
        kind, res = IO_OT_gen_texture._result or ("error", "no result")
        if kind == "error":
            g.status = "Failed: " + res
            self.report({'ERROR'}, g.status)
            return {'CANCELLED'}
        for p in res.get("images", []):
            bpy.data.images.load(p, check_existing=True)
        g.status = f"Done: {len(res.get('images', []))} image(s), licence logged in {os.path.basename(res.get('meta', ''))}"
        return {'FINISHED'}


class IO_OT_gen_refresh(bpy.types.Operator):
    """Reload the nb_gen workflow list and licence verdicts"""
    bl_idname = "insideout.gen_refresh"
    bl_label = "Refresh Workflows"

    def execute(self, context):
        _WF_CACHE.clear()
        sys.modules.pop("nb_gen", None)
        for k in [k for k in sys.modules if k.startswith("nb_gen.")]:
            sys.modules.pop(k)
        _loaded_from.pop("nb_gen", None)
        workflow_items()
        return {'FINISHED'}


CLASSES = (IO_GroomRecipe, IO_GenSettings, IO_OT_lookdev_rebuild, IO_OT_lookdev_apply, IO_OT_groom_build,
           IO_OT_texture_pass, IO_OT_gen_texture, IO_OT_gen_refresh)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Object.insideout_groom = bpy.props.PointerProperty(type=IO_GroomRecipe)
    bpy.types.Scene.insideout_gen = bpy.props.PointerProperty(type=IO_GenSettings)


def unregister():
    del bpy.types.Scene.insideout_gen
    del bpy.types.Object.insideout_groom
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
