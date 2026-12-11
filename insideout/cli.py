# SPDX-License-Identifier: GPL-3.0-or-later
"""Headless entry points (run through ``tools/io_headless.py``).

    blender -b char.blend --python tools/io_headless.py -- rebuild-lookdev --rig HeroA --out out.blend
    blender -b --python tools/io_headless.py -- new-character --name Test --preset body.json --out test.blend
    blender -b char.blend --python tools/io_headless.py -- publish --rig HeroA --out //usd --note "new brows"
    blender -b --python tools/io_headless.py -- paint-views --new HeroA --dir C:/work/vp --seed 7 --out vp.blend
    blender -b vp.blend --python tools/io_headless.py -- turntable --rig HeroA --dir C:/work/tt --frames 12
"""

import argparse
import json
import sys
import time

import bpy


def _rebuild(args):
    from .wrap import film
    rig = bpy.data.objects.get(args.rig)
    if rig is None:
        raise SystemExit(f"no object named {args.rig!r}")
    # same as the original build: link the character's collection if it is not in the scene
    coll = bpy.data.collections.get(args.rig)
    if coll is not None and coll.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(coll)
    recipe = rig.insideout_groom
    if args.recipe:
        try:
            with open(args.recipe, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object")
            for k, v in data.items():
                if k == "parts":
                    v = {p.upper() for p in v}
                if not hasattr(recipe, k) or k.startswith("_"):
                    raise ValueError(f"unknown field {k!r}")
                setattr(recipe, k, v)
        except (OSError, ValueError, TypeError, AttributeError) as e:
            raise SystemExit(f"bad groom recipe {args.recipe}: {e}") from None
    t = time.perf_counter()
    rep = film.rebuild_lookdev(rig, recipe, groom=not args.no_groom)
    rep["seconds"] = round(time.perf_counter() - t, 2)
    print("INSIDEOUT", json.dumps(rep, default=str))
    if args.out:
        bpy.ops.wm.save_as_mainfile(filepath=args.out, compress=True, relative_remap=True)
    return rep


def _new(args):
    from .base import builder
    from .core import presets
    from .ui.ops import _set_values
    rig = builder.create_character(bpy.context, args.name)
    if args.preset:
        try:
            values = presets.load(args.preset)
        except (OSError, ValueError) as e:
            raise SystemExit(f"bad body preset {args.preset}: {e}") from None
        _set_values(rig, values)
    c = rig.insideout
    rep = {"name": rig.name, "height_cm": round(c.height_cm, 1), "mass_kg": round(c.mass_kg, 1)}
    print("INSIDEOUT", json.dumps(rep))
    if args.out:
        bpy.ops.wm.save_as_mainfile(filepath=args.out)
    return rep


def _publish(args):
    from .wrap import package
    rig = bpy.data.objects.get(args.rig)
    if rig is None:
        raise SystemExit(f"no object named {args.rig!r}")
    try:
        pub = package.publish(rig, args.out, args.note, allow_breaking=not args.strict)
    except (ValueError, OSError) as e:
        raise SystemExit(f"publish failed: {e}") from None
    rep = {"version": pub.version, "path": str(pub.path), "breaking": pub.breaking}
    print("INSIDEOUT", json.dumps(rep))
    return rep


def _rig_or_new(args):
    from .base import builder
    if getattr(args, "new", ""):
        return builder.create_character(bpy.context, args.new)
    rig = bpy.data.objects.get(args.rig)
    if rig is None:
        raise SystemExit(f"no object named {args.rig!r}")
    return rig


def _paint_views(args):
    from .wrap import film, textures
    from .wrap import viewpaint as wvp
    rig = _rig_or_new(args)
    bpy.context.view_layer.objects.active = rig
    sc = bpy.context.scene
    g, s = sc.insideout_gen, sc.insideout_viewpaint
    textures.build(rig)
    film.workflow_items()
    try:
        g.workflow = args.workflow
    except TypeError:
        raise SystemExit(f"workflow {args.workflow!r} is not available (is nb_gen reachable?)") from None
    g.out_dir, g.seed, g.size = args.dir, args.seed, str(args.size)
    g.prompt, g.negative = args.prompt, args.negative
    g.for_shipping = not args.concept
    s.tile, s.views, s.resolution, s.keep_tone = str(args.tile), str(args.views), str(args.res), args.keep_tone
    t = time.perf_counter()
    if args.bake_only:
        res = bpy.ops.insideout.viewpaint_bake()
    else:
        res = bpy.ops.insideout.viewpaint(blocking=True)
    rep = {"result": sorted(res), "status": s.status, "seconds": round(time.perf_counter() - t, 1),
           "folder": wvp.job_folder(g, rig, s.tile, g.seed)}
    print("INSIDEOUT", json.dumps(rep))
    if 'FINISHED' not in res:
        raise SystemExit(s.status or "view painting failed")
    if args.out:
        bpy.ops.wm.save_as_mainfile(filepath=args.out)
    return rep


def _turntable(args):
    from .wrap import turntable
    rig = _rig_or_new(args)
    paths = turntable.render(rig, args.dir, frames=args.frames, size=args.size, samples=args.samples,
                             region=args.region, lights=args.lights)
    rep = {"frames": len(paths), "dir": args.dir}
    print("INSIDEOUT", json.dumps(rep))
    return rep


def main(argv=None):
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="insideout")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rebuild-lookdev", help="rebuild a CC4 character's whole lookdev")
    r.add_argument("--rig", required=True)
    r.add_argument("--out", default="")
    r.add_argument("--recipe", default="", help="JSON groom recipe (cards, brows, per_cm, boost, parts...)")
    r.add_argument("--no-groom", action="store_true")
    r.set_defaults(fn=_rebuild)
    n = sub.add_parser("new-character", help="create a character on the base body")
    n.add_argument("--name", default="Character")
    n.add_argument("--preset", default="")
    n.add_argument("--out", default="")
    n.set_defaults(fn=_new)
    p = sub.add_parser("publish", help="publish a character as a new version of its USD package")
    p.add_argument("--rig", required=True)
    p.add_argument("--out", required=True, help="packages folder; the character gets <out>/<Name>/")
    p.add_argument("--note", default="", help="what changed in this version")
    p.add_argument("--strict", action="store_true", help="refuse a version that would break animation")
    p.set_defaults(fn=_publish)
    v = sub.add_parser("paint-views", help="AI-paint a UDIM tile from orbit views and bake it into the texture stack")
    v.add_argument("--rig", default="")
    v.add_argument("--new", default="", help="create a character with this name first")
    v.add_argument("--dir", required=True, help="output folder (guides, painted views, EXRs)")
    v.add_argument("--tile", type=int, default=1001)
    v.add_argument("--views", choices=("3", "5", "8"), default="5")
    v.add_argument("--size", type=int, choices=(1024, 1536, 2048), default=1024)
    v.add_argument("--res", type=int, choices=(1024, 2048, 4096), default=2048)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--workflow", default="sdxl_union_ipadapter")
    v.add_argument("--prompt", default="")
    v.add_argument("--negative", default="")
    v.add_argument("--keep-tone", action="store_true")
    v.add_argument("--concept", action="store_true", help="allow research-licence models (not for shipping)")
    v.add_argument("--bake-only", action="store_true", help="bake already painted views from --dir")
    v.add_argument("--out", default="", help="save the .blend here")
    v.set_defaults(fn=_paint_views)
    t = sub.add_parser("turntable", help="render a lit close-up turntable of a body region")
    t.add_argument("--rig", default="")
    t.add_argument("--new", default="")
    t.add_argument("--dir", required=True)
    t.add_argument("--frames", type=int, default=12)
    t.add_argument("--size", type=int, default=1080)
    t.add_argument("--samples", type=int, default=128)
    t.add_argument("--region", default="head", choices=("head", "hands", "body"))
    t.add_argument("--lights", default="studio", choices=("studio", "key", "back"))
    t.set_defaults(fn=_turntable)
    args = ap.parse_args(argv)
    return args.fn(args)
