# SPDX-License-Identifier: GPL-3.0-or-later
"""Where does painted detail go missing between the views and the texture?

Run inside Blender on a file with a view-painted character:

    blender -b char.blend --factory-startup --python tools/diagnose_bake.py -- \\
        --rig HeroA --folder <...>/viewpaint/HeroA_1001_s7 --out <dir> [--res 2048]

For every stage of core.viewpaint.bake_tile it prints the fine-detail strength (std of
luminance minus a small blur, on face texels the front view sees head-on) and the mean
colour, and saves a face crop PNG per stage. Nothing is written to the .blend."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(argv):
    import bpy

    import insideout
    if not hasattr(bpy.types.Object, "insideout"):
        insideout.register()
    from insideout.core import viewpaint as vp
    from insideout.wrap import viewpaint as wvp

    ap = argparse.ArgumentParser()
    ap.add_argument("--rig", required=True)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=2048)
    ap.add_argument("--tile", type=int, default=1001)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rig = bpy.data.objects[a.rig]
    names = [n for n in vp.DEFAULT_VIEWS if os.path.exists(os.path.join(a.folder, f"painted_{n}.png"))]
    size = wvp._load_png(os.path.join(a.folder, f"painted_{names[0]}.png")).shape[0]
    job = wvp.Job(rig, a.tile, names, size, a.folder)
    painted = job.painted()
    tx = vp.texels(job.points, job.tris, job.corner, job.uv, a.tile, a.res)
    m = tx.mask
    front = next(g for g, _ in painted if g.view.name == "front")
    to_cam = front.view.position - tx.pos
    to_cam /= np.linalg.norm(to_cam, axis=-1, keepdims=True)
    facing = (tx.nrm * to_cam).sum(-1)
    face = m & (facing > 0.9)
    ys, xs = np.nonzero(face)
    crop = (slice(max(ys.min() - 20, 0), ys.max() + 20), slice(max(xs.min() - 20, 0), xs.max() + 20))
    lumw = np.array([0.2126, 0.7152, 0.0722])

    def fine(img, region, r=3):
        lum = img[..., :3] @ lumw
        low = vp._blur(lum[..., None], region, r)[..., 0]
        hp = (lum - low)[region]
        return float(np.std(hp) / max(np.mean(lum[region]), 1e-6))

    report = {}

    def stage(name, img, region=face):
        seen = region & (img[..., :3].sum(-1) > 0)       # unseen texels would count as edges
        report[name] = dict(fine_rel=round(fine(img, seen), 5),
                            mean=np.round(img[..., :3][region].mean(0), 4).tolist())
        c = np.clip(img[crop][..., :3] / max(np.percentile(img[crop][..., :3][face[crop]], 99), 1e-6), 0, 1)
        wvp._save_png(c, os.path.join(a.out, f"stage_{len(report):02d}_{name}.png"))
        print("STAGE", name, json.dumps(report[name]))

    for g, img in painted:
        if g.view.name == "front":
            report["view_front_painted"] = dict(fine_rel=round(fine(img, g.mask), 5))
            dl = vp.delight_view(img, g)
            report["view_front_delit"] = dict(fine_rel=round(fine(dl, g.mask), 5))
            print("VIEW", json.dumps({k: report[k] for k in ("view_front_painted", "view_front_delit")}))
    delit = [(g, vp.delight_view(img, g)) for g, img in painted]
    only_front = [(g, img) for g, img in delit if g.view.name == "front"]
    col, wt = vp.project(tx, only_front, match=False)
    stage("project_front_only", col)
    col, wt = vp.project(tx, delit, match=False)
    stage("project_all_nomatch", col)
    col, wt = vp.project(tx, delit)
    stage("project_all", col)
    filled = vp.fill(col, wt > 0, m)
    stage("filled", filled)
    pad = filled.sum(-1) > 0
    conf = vp.confidence(tx, delit)
    det = vp.to_detail(filled, pad, None, ref_region=(conf > 0.9) & (wt > 0))
    stage("to_detail", det)
    stage("final", 1.0 + (det - 1.0) * conf[..., None])
    b = vp.bake_tile(job.points, job.tris, job.corner, job.uv, a.tile, a.res, painted)
    stage("bake_tile", b.detail)
    report["confidence_on_face"] = round(float(conf[face].mean()), 4)
    with open(os.path.join(a.out, "diagnose_bake.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("INSIDEOUT", json.dumps(report))


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    main(argv)
