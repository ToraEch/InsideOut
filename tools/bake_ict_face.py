# SPDX-License-Identifier: GPL-3.0-or-later
"""Bake ICT-FaceKit (light, MIT) into a numpy file the add-on reads.

    git clone --depth 1 https://github.com/USC-ICT/ICT-FaceKit
    python tools/bake_ict_face.py ICT-FaceKit --out insideout/data/ict_face.npz

Writes, in Anny's frame (Z up, -Y front, metres; ICT is Y up, +Z front, cm):
the neutral mesh (quads and triangles as a padded face array), its UVs, the
ARKit-named expression deltas, the first identity modes, the 68 iBUG landmark
vertices and the vertex / face ranges of each part (face, mouth socket, teeth,
eyeballs, eyelashes...)."""
import argparse
import json
import os

import numpy as np

ICT_COMMIT_NOTE = "ICT-FaceKit light, MIT licence, (c) 2020 USC Institute for Creative Technologies"
# README tables: name -> (first vertex, last vertex) inclusive
PARTS = {
    "face": (0, 9408), "head_neck": (9409, 11247), "mouth_socket": (11248, 13293),
    "eye_socket_l": (13294, 13677), "eye_socket_r": (13678, 14061), "gums_tongue": (14062, 17038),
    "teeth": (17039, 21450), "eyeball_l": (21451, 23020), "eyeball_r": (23021, 24590),
    "lacrimal_l": (24591, 24794), "lacrimal_r": (24795, 24998), "eye_blend_l": (24999, 25022),
    "eye_blend_r": (25023, 25046), "eye_occlusion_l": (25047, 25198), "eye_occlusion_r": (25199, 25350),
    "eyelashes_l": (25351, 26034), "eyelashes_r": (26035, 26718),
}
N_IDENTITY = 40  # of 100; the rest add little and cost space


def to_anny(v):
    """ICT cm, Y up, +Z front -> metres, Z up, -Y front (character's left stays +X)."""
    v = np.asarray(v, float) / 100.0
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)


def read_obj(path, faces=False):
    vs, vts, fs, fts = [], [], [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                vs.append(line.split()[1:4])
            elif faces and line.startswith("vt "):
                vts.append(line.split()[1:3])
            elif faces and line.startswith("f "):
                parts = [p.split("/") for p in line.split()[1:]]
                fs.append([int(p[0]) - 1 for p in parts])
                fts.append([int(p[1]) - 1 if len(p) > 1 and p[1] else -1 for p in parts])
    v = np.array(vs, float)
    if not faces:
        return v
    return v, np.array(vts, float), fs, fts


def pad(rows):
    out = np.full((len(rows), 4), -1, np.int32)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def bake(src, out):
    d = os.path.join(src, "FaceXModel")
    with open(os.path.join(d, "vertex_indices.json")) as f:
        meta = json.load(f)
    v0, vt, fs, fts = read_obj(os.path.join(d, "generic_neutral_mesh.obj"), faces=True)
    neutral = to_anny(v0)
    names = list(meta["expressions"])
    expr = np.stack([to_anny(read_obj(os.path.join(d, n + ".obj"))) - neutral for n in names]).astype(np.float32)
    ident = np.stack([to_anny(read_obj(os.path.join(d, f"identity{i:03d}.obj"))) - neutral
                      for i in range(N_IDENTITY)]).astype(np.float32)
    np.savez_compressed(
        out, neutral=neutral.astype(np.float64), faces=pad(fs), face_uv=pad(fts), uv=vt.astype(np.float32),
        expression_names=np.array(names), expressions=expr, identity=ident,
        landmarks=np.array(meta["idx_to_landmark_verts"], np.int32),
        part_names=np.array(list(PARTS)), part_ranges=np.array(list(PARTS.values()), np.int32),
        note=np.array(ICT_COMMIT_NOTE))
    return dict(vertices=len(neutral), faces=len(fs), expressions=len(names), identity=N_IDENTITY,
                size_mb=round(os.path.getsize(out) / 1e6, 1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="ICT-FaceKit checkout")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "insideout", "data", "ict_face.npz"))
    a = ap.parse_args(argv)
    print(json.dumps(bake(a.src, a.out)))


if __name__ == "__main__":
    main()
