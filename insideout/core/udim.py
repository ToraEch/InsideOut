# SPDX-License-Identifier: GPL-3.0-or-later
"""UDIM layout for the base mesh (plan: "UVs. UDIM layout fixed per base mesh").

The base mesh's UV islands are kept whole (no new seams) and moved onto tiles by
body region, packed with one scale per tile so texel density is even inside a
tile:

    1001 head: face, ears, eyes, mouth          (8K for close-ups)
    1002 body: torso, arms and legs (one island in the MakeHuman layout)
    1003 hands
    1004 feet

numpy only; the region of an island is the one most of its vertices are skinned to.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

TILES = {"head": 1001, "body": 1002, "hands": 1003, "feet": 1004}
TILE_RES = {"head": 8192, "body": 4096, "hands": 4096, "feet": 4096}
MARGIN = 8 / 4096        # gap between islands and to the tile edge (8 px at 4K)

_REGION = [
    (re.compile(r"^(head|neck|eye|jaw|tongue|teeth|oris|levator|orbicularis|temporalis|risorius)"), "head"),
    (re.compile(r"^(finger|metacarpal|wrist|hand|thumb)"), "hands"),
    (re.compile(r"^(foot|toe)"), "feet"),
]


def bone_region(name: str) -> str:
    for rx, region in _REGION:
        if rx.match(name):
            return region
    return "body"


def islands(face_uv: np.ndarray) -> np.ndarray:
    """Island id per face: faces sharing a UV corner are in one island."""
    n = int(face_uv.max()) + 1
    parent = np.arange(n)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root
    for row in face_uv:
        r0 = find(row[0])
        for k in row[1:]:
            rk = find(k)
            if rk != r0:
                parent[rk] = r0
    roots = np.array([find(r[0]) for r in face_uv])
    _, ids = np.unique(roots, return_inverse=True)
    return ids


def island_regions(faces: np.ndarray, face_uv: np.ndarray, vertex_bone: np.ndarray, bone_names: list[str]):
    """(island id per face, region per island)."""
    ids = islands(face_uv)
    vregion = np.array([bone_region(bone_names[b]) for b in vertex_bone])
    regions = []
    for i in range(ids.max() + 1):
        vs = np.unique(faces[ids == i])
        names, counts = np.unique(vregion[vs], return_counts=True)
        regions.append(str(names[counts.argmax()]))
    return ids, regions


@dataclass
class Packed:
    uv: np.ndarray            # new UV per UV index (same indexing as the input)
    tile_of_island: list[int]
    scale: dict[str, float]   # uniform scale per region (tile units per atlas unit)


def _shelf(sizes: np.ndarray, scale: float, margin: float):
    """Place boxes (w, h) * scale on shelves inside [margin, 1 - margin]^2; None if they do not fit."""
    order = np.argsort(-sizes[:, 1])
    pos = np.zeros((len(sizes), 2))
    x = y = margin
    shelf_h = 0.0
    for i in order:
        w, h = sizes[i] * scale
        if w > 1 - 2 * margin or h > 1 - 2 * margin:
            return None
        if x + w > 1 - margin:
            x, y = margin, y + shelf_h + margin
            shelf_h = 0.0
        if y + h > 1 - margin:
            return None
        pos[i] = (x, y)
        x += w + margin
        shelf_h = max(shelf_h, h)
    return pos


def pack(uv: np.ndarray, face_uv: np.ndarray, island_of_face: np.ndarray, regions: list[str],
         margin: float = MARGIN) -> Packed:
    """Move every island to its region's tile, as large as the tile allows (same scale for
    all islands of a tile, so their relative texel density is kept)."""
    uv = np.asarray(uv, dtype=np.float64)
    out = uv.copy()
    n_isl = len(regions)
    corners = [np.unique(face_uv[island_of_face == i]) for i in range(n_isl)]
    lo = np.array([uv[c].min(0) for c in corners])
    hi = np.array([uv[c].max(0) for c in corners])
    size = hi - lo
    scales = {}
    tile_of = [TILES[r] for r in regions]
    for region, tile in TILES.items():
        members = [i for i in range(n_isl) if regions[i] == region]
        if not members:
            continue
        sz = size[members]
        a, b = 0.01, 1.0 / max(sz.max(), 1e-9)  # binary search the biggest scale that still fits
        best = _shelf(sz, a, margin)
        if best is None:
            raise ValueError(f"{region} islands do not fit one tile")
        for _ in range(40):
            mid = (a + b) / 2
            p = _shelf(sz, mid, margin)
            if p is None:
                b = mid
            else:
                a, best = mid, p
        scales[region] = float(a)
        u0 = (tile - 1001) % 10
        v0 = (tile - 1001) // 10
        for k, i in enumerate(members):
            c = corners[i]
            out[c] = (uv[c] - lo[i]) * a + best[k] + (u0, v0)
    return Packed(out, tile_of, scales)


def layout(faces, uv, face_uv, vertex_bone, bone_names, margin: float = MARGIN):
    """The base mesh's UDIM UVs, per UV index (use with the same face_uv corners)."""
    ids, regions = island_regions(faces, face_uv, vertex_bone, bone_names)
    return pack(uv, face_uv, ids, regions, margin), ids, regions


def tile_of(u: float, v: float) -> int:
    return 1001 + int(np.floor(u)) + 10 * int(np.floor(v))


def texel_density(points, faces, face_uv, uv, res_of_tile: dict[int, int]) -> dict[int, float]:
    """Pixels per metre on each tile (sqrt of texture area over surface area)."""
    out = {}
    tri = []
    for q, t in zip(faces, face_uv):
        tri.append((q[[0, 1, 2]], t[[0, 1, 2]]))
        if len(q) > 3:
            tri.append((q[[0, 2, 3]], t[[0, 2, 3]]))
    acc: dict[int, list[float]] = {}
    for q, t in tri:
        p = points[q]
        a3 = 0.5 * np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]))
        w = uv[t]
        a2 = 0.5 * abs((w[1, 0] - w[0, 0]) * (w[2, 1] - w[0, 1]) - (w[2, 0] - w[0, 0]) * (w[1, 1] - w[0, 1]))
        tile = tile_of(*w.mean(0))
        s = acc.setdefault(tile, [0.0, 0.0])
        s[0] += a2
        s[1] += a3
    for tile, (a2, a3) in acc.items():
        out[tile] = float(np.sqrt(a2 / max(a3, 1e-12)) * res_of_tile.get(tile, 4096))
    return out
