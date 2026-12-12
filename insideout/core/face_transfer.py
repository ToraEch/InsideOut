# SPDX-License-Identifier: GPL-3.0-or-later
"""ICT-FaceKit face shapes on any head, numpy only.

1. ``align``: a similarity from anchors both heads have (eyeball centres, teeth
   centre, nose tip) puts the ICT face on the target head.
2. ``fit_face``: non-rigid ICP (core.nricp) fits ICT's face and head skin onto the
   target's head surface. Inner parts (mouth socket, gums, teeth, eyes) are carried
   along by the skin's displacement field.
3. ``transfer``: every target vertex finds its closest point on the fitted ICT
   surface (skin and mouth socket), and each expression's displacement there,
   rotated and scaled into the target, becomes that vertex's shape-key delta.

Expression names follow ARKit (eyeBlinkLeft ... ; Left is the character's left)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import nricp

DATA = Path(__file__).resolve().parent.parent / "data" / "ict_face.npz"


def arkit_name(ict: str) -> str:
    """ICT 'eyeBlink_L' -> ARKit 'eyeBlinkLeft'."""
    if ict.endswith("_L"):
        return ict[:-2] + "Left"
    if ict.endswith("_R"):
        return ict[:-2] + "Right"
    return ict


class IctFace:
    """The baked ICT-FaceKit light model (tools/bake_ict_face.py), in Anny's frame."""

    def __init__(self, arrays):
        self.a = arrays
        self.neutral = arrays["neutral"]
        self.faces = arrays["faces"]
        self.expression_names = [str(n) for n in arrays["expression_names"]]
        self.expressions = arrays["expressions"]
        self.landmarks = arrays["landmarks"]
        self.parts = {str(n): (int(r[0]), int(r[1]) + 1) for n, r in zip(arrays["part_names"], arrays["part_ranges"])}

    @classmethod
    def load(cls, path=DATA):
        try:
            with np.load(path) as z:
                return cls({k: z[k] for k in z.files})
        except FileNotFoundError:
            raise
        except Exception as e:  # truncated download, wrong file
            raise ValueError(f"{path} is not a baked ICT face: {e}") from e

    def part(self, name) -> slice:
        a, b = self.parts[name]
        return slice(a, b)

    def part_faces(self, *names) -> np.ndarray:
        """Faces whose vertices all lie in the named parts (indices unchanged)."""
        keep = np.zeros(len(self.neutral), bool)
        for n in names:
            keep[self.part(n)] = True
        f = self.faces
        ok = keep[f[:, 0]] & keep[f[:, 1]] & keep[f[:, 2]] & ((f[:, 3] < 0) | keep[np.maximum(f[:, 3], 0)])
        return f[ok]

    def centre(self, name) -> np.ndarray:
        return self.neutral[self.part(name)].mean(0)

    @property
    def nose_tip(self) -> int:
        return int(self.landmarks[30])

    @property
    def skin_count(self) -> int:
        return self.parts["head_neck"][1]


# ---------------------------------------------------------------- the target head


def components(faces: np.ndarray, n: int) -> list[np.ndarray]:
    """Connected components (vertex index arrays), largest first."""
    par = np.arange(n)

    def find(a):
        r = a
        while par[r] != r:
            r = par[r]
        while par[a] != r:
            par[a], a = r, par[a]
        return r

    for f in np.asarray(faces):
        r = find(int(f[0]))
        for x in f[1:]:
            if x >= 0:
                par[find(int(x))] = r
    roots = np.array([find(i) for i in range(n)])
    ids, counts = np.unique(roots, return_counts=True)
    return [np.nonzero(roots == r)[0] for r in ids[np.argsort(-counts, kind="stable")]]


@dataclass
class Head:
    vertices: np.ndarray       # indices of the head-surface vertices in the full mesh
    faces: np.ndarray          # head faces, indexing ``vertices``
    anchors: dict              # eye_l, eye_r, teeth, nose_tip positions
    inner: np.ndarray          # the base mesh's own eye and teeth vertices


def find_head(verts: np.ndarray, faces: np.ndarray, head_faces: np.ndarray) -> Head:
    """The head surface and its anchors on a body like the MakeHuman base: one big
    skin component plus two small eyeballs and a teeth / tongue component.
    ``head_faces``: bool per face, True on the head (e.g. its UDIM tile)."""
    comps = components(faces, len(verts))
    if len(comps) < 3:
        raise ValueError("expected separate eyeball meshes on the base head")
    body, rest = comps[0], comps[1:]
    sizes = sorted(len(c) for c in rest)
    eyes = [c for c in rest if len(c) == sizes[0]][:2]
    if len(eyes) < 2:
        raise ValueError("could not find two eyeballs")
    eyes.sort(key=lambda c: -verts[c, 0].mean())      # character's left (+X) first
    others = [c for c in rest if not any(c is e for e in eyes)]
    eye_l, eye_r = verts[eyes[0]].mean(0), verts[eyes[1]].mean(0)
    inner = np.concatenate(eyes + others)
    on_body = np.zeros(len(verts), bool)
    on_body[body] = True
    f = np.asarray(faces)
    hf = f[np.asarray(head_faces, bool) & on_body[np.maximum(f, 0)].all(1)]
    idx = np.unique(hf[hf >= 0])
    remap = -np.ones(len(verts), np.int64)
    remap[idx] = np.arange(len(idx))
    cf = np.where(hf >= 0, remap[np.maximum(hf, 0)], -1)
    if others:
        teeth = verts[np.concatenate(others)].mean(0)
    else:
        teeth = (eye_l + eye_r) / 2 - np.array([0.0, 0.0, 0.07])
    hv = verts[idx]
    eyez = (eye_l[2] + eye_r[2]) / 2
    cand = np.nonzero((np.abs(hv[:, 0]) < 0.01) & (hv[:, 2] < eyez) & (hv[:, 2] > teeth[2]))[0]
    if not len(cand):
        raise ValueError("could not find the nose tip on this head")
    nose = hv[cand[hv[cand, 1].argmin()]]               # most forward (-Y) point on the midline
    # eyeball size, and how far it reaches forward (-Y): the lids were built around both
    radius = [float(np.linalg.norm(verts[e] - verts[e].mean(0), axis=1).mean()) for e in eyes]
    front = [float(verts[e][:, 1].min()) for e in eyes]
    return Head(idx, cf, dict(eye_l=eye_l, eye_r=eye_r, teeth=teeth, nose_tip=nose,
                              eye_l_radius=radius[0], eye_r_radius=radius[1],
                              eye_l_front=front[0], eye_r_front=front[1]), inner)


# ---------------------------------------------------------------- fitting


@dataclass
class FaceFit:
    similarity: tuple            # (s, R, t) ICT -> target
    points: np.ndarray           # all ICT vertices, fitted into the target head
    residual: float              # median skin distance to the target surface (m)
    part_scale: dict = field(default_factory=dict)   # extra scale on rigid parts (eyeballs)


def carry(old: np.ndarray, new: np.ndarray, query: np.ndarray, k: int = 8) -> np.ndarray:
    """Move ``query`` points with the displacement of their k nearest ``old`` points."""
    disp = new - old
    out = np.empty_like(query)
    for s in range(0, len(query), 1024):
        q = query[s:s + 1024]
        d2 = ((q[:, None, :] - old[None, :, :]) ** 2).sum(2) if len(old) < 4096 else None
        if d2 is None:
            d2 = (q ** 2).sum(1)[:, None] - 2 * q @ old.T + (old ** 2).sum(1)[None, :]
        nn = np.argpartition(d2, min(k, len(old) - 1), axis=1)[:, :k]
        dd = np.sqrt(np.maximum(np.take_along_axis(d2, nn, 1), 0)) + 1e-6
        w = 1 / dd
        w /= w.sum(1, keepdims=True)
        out[s:s + 1024] = q + (w[:, :, None] * disp[nn]).sum(1)
    return out


def align(ict: IctFace, eye_l, eye_r, teeth, nose_tip):
    """Similarity from ICT's eyeball centres, teeth centre and nose tip to the target's."""
    src = np.array([ict.centre("eyeball_l"), ict.centre("eyeball_r"), ict.centre("teeth"),
                    ict.neutral[ict.nose_tip]])
    dst = np.array([eye_l, eye_r, teeth, nose_tip], float)
    return nricp.similarity(src, dst)


def fit_face(ict: IctFace, target: np.ndarray, target_faces: np.ndarray, anchors: dict,
             stiffness=(50.0, 20.0, 8.0, 3.0, 1.0)) -> FaceFit:
    """Fit ICT's skin onto ``target`` (the head surface) and carry the inner parts along.
    ``anchors``: eye_l, eye_r, teeth, nose_tip positions on the target head."""
    sim = align(ict, anchors["eye_l"], anchors["eye_r"], anchors["teeth"], anchors["nose_tip"])
    allp = nricp.apply(*sim, ict.neutral)
    n = ict.skin_count
    skin_faces = ict.part_faces("face", "head_neck")
    res = nricp.fit(allp[:n], skin_faces, target, target_faces,
                    landmarks=[(ict.nose_tip, np.asarray(anchors["nose_tip"], float))], align=False,
                    stiffness=stiffness)
    out = allp.copy()
    out[:n] = res.points
    # inner parts ride along with the skin around them; rigid parts keep their shape
    rest = np.arange(n, len(allp))
    out[rest] = carry(allp[:n], res.points, allp[rest])
    for part in ("eyeball_l", "eyeball_r", "teeth", "gums_tongue"):
        sl = ict.part(part)
        s, r, t = nricp.similarity(allp[sl], out[sl], scale=False)
        out[sl] = nricp.apply(1.0, r, t, allp[sl])
    # eyeballs take the base's eyeball place and size, so they fill the lids the head was built around
    scale = {}
    for side in ("l", "r"):
        rad = anchors.get(f"eye_{side}_radius")
        if not rad:
            continue
        sl = ict.part(f"eyeball_{side}")
        c = out[sl].mean(0)
        own = float(np.linalg.norm(out[sl] - c, axis=1).mean())
        scale[f"eyeball_{side}"] = rad / own
        out[sl] = np.asarray(anchors[f"eye_{side}"], float) + (out[sl] - c) * (rad / own)
        if f"eye_{side}_front" in anchors:      # the cornea where the base eye's front was
            out[sl, 1] += anchors[f"eye_{side}_front"] - out[sl][:, 1].min()
    return FaceFit(sim, out, res.residual, scale)


# ---------------------------------------------------------------- closest points and transfer


def triangles(faces: np.ndarray) -> np.ndarray:
    f = np.asarray(faces)
    t = [f[:, [0, 1, 2]]]
    if f.shape[1] == 4:
        q = f[f[:, 3] >= 0]
        t.append(q[:, [0, 2, 3]])
    return np.concatenate(t)


def _closest_on_triangles(p, a, b, c):
    """Closest point barycentrics of p on triangles (a, b, c), all (m, 3) (Ericson's method)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    v = vb / np.where(np.abs(denom) < 1e-30, 1e-30, denom)
    w = vc / np.where(np.abs(denom) < 1e-30, 1e-30, denom)
    bary = np.stack([1 - v - w, v, w], 1)
    # regions outside the face: fall back to clamping on edges / vertices
    out = (bary < 0).any(1)
    if out.any():
        best = np.full(out.sum(), np.inf)
        bb = np.zeros((out.sum(), 3))
        pa, pb, pc, pp = a[out], b[out], c[out], p[out]
        for (i, j), (x0, x1) in (((0, 1), (pa, pb)), ((1, 2), (pb, pc)), ((0, 2), (pa, pc))):
            e = x1 - x0
            tt = np.clip(((pp - x0) * e).sum(1) / np.maximum((e * e).sum(1), 1e-30), 0, 1)
            q = x0 + tt[:, None] * e
            d = ((pp - q) ** 2).sum(1)
            better = d < best
            best[better] = d[better]
            row = np.zeros((better.sum(), 3))
            row[:, i] = 1 - tt[better]
            row[:, j] = tt[better]
            bb[better] = row
        bary[out] = bb
    return bary


def closest_points(query: np.ndarray, verts: np.ndarray, tris: np.ndarray, candidates: int = 12,
                   query_normals: np.ndarray | None = None, min_dot: float = 0.0, nearest_k: int = 4):
    """(triangle index, barycentrics, distance) of each query point's closest surface point,
    searching the triangles around its nearest vertices. With ``query_normals`` a triangle
    facing the other way (normal dot below ``min_dot``) only wins if nothing else is near:
    where two lips touch, the upper lip must take the upper lip's motion, not the lower's."""
    vt = [[] for _ in range(len(verts))]
    for ti, t in enumerate(tris):
        for v in t:
            vt[v].append(ti)
    nearest_k = min(nearest_k, len(verts))
    tn = None
    if query_normals is not None:
        tn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
        tn /= np.maximum(np.linalg.norm(tn, axis=1, keepdims=True), 1e-12)
    best_t = np.zeros(len(query), np.int64)
    best_b = np.zeros((len(query), 3))
    best_d = np.full(len(query), np.inf)
    p2 = (verts ** 2).sum(1)
    for s in range(0, len(query), 1024):
        q = query[s:s + 1024]
        d2 = (q ** 2).sum(1)[:, None] - 2 * q @ verts.T + p2[None]
        nn = np.argpartition(d2, nearest_k - 1, axis=1)[:, :nearest_k]
        for row in range(len(q)):
            cand = sorted({t for v in nn[row] for t in vt[v]})[:candidates * nearest_k]
            if not cand:
                continue
            tc = tris[cand]
            pp = np.repeat(q[row:row + 1], len(cand), 0)
            bb = _closest_on_triangles(pp, verts[tc[:, 0]], verts[tc[:, 1]], verts[tc[:, 2]])
            pts = (bb[:, :, None] * verts[tc]).sum(1)
            d = np.linalg.norm(pts - q[row], axis=1)
            score = d
            if tn is not None:
                score = d + 1.0 * ((tn[cand] @ query_normals[s + row]) < min_dot)
            k = score.argmin()
            best_t[s + row], best_b[s + row], best_d[s + row] = cand[k], bb[k], d[k]
    return best_t, best_b, best_d


def transfer(ict: IctFace, fit: FaceFit, target: np.ndarray, max_dist: float = 0.01,
             names=None, target_faces: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """ARKit name -> (len(target), 3) displacement for each ICT expression.

    Target vertices farther than ``max_dist`` from the fitted ICT skin or mouth socket
    (the back of the head, the neck) get no motion; there is a soft falloff over the last
    third so nothing tears."""
    surf_faces = ict.part_faces("face", "head_neck", "mouth_socket")
    tris = triangles(surf_faces)
    qn = nricp.vertex_normals(target, target_faces) if target_faces is not None else None
    t, b, d = closest_points(target, fit.points, tris, query_normals=qn,
                             nearest_k=4 if qn is None else 12)
    fall = np.clip((max_dist - d) / (max_dist / 3), 0.0, 1.0)
    s, r, _ = fit.similarity
    corners = tris[t]                              # (n, 3)
    out = {}
    names = ict.expression_names if names is None else names
    for name in names:
        e = ict.expressions[ict.expression_names.index(name)]   # (N, 3) ICT frame deltas
        delta = (b[:, :, None] * e[corners]).sum(1)              # (n, 3)
        out[arkit_name(name)] = (s * delta @ r.T) * fall[:, None]
    return out


def relax_pinches(verts: np.ndarray, faces: np.ndarray, shapes: dict, min_edge: float = 0.0012,
                  iterations: int = 30, region=None) -> dict:
    """Smooth each shape's motion over 'pinch' vertices: ones with an edge shorter than
    ``min_edge`` (the fan of tiny faces at a closed mouth corner, where upper and lower lip
    vertices sit half a millimetre apart but take very different motion and would tear into
    slivers). Their motion becomes the average of their neighbours'; everything else is
    unchanged. ``region``: optional bool mask limiting which vertices may be relaxed."""
    e = nricp.edges_of(faces)
    ln = np.linalg.norm(verts[e[:, 0]] - verts[e[:, 1]], axis=1)
    short = e[ln < min_edge]
    pinch = np.zeros(len(verts), bool)
    pinch[short.ravel()] = True
    if region is not None:
        pinch &= np.asarray(region, bool)
    if not pinch.any():
        return shapes
    # grow by one ring so the fan's outer edge blends too
    ring = np.zeros_like(pinch)
    for a, b in e:
        if pinch[a] or pinch[b]:
            ring[a] = ring[b] = True
    if region is not None:
        ring &= np.asarray(region, bool)
    nb = [[] for _ in range(len(verts))]
    for a, b in e:
        nb[a].append(b)
        nb[b].append(a)
    idx = np.nonzero(ring)[0]
    out = {}
    for name, d in shapes.items():
        d = d.copy()
        for _ in range(iterations):
            d[idx] = np.array([d[nb[i]].mean(0) for i in idx])
        out[name] = d
    return out


def opening_centre(points: np.ndarray, faces: np.ndarray, centre, front=(0.0, -1.0, 0.0)) -> np.ndarray | None:
    """Centre of a hole at the front of a closed-ish shell (the ICT eyeball's pupil opening):
    the mean of its boundary vertices that lie well in front of ``centre``. ``faces``: rows of
    vertex indices into ``points``, -1 padded. None when the front has no hole."""
    f = np.asarray(faces)
    k = f.shape[1]
    edges = []
    for i in range(k):
        a, b = f[:, i], f[:, (i + 1) % k]
        # a padded row closes back to its first vertex
        b = np.where(b < 0, f[:, 0], b)
        ok = (a >= 0) & (b >= 0) & (a != b)
        edges.append(np.sort(np.stack([a[ok], b[ok]], 1), 1))
    e = np.concatenate(edges)
    if not len(e):
        return None
    uniq, count = np.unique(e, axis=0, return_counts=True)
    be = uniq[count == 1]
    if not len(be):
        return None
    p = np.asarray(points, float)
    c = np.asarray(centre, float)
    used = np.unique(f[f >= 0])
    r = np.linalg.norm(p[used] - c, axis=1).mean()
    mid = p[be].mean(1)
    ahead = (mid - c) @ np.asarray(front, float) > 0.5 * r
    if not ahead.any():
        return None
    # edge midpoints weighted by length: uneven vertex spacing round the hole does not pull it
    w = np.linalg.norm(p[be[ahead, 0]] - p[be[ahead, 1]], axis=1)
    if w.sum() < 0.1 * r:                 # unwelded seams and poles are not an opening
        return None
    return (mid[ahead] * w[:, None]).sum(0) / w.sum()


def _triangles(faces: np.ndarray) -> np.ndarray:
    f = np.asarray(faces)
    if f.shape[1] == 3:
        return f
    quads = f[:, 3] >= 0
    return np.concatenate([f[:, [0, 1, 2]], f[quads][:, [0, 2, 3]]])


def eye_showing(verts: np.ndarray, faces: np.ndarray, centre, radius: float, n: int = 41,
                inner: float = 0.8) -> np.ndarray:
    """Points of the eyeball's front (seen from -Y, within ``inner`` of its radius) that no
    skin face covers: what a camera in front sees of the eye. (k, 3)."""
    c = np.asarray(centre, float)
    r = float(radius)
    xs = np.linspace(-r, r, n)
    X, Z = np.meshgrid(xs, xs)
    m = X ** 2 + Z ** 2 < (inner * r) ** 2
    front = c[1] - np.sqrt(np.maximum(r * r - X[m] ** 2 - Z[m] ** 2, 0))
    pts = np.stack([c[0] + X[m], front, c[2] + Z[m]], 1)
    P = np.asarray(verts, float)[_triangles(faces)]
    P = P[(np.abs(P.mean(1) - c) < 2.5 * r).all(1)]
    if not len(P):
        return pts
    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    d = np.array([0.0, 1.0, 0.0])
    pv = np.cross(d, e2)
    det = (e1 * pv).sum(1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    shown = np.ones(len(pts), bool)
    for i, p in enumerate(pts):
        o = np.array([p[0], c[1] - 0.1, p[2]])
        tv = o - P[:, 0]
        u = (tv * pv).sum(1) * inv
        q = np.cross(tv, e1)
        w = (q @ d) * inv
        t = (q * e2).sum(1) * inv
        shown[i] = not (ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 0) & (o[1] + t < p[1] - 1e-4)).any()
    return pts[shown]


def close_lids(verts: np.ndarray, faces: np.ndarray, shapes: dict, anchors: dict, iterations: int = 20,
               sigma: float = 0.0025, step: float = 0.5) -> dict:
    """Make each eyeBlink shape close its eye fully. A transferred blink can leave the eye
    showing at the inner corner, where the base's lids and ICT's differ. Where the eye still
    shows, the lid skin just above and below the gap is drawn together onto it (in Z, the
    closing direction, weighted by distance to the gap) until no point of the eye shows."""
    out = dict(shapes)
    v0 = np.asarray(verts, float)
    for name in [k for k in shapes if k.startswith("eyeBlink")]:
        side = "eye_l" if name.endswith("Left") else "eye_r"
        if side not in anchors:
            continue
        c, r = np.asarray(anchors[side], float), float(anchors.get(f"{side}_radius", 0.012))
        d = np.array(shapes[name], float)
        rel = v0 - c
        lid = ((np.linalg.norm(rel, axis=1) - r < 0.008) & (rel[:, 1] < 0.2 * r)
               & (np.abs(rel[:, 0]) < 1.6 * r) & (np.abs(rel[:, 2]) < 1.3 * r))
        li = np.nonzero(lid)[0]
        if not len(li):
            continue
        for _ in range(iterations):
            gap = eye_showing(v0 + d, faces, c, r)
            if not len(gap):
                break
            p = (v0 + d)[li]
            dxz = np.sqrt(((p[:, None, [0, 2]] - gap[None, :, [0, 2]]) ** 2).sum(-1))
            nn = dxz.argmin(1)
            w = np.exp(-(dxz.min(1) / sigma) ** 2)
            d[li, 2] += step * w * (gap[nn, 2] - p[:, 2])
        out[name] = d
    return out


def pupil_opening(points: np.ndarray, faces: np.ndarray, centre, radius: float, n: int = 61,
                  span: float = 0.5) -> np.ndarray | None:
    """Centre of a pupil opening seen from the front (-Y). Rays along +Y over the middle of
    the eye (``span`` of ``radius`` either side of ``centre``) count the surfaces they
    cross: through the ICT eyeball's iris shell a ray crosses six (cornea, the thick iris
    wall, the back), through the pupil two fewer. The opening is where the count drops;
    the clear cornea in front of it is no obstacle. Needs no boundary edges and no
    spherical eye. None when every ray crosses the same."""
    c = np.asarray(centre, float)
    r = float(radius)
    xs = np.linspace(-span * r, span * r, n)
    X, Z = np.meshgrid(xs, xs)
    X, Z = X.ravel(), Z.ravel()
    P = np.asarray(points, float)[_triangles(faces)]
    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    d = np.array([0.0, 1.0, 0.0])
    pv = np.cross(d, e2)
    det = (e1 * pv).sum(1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    y0 = c[1] - 4 * r
    count = np.zeros(len(X), int)
    for i in range(len(X)):
        o = np.array([c[0] + X[i], y0, c[2] + Z[i]])
        tv = o - P[:, 0]
        u = (tv * pv).sum(1) * inv
        q = np.cross(tv, e1)
        w = (q @ d) * inv
        t = (q * e2).sum(1) * inv
        count[i] = int((ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 0)).sum())
    mode = np.bincount(count).argmax()
    hole = count <= mode - 2
    if hole.sum() < 3 or hole.mean() > 0.3:
        return None
    return np.array([c[0] + X[hole].mean(), c[1] - r, c[2] + Z[hole].mean()])
