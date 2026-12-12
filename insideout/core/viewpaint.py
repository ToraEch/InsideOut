# SPDX-License-Identifier: GPL-3.0-or-later
"""AI view painting, the numpy half (plan: "AI view painting").

1. ``guides``: render depth, normal and seam-line guides of the mesh from a few views
   (front, three-quarter, profile, back) for the image model's ControlNet.
2. The model paints each view (nb_gen, SDXL route; done elsewhere).
3. ``project``: put the painted views back on the UDIM tiles, blending each texel by
   how squarely each view faces it, only where the view really sees it (depth test).
4. ``fill``: inpaint the texels no view saw, in UV space, inside the islands.
5. ``delight``: remove low-frequency shading the model painted in.

Everything is plain numpy so it runs and is tested without Blender or a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------- cameras


@dataclass
class View:
    name: str
    world_to_cam: np.ndarray   # (4, 4); camera looks down -Z, +Y up (Blender convention)
    focal: float               # focal length in units of the image half-height (2 = ~53 deg vertical FOV)
    size: tuple[int, int]      # (width, height) in pixels

    def project(self, p: np.ndarray):
        """World points -> (pixel x, pixel y, depth along the view)."""
        h = np.c_[p, np.ones(len(p))] @ self.world_to_cam.T
        z = -h[:, 2]
        w, hh = self.size
        s = 0.5 * hh * self.focal
        x = w * 0.5 + s * h[:, 0] / np.maximum(z, 1e-9)
        y = hh * 0.5 - s * h[:, 1] / np.maximum(z, 1e-9)
        return x, y, z

    @property
    def position(self) -> np.ndarray:
        return np.linalg.inv(self.world_to_cam)[:3, 3]


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    eye, target, up = (np.asarray(a, float) for a in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = r, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


# yaw in degrees around the vertical axis; the base body faces -Y
VIEW_YAWS = {"front": 0.0, "three_quarter_l": 45.0, "profile_l": 90.0, "back": 180.0,
             "three_quarter_r": -45.0, "profile_r": -90.0, "top": 0.0, "under": 0.0}
VIEW_PITCH = {"top": 75.0, "under": -45.0}  # degrees above the horizon
DEFAULT_VIEWS = ("front", "three_quarter_l", "profile_l", "back", "three_quarter_r", "profile_r", "top", "under")


def orbit_views(center, radius, names=DEFAULT_VIEWS, size=(1024, 1024), focal=2.4, height=0.0) -> list[View]:
    """Cameras on a circle around ``center``, looking at it (character's left is +X)."""
    out = []
    c = np.asarray(center, float)
    for n in names:
        a = np.radians(VIEW_YAWS[n])
        e = np.radians(VIEW_PITCH.get(n, 0.0))
        # yaw 0 looks from the front (-Y side); positive yaw swings to the character's left (+X)
        eye = c + radius * np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]) + np.array([0, 0, height])
        up = (0.0, 1.0, 0.0) if abs(e) > np.radians(60) else (0.0, 0.0, 1.0)
        out.append(View(n, look_at(eye, c, up), focal, size))
    return out


# ---------------------------------------------------------------- rasterising


def triangulate(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quads (or tris) -> triangles and the face each came from."""
    faces = np.asarray(faces)
    if faces.shape[1] == 3:
        return faces, np.arange(len(faces))
    t = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
    src = np.concatenate([np.arange(len(faces))] * 2)
    return t, src


def _raster(xy: np.ndarray, z: np.ndarray, tris: np.ndarray, w: int, h: int):
    """Z-buffer rasteriser. xy: (N, 2) pixel coords of vertices, z: (N,) depth.
    Returns (triangle id per pixel or -1, barycentrics (h, w, 3), depth)."""
    tid = np.full((h, w), -1, np.int64)
    bary = np.zeros((h, w, 3))
    depth = np.full((h, w), np.inf)
    for t, (a, b, c) in enumerate(tris):
        if not (np.isfinite(z[[a, b, c]]).all() and (z[[a, b, c]] > 0).all()):
            continue
        p = xy[[a, b, c]]
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w - 1), min(y1, h - 1)
        if x0 > x1 or y0 > y1:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
        if abs(d) < 1e-12:
            continue
        l0 = ((p[1, 1] - p[2, 1]) * (gx - p[2, 0]) + (p[2, 0] - p[1, 0]) * (gy - p[2, 1])) / d
        l1 = ((p[2, 1] - p[0, 1]) * (gx - p[2, 0]) + (p[0, 0] - p[2, 0]) * (gy - p[2, 1])) / d
        l2 = 1 - l0 - l1
        inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
        if not inside.any():
            continue
        zz = l0 * z[a] + l1 * z[b] + l2 * z[c]
        sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        closer = inside & (zz < depth[sl])
        depth[sl][closer] = zz[closer]
        tid[sl][closer] = t
        bary[sl][closer] = np.stack([l0, l1, l2], -1)[closer]
    return tid, bary, depth


def vertex_normals(points, tris) -> np.ndarray:
    n = np.zeros_like(points, dtype=float)
    fn = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


@dataclass
class Guides:
    view: View
    tri: np.ndarray        # (h, w) triangle id or -1
    bary: np.ndarray       # (h, w, 3)
    depth: np.ndarray      # (h, w) metres along the view, inf where empty
    depth_img: np.ndarray  # (h, w) 0..1, near = white (ControlNet depth convention)
    normal_img: np.ndarray  # (h, w, 3) 0..1, camera space (ControlNet normal convention)
    lines_img: np.ndarray  # (h, w) 0..1, UV seams and silhouette

    @property
    def mask(self):
        return self.tri >= 0


def guides(points, faces, face_uv_tris_seam: np.ndarray | None, view: View) -> Guides:
    """Depth, normal and line guides of the mesh seen from ``view``.
    ``face_uv_tris_seam``: (T,) bool per triangle edge-set marking UV seam triangles (optional)."""
    tris, _ = triangulate(faces)
    x, y, z = view.project(points)
    w, h = view.size
    tid, bary, depth = _raster(np.c_[x, y], z, tris, w, h)
    mask = tid >= 0
    dimg = np.zeros((h, w))
    if mask.any():
        near, far = depth[mask].min(), depth[mask].max()
        dimg[mask] = 1.0 - (depth[mask] - near) / max(far - near, 1e-9) * 0.8
    vn = vertex_normals(points, tris)
    nrm = np.zeros((h, w, 3))
    ii = tid[mask]
    nw = (bary[mask][:, :, None] * vn[tris[ii]]).sum(1)
    nc = nw @ view.world_to_cam[:3, :3].T
    nc /= np.maximum(np.linalg.norm(nc, axis=1, keepdims=True), 1e-12)
    nimg = np.zeros((h, w, 3))
    nimg[mask] = nc * 0.5 + 0.5
    nimg[~mask] = (0.5, 0.5, 1.0)
    del nrm
    lines = np.zeros((h, w))
    edge = mask ^ np.roll(mask, 1, 0) | mask ^ np.roll(mask, 1, 1)
    lines[edge] = 1.0
    if face_uv_tris_seam is not None:
        seam_px = mask & face_uv_tris_seam[np.where(mask, tid, 0)]
        lines[seam_px] = np.maximum(lines[seam_px], 0.6)
    return Guides(view, tid, bary, depth, dimg, nimg, lines)


# ---------------------------------------------------------------- texel data


@dataclass
class Texels:
    tile: int
    res: int
    tri: np.ndarray        # (res, res) triangle id or -1 (row 0 = v 1.0, image convention)
    pos: np.ndarray        # (res, res, 3) world position
    nrm: np.ndarray        # (res, res, 3) unit normal

    @property
    def mask(self):
        return self.tri >= 0


def texels(points, faces, face_uv: np.ndarray, uv: np.ndarray, tile: int, res: int) -> Texels:
    """Rasterise the mesh in UV space for one UDIM tile: 3D position and normal per texel."""
    tris, src = triangulate(faces)
    tuv, _ = triangulate(face_uv)
    u0, v0 = (tile - 1001) % 10, (tile - 1001) // 10
    # every UV corner becomes its own vertex for the raster
    corner_uv = uv[tuv.ravel()]
    xy = np.c_[(corner_uv[:, 0] - u0) * res, (1.0 - (corner_uv[:, 1] - v0)) * res]
    ctris = np.arange(len(tuv) * 3).reshape(-1, 3)
    keep = ((uv[tuv].mean(1) >= (u0, v0)) & (uv[tuv].mean(1) < (u0 + 1, v0 + 1))).all(1)
    ctris_k = ctris[keep]
    tid_k, bary, _ = _raster(xy, np.ones(len(xy)), ctris_k, res, res)
    tid = np.where(tid_k >= 0, np.nonzero(keep)[0][np.maximum(tid_k, 0)], -1)
    vn = vertex_normals(points, tris)
    mask = tid >= 0
    pos = np.zeros((res, res, 3))
    nrm = np.zeros((res, res, 3))
    t = tid[mask]
    b = bary[mask]
    pos[mask] = (b[:, :, None] * points[tris[t]]).sum(1)
    n = (b[:, :, None] * vn[tris[t]]).sum(1)
    nrm[mask] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return Texels(tile, res, tid, pos, nrm)


# ---------------------------------------------------------------- projecting back


def _sample(img: np.ndarray, x, y):
    """Bilinear sample of (h, w, c) at pixel coords (pixel centres at +0.5)."""
    h, w = img.shape[:2]
    x = np.clip(x - 0.5, 0, w - 1.001)
    y = np.clip(y - 0.5, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    a = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    b = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return a * (1 - fy) + b * fy


def project(tx: Texels, painted: list[tuple[Guides, np.ndarray]], power: float = 8.0, depth_tol: float = 0.004,
            grazing: float = 0.15, match: bool = True):
    """Blend painted views onto the tile's texels.

    Each view contributes where it sees the texel (its depth buffer agrees within
    ``depth_tol`` metres) with weight (n . to_camera)^power, ignoring grazing angles. A high
    power lets the view that looks straight at a texel win, so features painted slightly
    differently in each view do not average into a blur. With ``match`` every view's colour
    is first scaled to agree with the first view where both see the same texels, which
    hides exposure and white-balance differences between generations.
    Returns (colour (res, res, c), weight (res, res)) - weight 0 where no view saw it."""
    m = tx.mask
    p = tx.pos[m]
    n = tx.nrm[m]
    c = painted[0][1].shape[2] if painted else 3
    cols, wts = [], []
    for g, img in painted:
        v = g.view
        x, y, z = v.project(p)
        w, h = v.size
        inb = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0)
        xi = np.clip(x.astype(int), 0, w - 1)
        yi = np.clip(y.astype(int), 0, h - 1)
        vis = inb & (z <= g.depth[yi, xi] + depth_tol) & g.mask[yi, xi]
        to_cam = v.position - p
        to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True)
        facing = (n * to_cam).sum(1)
        wt = np.where(vis & (facing > grazing), np.clip(facing, 0, 1) ** power, 0.0)
        col = np.zeros((len(p), c))
        if wt.any():
            col[wt > 0] = _sample(img.astype(float), x[wt > 0], y[wt > 0])
        cols.append(col)
        wts.append(wt)
    if match and len(cols) > 1:
        # chain the gains outward from the first view through whichever views overlap most
        done = {0}
        gains = {0: np.ones(c)}
        while len(done) < len(cols):
            best = None
            for i in range(len(cols)):
                if i in done:
                    continue
                for j in done:
                    both = (wts[i] > 0) & (wts[j] > 0)
                    if both.sum() >= 16 and (best is None or both.sum() > best[2]):
                        best = (i, j, both.sum(), both)
            if best is None:
                for i in range(len(cols)):
                    if i not in done:
                        gains[i] = np.ones(c)
                        done.add(i)
                break
            i, j, _, both = best
            ref = np.median(cols[j][both] * gains[j], 0)
            own = np.median(cols[i][both], 0)
            gains[i] = np.clip(ref / np.maximum(own, 1e-4), 0.5, 2.0)
            done.add(i)
        cols = [col * gains[i] for i, col in enumerate(cols)]
    acc = np.zeros((m.sum(), c))
    wsum = np.zeros(m.sum())
    for col, wt in zip(cols, wts):
        acc += col * wt[:, None]
        wsum += wt
    out = np.zeros((tx.res, tx.res, c))
    weight = np.zeros((tx.res, tx.res))
    got = wsum > 0
    tmp = np.zeros((m.sum(), c))
    tmp[got] = acc[got] / wsum[got, None]
    out[m] = tmp
    weight[m] = wsum
    return out, weight


def confidence(tx: Texels, painted: list[tuple[Guides, np.ndarray]], lo: float = 0.45, hi: float = 0.75,
               depth_tol: float = 0.004, neck: float = 0.06, soften: int = 6) -> np.ndarray:
    """How much to trust the painting per texel, 0..1: the best view must look at the
    texel within about 45 degrees (``hi`` = cos 41) to count fully; nearer grazing it fades
    out, so profile views are never stretched round the back of the head. It also fades over
    ``neck`` metres above the lowest point of the tile, so the painting meets the unpainted
    body below without a line. Texels the painting does not cover fall back to the
    procedural skin (detail 1)."""
    m = tx.mask
    p = tx.pos[m]
    n = tx.nrm[m]
    best = np.zeros(len(p))
    for g, _img in painted:
        v = g.view
        x, y, z = v.project(p)
        w, h = v.size
        inb = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0)
        xi = np.clip(x.astype(int), 0, w - 1)
        yi = np.clip(y.astype(int), 0, h - 1)
        vis = inb & (z <= g.depth[yi, xi] + depth_tol) & g.mask[yi, xi]
        to_cam = v.position - p
        to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True)
        best = np.maximum(best, np.where(vis, (n * to_cam).sum(1), 0.0))
    t = np.clip((best - lo) / max(hi - lo, 1e-6), 0, 1)
    if neck > 0 and len(p):
        zl = p[:, 2].min()
        t *= np.clip((p[:, 2] - zl) / neck, 0, 1)
    out = np.zeros((tx.res, tx.res))
    out[m] = t * t * (3 - 2 * t)
    if soften:
        out = _blur(out[..., None], m, soften)[..., 0] * m
    return np.clip(out, 0, 1)


def sh_basis(n: np.ndarray) -> np.ndarray:
    """Second-order real spherical harmonics (9) of unit normals (k, 3)."""
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    return np.stack([np.ones_like(x), x, y, z, x * y, x * z, y * z, x * x - y * y, 3 * z * z - 1], 1)


def delight_view(img: np.ndarray, g: Guides, strength: float = 1.0) -> np.ndarray:
    """Remove the painted-in lighting of one view: fit the image's luminance as a smooth
    function of the surface normal (2nd-order spherical harmonics, the classic low-frequency
    lighting model) and divide it out. Freckles and lips are not a function of the normal,
    so they survive; the studio key, fill and falloff are."""
    mask = g.mask
    if mask.sum() < 32:
        return img
    nrm = g.normal_img[mask] * 2 - 1
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    lum = img[..., :3][mask] @ np.array([0.2126, 0.7152, 0.0722])
    A = sh_basis(nrm)
    coef, *_ = np.linalg.lstsq(A, lum, rcond=None)
    for _ in range(2):  # reweight: ignore strong outliers (eyes, brows, lips) in the lighting fit
        r = lum - A @ coef
        keep = np.abs(r) < 2.5 * np.std(r) + 1e-9
        coef, *_ = np.linalg.lstsq(A[keep], lum[keep], rcond=None)
    shade = A @ coef
    target = shade.mean()
    # clamped: deep creases and nostrils would otherwise be lifted into noise, and bright
    # foreheads pushed past white (which reads as cyan once divided by a warm skin mean)
    gain = np.clip(target / np.maximum(shade, 1e-6), 0.4, 2.5)
    gain = 1.0 + strength * (gain - 1.0)
    out = img.astype(float).copy()
    out[mask, :3] = img[mask, :3] * gain[:, None]
    return out


def fill(colour: np.ndarray, known: np.ndarray, region: np.ndarray, iterations: int = 400) -> np.ndarray:
    """Fill unknown texels inside ``region`` by repeatedly averaging known neighbours (a cheap
    diffusion inpaint in UV space), then bleed a few texels past the island edge for mip-mapping."""
    col = colour.copy()
    have = known & region
    for _ in range(iterations):
        todo = region & ~have
        if not todo.any():
            break
        s = np.zeros_like(col)
        k = np.zeros(have.shape)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            s += np.roll(np.where(have[..., None], col, 0), (dy, dx), (0, 1))
            k += np.roll(have, (dy, dx), (0, 1))
        new = todo & (k > 0)
        col[new] = s[new] / k[new, None]
        have = have | new
    # islands no view saw at all (mouth interior, eyeballs) get the average painted colour
    rest = region & ~have
    if rest.any() and (known & region).any():
        col[rest] = colour[known & region].mean(0)
        have = have | rest
    # bleed: 4 texels of padding outside the islands
    for _ in range(4):
        s = np.zeros_like(col)
        k = np.zeros(have.shape)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            s += np.roll(np.where(have[..., None], col, 0), (dy, dx), (0, 1))
            k += np.roll(have, (dy, dx), (0, 1))
        new = ~have & (k > 0)
        col[new] = s[new] / k[new, None]
        have = have | new
    return col


def _blur(img: np.ndarray, mask: np.ndarray, radius: int) -> np.ndarray:
    """Masked box blur (separable, repeated 3x ~ gaussian)."""
    out = np.where(mask[..., None], img, 0.0)
    wt = mask.astype(float)[..., None]
    for _ in range(3):
        for axis in (0, 1):
            k = 2 * radius + 1
            c1 = np.cumsum(np.pad(out, [(radius + 1, radius) if a == axis else (0, 0) for a in range(out.ndim)]), axis)
            c2 = np.cumsum(np.pad(wt, [(radius + 1, radius) if a == axis else (0, 0) for a in range(wt.ndim)]), axis)
            take = [slice(None)] * out.ndim
            take2 = [slice(None)] * out.ndim
            take[axis] = slice(k, None)
            take2[axis] = slice(None, -k)
            out = c1[tuple(take)] - c1[tuple(take2)]
            wt = c2[tuple(take)] - c2[tuple(take2)]
            out = out / np.maximum(wt, 1e-9)
            wt = (wt > 0).astype(float)
            out = out * wt
    return out


def delight(colour: np.ndarray, mask: np.ndarray, radius: int = 24, strength: float = 1.0) -> np.ndarray:
    """Divide out low-frequency luminance (painted-in light and shadow), keep colour and detail."""
    lum = colour[..., :3] @ np.array([0.2126, 0.7152, 0.0722])
    low = _blur(lum[..., None], mask, radius)[..., 0]
    target = lum[mask].mean() if mask.any() else 1.0
    gain = np.where(mask, target / np.maximum(low, 1e-4), 1.0)
    gain = 1.0 + strength * (gain - 1.0)
    out = colour.copy()
    out[..., :3] = colour[..., :3] * gain[..., None]
    return out


# ---------------------------------------------------------------- whole bake


def tile_faces(face_uv: np.ndarray, uv: np.ndarray, tile: int) -> np.ndarray:
    """Which faces lie on a UDIM tile (by the mean of their UVs)."""
    u0, v0 = (tile - 1001) % 10, (tile - 1001) // 10
    c = uv[np.asarray(face_uv)].mean(1)
    return (c[:, 0] >= u0) & (c[:, 0] < u0 + 1) & (c[:, 1] >= v0) & (c[:, 1] < v0 + 1)


def framing(points: np.ndarray, focal: float = 2.4, margin: float = 1.15) -> tuple[np.ndarray, float]:
    """Centre and camera distance that keep ``points`` in frame from every orbit view."""
    lo, hi = points.min(0), points.max(0)
    center = (lo + hi) / 2
    half = np.linalg.norm(hi - lo) / 2   # bounding sphere: fits whatever the view direction
    return center, float(half * margin * focal + half)


# linear Rec.709/sRGB primaries -> ACEScg (AP1), Bradford D65 -> D60
SRGB_TO_ACESCG = np.array([[0.6131, 0.3395, 0.0474],
                           [0.0702, 0.9164, 0.0134],
                           [0.0206, 0.1096, 0.8698]])


def srgb_to_acescg(img: np.ndarray) -> np.ndarray:
    """8-bit style sRGB-encoded 0..1 image -> linear ACEScg."""
    c = np.clip(img[..., :3], 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return lin @ SRGB_TO_ACESCG.T


def to_detail(colour: np.ndarray, mask: np.ndarray, albedo=None, limit: float = 2.0,
              ref_region: np.ndarray | None = None) -> np.ndarray:
    """Delit colour -> the albedo_detail multiplier.

    With ``albedo`` None the detail is normalised to a mean of 1 per channel, so the skin
    tone stays with the melanin and blood maps (and their flush / pale / cold controls) and
    the painting adds only freckles, lip and cheek colour, veins and pores. With an
    ``albedo`` (the model skin colour) the painted tone is kept: detail = colour / albedo."""
    out = np.ones(colour.shape[:2] + (3,))
    if not mask.any():
        return out
    c = colour[..., :3]
    if albedo is None:
        # the typical skin the views saw best (cheeks, forehead) becomes 1; averaging the whole
        # tile instead let filled-in scalp and neck tint the face and wash out the lips
        region = mask if ref_region is None or not (ref_region & mask).any() else ref_region & mask
        ref = np.maximum(np.median(c[region], 0), 1e-4)
    else:
        ref = np.maximum(np.asarray(albedo, float), 1e-4)
        ref = ref[mask] if ref.ndim == 3 else ref
    d = np.ones_like(c)
    d[mask] = c[mask] / ref
    return np.clip(d, 0.0, limit)


@dataclass
class Bake:
    detail: np.ndarray     # (res, res, 3) albedo_detail multiplier, 1 outside the islands
    coverage: float        # share of island texels some view saw (before filling)
    texels: Texels
    confidence: np.ndarray | None = None   # (res, res) 0..1, how much of the painting each texel kept


def bake_tile(points, faces, face_uv, uv, tile: int, res: int, painted: list[tuple[Guides, np.ndarray]],
              delight_radius: int | None = None, albedo=None) -> Bake:
    """Painted views -> one tile of albedo_detail: delight each view against its normals,
    project, fill, normalise to the best-seen skin, and fade to 1 where no view looked
    straight. ``delight_radius`` adds a UV-space delight on top (off by default: it flattened
    brows and lips without removing light the per-view pass had not already removed)."""
    tx = texels(points, faces, face_uv, uv, tile, res)
    painted = [(g, delight_view(img, g)) for g, img in painted]
    col, wt = project(tx, painted)
    seen = wt > 0
    filled = fill(col, seen, tx.mask)
    pad = filled.sum(-1) > 0
    lit = delight(filled, pad, radius=delight_radius) if delight_radius else filled
    conf = confidence(tx, painted)
    detail = to_detail(lit, pad, albedo, ref_region=(conf > 0.9) & seen)
    detail = 1.0 + (detail - 1.0) * conf[..., None]
    cov = float(seen[tx.mask].mean()) if tx.mask.any() else 0.0
    return Bake(detail, cov, tx, conf)
