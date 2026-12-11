# SPDX-License-Identifier: GPL-3.0-or-later
"""The USD character package (plan: "USD handoff and versioning").

One folder per published version, with separate layers so a look or groom fix
reaches every shot without re-animating::

    <Name>/
      versions.json             every publish: version, date, note, what changed, breaking changes
      <name>_v003/
        <name>.usda             root: sublayers below, variant sets for LOD and outfit
        geo.usda                meshes (metres, Z up), UVs, collision proxy
        rig.usda                UsdSkel skeleton, skin weights, blend shapes
        looks.usda              materials (UsdPreviewSurface for now) and lookdev controls
        groom.usda              hair guide curves

This module is numpy-only and writes plain-text USD itself, so it runs (and is
tested) without Blender or the USD library. Tests open the result with Pixar's
``pxr`` (usd-core) to prove it is valid and skins correctly.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORMAT = "insideout.package/1"
LAYERS = ("geo", "rig", "looks", "groom")


# ---------------------------------------------------------------- data model
@dataclass
class MeshData:
    name: str
    points: np.ndarray                      # (N, 3) float, metres, Z up, rest pose
    face_counts: np.ndarray                 # (F,) int
    face_indices: np.ndarray                # (sum counts,) int
    uvs: np.ndarray | None = None           # (sum counts, 2) face-varying
    material_faces: dict[str, np.ndarray] = field(default_factory=dict)  # material -> face ids
    joint_indices: np.ndarray | None = None  # (N, k) int
    joint_weights: np.ndarray | None = None  # (N, k) float
    blend_shapes: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # name -> (offsets, point ids)
    collider: bool = False                  # also publish a collision proxy for Orrun FX


@dataclass
class SkeletonData:
    joints: list[str]                       # original bone names, parents before children
    parents: list[int]                      # -1 for roots
    bind: np.ndarray                        # (J, 4, 4) world-space bind matrices, column vectors (M @ p)


@dataclass
class MaterialData:
    name: str
    base_color: tuple[float, float, float] = (0.8, 0.8, 0.8)
    roughness: float = 0.5
    metallic: float = 0.0
    opacity: float = 1.0
    subsurface: float = 0.0
    textures: dict[str, tuple[str, str]] = field(default_factory=dict)  # map id -> (path with <UDIM>, colour space)


@dataclass
class CurvesData:
    name: str
    points: np.ndarray                      # (P, 3)
    counts: np.ndarray                      # (C,) points per curve
    widths: np.ndarray | None = None        # (P,) or None
    material: str = ""


@dataclass
class CharacterData:
    name: str
    meshes: list[MeshData]
    skeleton: SkeletonData | None = None
    materials: list[MaterialData] = field(default_factory=list)
    curves: list[CurvesData] = field(default_factory=list)
    controls: dict[str, float] = field(default_factory=dict)    # lookdev controls (nb_wet ...)
    measurements: dict[str, float] = field(default_factory=dict)  # height_cm, mass_kg ... for pattern makers
    source: str = ""


# ---------------------------------------------------------------- helpers
_IDENT = re.compile(r"[^A-Za-z0-9_]")


def prim_name(name: str) -> str:
    """A valid USD prim name for any Blender name."""
    n = _IDENT.sub("_", name) or "_"
    return "_" + n if n[0].isdigit() else n


def unique_names(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        p = prim_name(n)
        k = seen.get(p, 0)
        seen[p] = k + 1
        out.append(p if k == 0 else f"{p}_{k}")
    return out


def joint_paths(sk: SkeletonData) -> list[str]:
    """UsdSkel joint tokens: slash paths of sanitised names, parents first."""
    names = unique_names(sk.joints)
    paths: list[str] = []
    for i, p in enumerate(sk.parents):
        if p >= i:
            raise ValueError(f"joint {sk.joints[i]!r} comes before its parent")
        paths.append(names[i] if p < 0 else paths[p] + "/" + names[i])
    return paths


def _f(x) -> str:
    return format(float(x), ".7g")


def _vec(arr: np.ndarray) -> str:
    arr = np.asarray(arr, dtype=np.float64).reshape(len(arr), -1)
    return "[" + ", ".join("(" + ", ".join(_f(v) for v in row) + ")" for row in arr) + "]"


def _ints(arr) -> str:
    return "[" + ", ".join(str(int(v)) for v in np.asarray(arr).ravel()) + "]"


def _floats(arr) -> str:
    return "[" + ", ".join(_f(v) for v in np.asarray(arr).ravel()) + "]"


def _matrices(ms: np.ndarray) -> str:
    # USD stores matrices row-major for row vectors (p @ M), i.e. the transpose of ours
    out = []
    for m in ms:
        t = np.asarray(m, dtype=np.float64).T
        out.append("( " + ", ".join("(" + ", ".join(_f(v) for v in row) + ")" for row in t) + " )")
    return "[" + ", ".join(out) + "]"


def _str(s: str) -> str:
    return json.dumps(s)


def _header(default_prim: str, doc: str, sublayers: list[str] | None = None) -> str:
    lines = ["#usda 1.0", "(", f"    defaultPrim = {_str(default_prim)}", f"    doc = {_str(doc)}",
             '    metersPerUnit = 1', '    upAxis = "Z"']
    if sublayers:
        lines.append("    subLayers = [" + ", ".join(f"@./{s}@" for s in sublayers) + "]")
    lines.append(")")
    return "\n".join(lines) + "\n\n"


def topology_hash(meshes: list[MeshData]) -> str:
    h = hashlib.sha256()
    for m in meshes:
        h.update(m.name.encode())
        h.update(np.asarray(m.face_counts, np.int64).tobytes())
        h.update(np.asarray(m.face_indices, np.int64).tobytes())
    return h.hexdigest()[:16]


def validate(ch: CharacterData) -> list[str]:
    """Problems that would make a broken package; empty when it is fine."""
    errs = []
    if not ch.meshes:
        errs.append("no meshes")
    names = [m.name for m in ch.meshes]
    if len(set(unique_names(names))) != len(names):
        errs.append("mesh names collide")
    nj = len(ch.skeleton.joints) if ch.skeleton else 0
    if ch.skeleton is not None:
        if len(ch.skeleton.parents) != nj or ch.skeleton.bind.shape != (nj, 4, 4):
            errs.append("skeleton arrays disagree")
        if not np.isfinite(ch.skeleton.bind).all():
            errs.append("skeleton has non-finite matrices")
    for m in ch.meshes:
        p = np.asarray(m.points)
        if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
            errs.append(f"{m.name}: bad points")
            continue
        if int(np.sum(m.face_counts)) != len(m.face_indices):
            errs.append(f"{m.name}: face counts do not add up")
        if len(m.face_indices) and (np.min(m.face_indices) < 0 or np.max(m.face_indices) >= len(p)):
            errs.append(f"{m.name}: face index out of range")
        if m.uvs is not None and len(m.uvs) != len(m.face_indices):
            errs.append(f"{m.name}: UVs are not one per face corner")
        if m.joint_indices is not None:
            if ch.skeleton is None:
                errs.append(f"{m.name}: skinned but no skeleton")
            elif m.joint_indices.shape != m.joint_weights.shape or len(m.joint_indices) != len(p):
                errs.append(f"{m.name}: skin arrays disagree")
            elif len(m.joint_indices) and (m.joint_indices.min() < 0 or m.joint_indices.max() >= nj):
                errs.append(f"{m.name}: joint index out of range")
        for k, (off, idx) in m.blend_shapes.items():
            if len(off) != len(idx) or (len(idx) and (min(idx) < 0 or max(idx) >= len(p))):
                errs.append(f"{m.name}: blend shape {k} is malformed")
    for mat in ch.materials:
        for map_id, (path, _cs) in mat.textures.items():
            if not path.startswith("./") and not udim_files(path):
                errs.append(f"{mat.name}: texture {map_id} has no files at {path}")
    return errs


# ---------------------------------------------------------------- layers
def _geo(ch: CharacterData, root: str, mesh_names: list[str]) -> str:
    out = [_header(root, "InsideOut geometry: meshes, UVs, collision proxy")]
    out.append(f'def SkelRoot {_str(root)} (\n    kind = "component"\n)\n{{\n')
    out.append('    def Scope "Geo"\n    {\n')
    for m, pn in zip(ch.meshes, mesh_names):
        p = np.asarray(m.points)
        lo, hi = p.min(0), p.max(0)
        out.append(f'        def Mesh {_str(pn)}\n        {{\n')
        out.append(f'            float3[] extent = {_vec(np.array([lo, hi]))}\n')
        out.append(f'            int[] faceVertexCounts = {_ints(m.face_counts)}\n')
        out.append(f'            int[] faceVertexIndices = {_ints(m.face_indices)}\n')
        out.append(f'            point3f[] points = {_vec(p)}\n')
        out.append('            uniform token subdivisionScheme = "none"\n')
        out.append('            uniform token orientation = "rightHanded"\n')
        if m.uvs is not None:
            out.append(f'            texCoord2f[] primvars:st = {_vec(m.uvs)} (\n'
                       '                interpolation = "faceVarying"\n            )\n')
        out.append(f'            custom string insideout:blenderName = {_str(m.name)}\n')
        for mat, faces in sorted(m.material_faces.items()) if len(m.material_faces) > 1 else ():
            out.append(f'\n            def GeomSubset {_str(prim_name(mat))}\n            {{\n'
                       '                uniform token elementType = "face"\n'
                       '                uniform token familyName = "materialBind"\n'
                       f'                int[] indices = {_ints(faces)}\n            }}\n')
        out.append('        }\n\n')
    for m, pn in zip(ch.meshes, mesh_names):
        if m.collider:
            # Orrun FX collides cloth and hair with this; it inherits the body so it skins with it
            out.append(f'        def Mesh {_str(pn + "_Proxy")} (\n'
                       f'            inherits = </{root}/Geo/{pn}>\n        )\n        {{\n'
                       '            uniform token purpose = "proxy"\n'
                       '            custom bool insideout:collider = true\n'
                       f'            custom string insideout:proxyOf = {_str(pn)}\n        }}\n\n')
    out.append('    }\n}\n')
    return "".join(out)


def _rig(ch: CharacterData, root: str, mesh_names: list[str]) -> str:
    out = [_header(root, "InsideOut rig: UsdSkel skeleton, skin weights, blend shapes")]
    sk = ch.skeleton
    skinned = [(m, pn) for m, pn in zip(ch.meshes, mesh_names) if m.joint_indices is not None or m.blend_shapes]
    out.append(f'over {_str(root)}\n{{\n')
    if sk is not None:
        paths = joint_paths(sk)
        bind = np.asarray(sk.bind, np.float64)
        rest = np.empty_like(bind)
        for i, p in enumerate(sk.parents):
            rest[i] = bind[i] if p < 0 else np.linalg.inv(bind[p]) @ bind[i]
        out.append('    def Skeleton "Skel" (\n        prepend apiSchemas = ["SkelBindingAPI"]\n    )\n    {\n')
        out.append('        uniform token[] joints = [' + ", ".join(_str(p) for p in paths) + ']\n')
        out.append(f'        uniform matrix4d[] bindTransforms = {_matrices(bind)}\n')
        out.append(f'        uniform matrix4d[] restTransforms = {_matrices(rest)}\n')
        out.append('        custom string[] insideout:jointNames = [' + ", ".join(_str(n) for n in sk.joints) + ']\n')
        out.append('    }\n\n')
    out.append('    over "Geo"\n    {\n')
    for m, pn in skinned:
        out.append(f'        over {_str(pn)} (\n            prepend apiSchemas = ["SkelBindingAPI"]\n        )\n        {{\n')
        if sk is not None:
            out.append(f'            rel skel:skeleton = </{root}/Skel>\n')
            out.append('            matrix4d primvars:skel:geomBindTransform = '
                       '( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1) )\n')
        if m.joint_indices is not None:
            k = m.joint_indices.shape[1]
            out.append(f'            int[] primvars:skel:jointIndices = {_ints(m.joint_indices)} (\n'
                       f'                elementSize = {k}\n                interpolation = "vertex"\n            )\n')
            out.append(f'            float[] primvars:skel:jointWeights = {_floats(m.joint_weights)} (\n'
                       f'                elementSize = {k}\n                interpolation = "vertex"\n            )\n')
        if m.blend_shapes:
            names = list(m.blend_shapes)
            bs = unique_names(names)
            out.append('            uniform token[] skel:blendShapes = [' + ", ".join(_str(n) for n in bs) + ']\n')
            out.append('            rel skel:blendShapeTargets = [' + ", ".join(f"<{b}>" for b in bs) + ']\n')
            for n, b in zip(names, bs):
                off, idx = m.blend_shapes[n]
                out.append(f'\n            def BlendShape {_str(b)}\n            {{\n'
                           f'                uniform vector3f[] offsets = {_vec(off)}\n'
                           f'                uniform int[] pointIndices = {_ints(idx)}\n'
                           f'                custom string insideout:blenderName = {_str(n)}\n            }}\n')
        out.append('        }\n\n')
    out.append('    }\n}\n')
    return "".join(out)


def _looks(ch: CharacterData, root: str, mesh_names: list[str]) -> str:
    out = [_header(root, "InsideOut looks: materials and lookdev controls")]
    out.append(f'over {_str(root)}\n{{\n    def Scope "Looks"\n    {{\n')
    for k, v in sorted(ch.controls.items()):
        out.append(f'        custom float insideout:{prim_name(k)} = {_f(v)}\n')
    for mat in ch.materials:
        n = prim_name(mat.name)
        out.append(f'\n        def Material {_str(n)}\n        {{\n'
                   f'            token outputs:surface.connect = </{root}/Looks/{n}/Surface.outputs:surface>\n'
                   f'            custom string insideout:blenderName = {_str(mat.name)}\n\n'
                   '            def Shader "Surface"\n            {\n'
                   '                uniform token info:id = "UsdPreviewSurface"\n'
                   f'                color3f inputs:diffuseColor = ({", ".join(_f(c) for c in mat.base_color)})\n'
                   f'                float inputs:roughness = {_f(mat.roughness)}\n'
                   f'                float inputs:metallic = {_f(mat.metallic)}\n'
                   f'                float inputs:opacity = {_f(mat.opacity)}\n'
                   f'                custom float insideout:subsurface = {_f(mat.subsurface)}\n'
                   + _texture_inputs(root, n, mat) +
                   '                token outputs:surface\n            }\n')
        out.append(_texture_prims(root, n, mat))
        out.append('        }\n')
    out.append('    }\n\n    over "Geo"\n    {\n')
    known = {prim_name(m.name) for m in ch.materials}
    for m, pn in zip(ch.meshes, mesh_names):
        mats = [prim_name(k) for k in m.material_faces if prim_name(k) in known]
        if not mats:
            continue
        out.append(f'        over {_str(pn)} (\n            prepend apiSchemas = ["MaterialBindingAPI"]\n        )\n        {{\n')
        if len(mats) == 1:
            out.append(f'            rel material:binding = </{root}/Looks/{mats[0]}>\n')
        else:
            for mt in mats:
                out.append(f'            over {_str(mt)} (\n                prepend apiSchemas = ["MaterialBindingAPI"]\n'
                           f'            )\n            {{\n                rel material:binding = </{root}/Looks/{mt}>\n'
                           '            }\n')
        out.append('        }\n')
    out.append('    }\n}\n')
    return "".join(out)


# which UsdPreviewSurface input a map feeds, and from which texture output
_PREVIEW_INPUT = {"roughness": ("roughness", "r", "float"), "normal": ("normal", "rgb", "normal3f"),
                  "displacement": ("displacement", "r", "float")}


def _texture_inputs(root: str, mat_prim: str, mat: MaterialData) -> str:
    out = []
    for map_id, (inp, comp, typ) in _PREVIEW_INPUT.items():
        if map_id in mat.textures:
            out.append(f'                {typ} inputs:{inp}.connect = '
                       f'</{root}/Looks/{mat_prim}/Tex_{map_id}.outputs:{comp}>\n')
    return "".join(out)


def _texture_prims(root: str, mat_prim: str, mat: MaterialData) -> str:
    if not mat.textures:
        return ""
    out = ['\n            def Shader "UV"\n            {\n'
           '                uniform token info:id = "UsdPrimvarReader_float2"\n'
           '                string inputs:varname = "st"\n'
           '                float2 outputs:result\n            }\n']
    for map_id, (path, cs) in sorted(mat.textures.items()):
        source = "raw" if cs != "sRGB" else "sRGB"
        out.append(f'\n            def Shader "Tex_{prim_name(map_id)}"\n            {{\n'
                   '                uniform token info:id = "UsdUVTexture"\n'
                   f'                asset inputs:file = @{path}@ (\n'
                   f'                    colorSpace = {_str(cs)}\n                )\n'
                   f'                token inputs:sourceColorSpace = "{source}"\n'
                   f'                float2 inputs:st.connect = </{root}/Looks/{mat_prim}/UV.outputs:result>\n'
                   '                token inputs:wrapS = "clamp"\n                token inputs:wrapT = "clamp"\n'
                   f'                custom string insideout:map = {_str(map_id)}\n'
                   '                float outputs:r\n                float3 outputs:rgb\n                float outputs:a\n'
                   '            }\n')
    return "".join(out)


def _groom(ch: CharacterData, root: str) -> str:
    out = [_header(root, "InsideOut groom: hair guide curves for Orrun FX and the render groom")]
    out.append(f'over {_str(root)}\n{{\n    def Scope "Groom"\n    {{\n')
    for c, n in zip(ch.curves, unique_names([c.name for c in ch.curves])):
        out.append(f'        def BasisCurves {_str(n)}\n        {{\n'
                   '            uniform token type = "linear"\n'
                   f'            int[] curveVertexCounts = {_ints(c.counts)}\n'
                   f'            point3f[] points = {_vec(c.points)}\n')
        if c.widths is not None:
            out.append(f'            float[] widths = {_floats(c.widths)} (\n'
                       '                interpolation = "vertex"\n            )\n')
        out.append(f'            custom string insideout:blenderName = {_str(c.name)}\n        }}\n')
    out.append('    }\n}\n')
    return "".join(out)


def _root(ch: CharacterData, root: str, version: str) -> str:
    out = [_header(root, f"InsideOut character package {version}", [f"{n}.usda" for n in reversed(LAYERS)])]
    # strongest first in subLayers; written groom, looks, rig, geo so geometry is the weakest base
    out.append(f'over {_str(root)} (\n    variants = {{\n        string lod = "full"\n        string outfit = "none"\n    }}\n'
               '    prepend variantSets = ["lod", "outfit"]\n)\n{\n')
    out.append(f'    custom string insideout:format = {_str(FORMAT)}\n')
    out.append(f'    custom string insideout:version = {_str(version)}\n')
    out.append(f'    custom string insideout:source = {_str(ch.source)}\n')
    for k, v in sorted(ch.measurements.items()):
        out.append(f'    custom float insideout:measure:{prim_name(k)} = {_f(v)}\n')
    out.append('    variantSet "lod" = {\n        "full" {\n        }\n    }\n')
    out.append('    variantSet "outfit" = {\n        "none" {\n        }\n    }\n}\n')
    return "".join(out)


# ---------------------------------------------------------------- versioning
def fingerprint(ch: CharacterData) -> dict:
    """What animation depends on: topology, joint names, blend-shape names."""
    return {
        "topology": topology_hash(ch.meshes),
        "meshes": [m.name for m in ch.meshes],
        "joints": list(ch.skeleton.joints) if ch.skeleton else [],
        "blend_shapes": sorted({f"{m.name}:{k}" for m in ch.meshes for k in m.blend_shapes}),
    }


def breaking_changes(old: dict, new: dict) -> list[str]:
    """Why a new version would break existing animation; empty when it is safe."""
    out = []
    if old.get("topology") != new["topology"]:
        out.append("mesh topology changed (vertex order or faces): caches and shape fixes will not line up")
    gone = [j for j in old.get("joints", []) if j not in new["joints"]]
    if gone:
        out.append(f"{len(gone)} bones removed or renamed: {', '.join(gone[:5])}" + (" ..." if len(gone) > 5 else ""))
    if old.get("joints") and not gone and old["joints"] != new["joints"][:len(old["joints"])]:
        out.append("bone order changed")
    shapes = [s for s in old.get("blend_shapes", []) if s not in new["blend_shapes"]]
    if shapes:
        out.append(f"{len(shapes)} face shapes removed or renamed: {', '.join(shapes[:5])}" + (" ..." if len(shapes) > 5 else ""))
    return out


def load_versions(char_dir: Path) -> list[dict]:
    p = Path(char_dir) / "versions.json"
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"{p} is not an InsideOut versions file")
    return list(data.get("versions", []))


def next_version(versions: list[dict]) -> int:
    return 1 + max((int(v["number"]) for v in versions), default=0)


def udim_files(pattern: str) -> list[Path]:
    """Existing files of a <UDIM> path pattern."""
    p = Path(pattern)
    if "<UDIM>" not in p.name:
        return [p] if p.exists() else []
    rx = re.compile("^" + re.escape(p.name).replace(re.escape("<UDIM>"), r"(\d{4})") + "$")
    return sorted(f for f in p.parent.glob("*") if rx.match(f.name)) if p.parent.exists() else []


def _copy_textures(ch: CharacterData, vdir: Path):
    """Copy every texture set into the version folder so the package stands on its own,
    and point the materials at the copies (relative paths)."""
    import shutil
    for mat in ch.materials:
        for map_id, (path, cs) in list(mat.textures.items()):
            if path.startswith("./"):
                continue
            files = udim_files(path)
            (vdir / "textures").mkdir(exist_ok=True)
            for f in files:
                shutil.copy2(f, vdir / "textures" / f.name)
            mat.textures[map_id] = ("./textures/" + Path(path).name, cs)


@dataclass
class Published:
    path: Path               # the root .usda
    version: str             # e.g. hero_a_v003
    number: int
    breaking: list[str]


def publish(ch: CharacterData, out_root: str | Path, note: str = "", allow_breaking: bool = True,
            date: str | None = None) -> Published:
    """Write a new version of the character package and record it in versions.json.

    Earlier versions are never touched (shots pin them). With ``allow_breaking=False``
    a version that would break animation raises ValueError instead of being written."""
    errs = validate(ch)
    if errs:
        raise ValueError("cannot publish: " + "; ".join(errs))
    root = prim_name(ch.name)
    slug = re.sub(r"_+", "_", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", root)).lower().strip("_")
    char_dir = Path(out_root) / root
    char_dir.mkdir(parents=True, exist_ok=True)
    versions = load_versions(char_dir)
    number = next_version(versions)
    version = f"{slug}_v{number:03d}"
    fp = fingerprint(ch)
    breaking = breaking_changes(versions[-1]["fingerprint"], fp) if versions else []
    if breaking and not allow_breaking:
        raise ValueError("this version would break animation: " + "; ".join(breaking))
    vdir = char_dir / version
    tmp = char_dir / (version + ".tmp")
    if vdir.exists():
        raise FileExistsError(f"{vdir} already exists")
    tmp.mkdir(exist_ok=True)
    _copy_textures(ch, tmp)
    names = unique_names([m.name for m in ch.meshes])
    files = {
        f"{slug}.usda": _root(ch, root, version),
        "geo.usda": _geo(ch, root, names),
        "rig.usda": _rig(ch, root, names),
        "looks.usda": _looks(ch, root, names),
        "groom.usda": _groom(ch, root),
    }
    for fname, text in files.items():
        (tmp / fname).write_text(text, encoding="utf-8")
    tmp.rename(vdir)  # a half-written version never appears under its real name
    versions.append({
        "number": number, "version": version,
        "date": date or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": note, "breaking": breaking, "fingerprint": fp,
        "points": int(sum(len(m.points) for m in ch.meshes)),
        "files": sorted(files),
    })
    vt = char_dir / "versions.json.tmp"
    vt.write_text(json.dumps({"format": FORMAT, "character": ch.name, "versions": versions}, indent=1), encoding="utf-8")
    vt.replace(char_dir / "versions.json")
    return Published(vdir / f"{slug}.usda", version, number, breaking)
