# SPDX-License-Identifier: GPL-3.0-or-later
"""Texture stack (plan: "Texture creation").

Maps per character, each a UDIM set, and an ordered stack of layers per map so
any layer can be redone without losing the others. Colour maps are authored in
ACEScg, data maps stay raw. numpy only: the Blender side builds images and
nodes from this description.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

FORMAT = "insideout.texstack/1"
ACESCG = "ACEScg"
RAW = "Non-Color"


@dataclass(frozen=True)
class MapSpec:
    id: str
    label: str
    colorspace: str
    channels: int
    bits: int            # 16 = EXR half, 32 = EXR float
    default: tuple
    note: str = ""


MAPS = (
    MapSpec("melanin", "Melanin", RAW, 1, 16, (0.25,), "brown pigment; nb_tan and ancestry shift it"),
    MapSpec("blood", "Blood", RAW, 1, 16, (0.5,), "haemoglobin; nb_flush, nb_pale and nb_cold shift it"),
    MapSpec("flush", "Flush mask", RAW, 1, 16, (1.0,),
            "where nb_flush shows: cheeks, nose and ears most; 1 everywhere until baked"),
    MapSpec("albedo_detail", "Colour detail", ACESCG, 3, 16, (1.0, 1.0, 1.0),
            "delit colour multiplied over the melanin/blood skin colour (freckles, veins, makeup)"),
    MapSpec("sss_color", "Subsurface colour", ACESCG, 3, 16, (0.9, 0.35, 0.25)),
    MapSpec("sss_radius", "Subsurface radius", RAW, 1, 16, (0.5,), "thin areas (ears, nostrils, lids) brighter"),
    MapSpec("roughness", "Roughness", RAW, 1, 16, (0.45,), "oily T-zone lower; feeds nb_oil and nb_wet"),
    MapSpec("specular", "Specular", RAW, 1, 16, (0.5,)),
    MapSpec("displacement", "Displacement", RAW, 1, 32, (0.0,), "metres, from the sculpt"),
    MapSpec("normal", "Normal", RAW, 3, 16, (0.5, 0.5, 1.0), "tangent space, for shots without displacement"),
    MapSpec("cavity", "Cavity", RAW, 1, 16, (1.0,)),
    MapSpec("masks", "Masks", RAW, 4, 16, (0.0, 0.0, 0.0, 0.0), "R sweat, G oil, B tears, A fuzz"),
)
MAP_IDS = tuple(m.id for m in MAPS)
SPEC = {m.id: m for m in MAPS}

# layer kinds, bottom to top (plan: procedural, sculpt bake, AI view painting, hand paint, wear)
KINDS = ("PROCEDURAL", "MICRO_DETAIL", "MASK", "SCULPT_BAKE", "AI_PAINT", "HAND_PAINT", "WEAR")
BLENDS = ("MIX", "MULTIPLY", "ADD", "OVERLAY")


@dataclass
class Layer:
    name: str
    kind: str
    map: str
    blend: str = "MIX"
    opacity: float = 1.0
    enabled: bool = True
    source: str = ""            # image path with <UDIM>, empty for procedural
    shipping: bool = True       # False = concept only (e.g. a research-licence AI model painted it)
    meta: dict = field(default_factory=dict)  # nb_gen sidecar: model, seed, prompt, licence


@dataclass
class Stack:
    character: str
    tiles: dict[int, int]       # tile -> resolution
    layers: list[Layer] = field(default_factory=list)

    def for_map(self, map_id: str) -> list[Layer]:
        """Layers of one map, bottom to top (kind order, then insertion order)."""
        ls = [la for la in self.layers if la.map == map_id]
        return sorted(ls, key=lambda la: KINDS.index(la.kind))

    def add(self, layer: Layer) -> Layer:
        problems = check_layer(layer)
        if problems:
            raise ValueError("; ".join(problems))
        if any(la.name == layer.name and la.map == layer.map for la in self.layers):
            raise ValueError(f"{layer.map} already has a layer named {layer.name!r}")
        self.layers.append(layer)
        return layer

    def shipping_ok(self) -> list[str]:
        """Layers that would put non-shippable work into a shipped texture."""
        return [f"{la.map}/{la.name}" for la in self.layers if la.enabled and not la.shipping]


def check_layer(la: Layer) -> list[str]:
    out = []
    if la.map not in SPEC:
        out.append(f"unknown map {la.map!r}")
    if la.kind not in KINDS:
        out.append(f"unknown layer kind {la.kind!r}")
    if la.blend not in BLENDS:
        out.append(f"unknown blend {la.blend!r}")
    if not 0.0 <= la.opacity <= 1.0:
        out.append("opacity must be 0..1")
    if la.kind != "PROCEDURAL" and la.source and "<UDIM>" not in la.source:
        out.append("image layers need a <UDIM> path")
    return out


def default_stack(character: str, tiles: dict[int, int]) -> Stack:
    """A procedural base layer on every map, so a fresh character renders straight away."""
    st = Stack(character, dict(tiles))
    for m in MAPS:
        st.add(Layer("Base", "PROCEDURAL", m.id))
    return st


def to_json(st: Stack) -> str:
    return json.dumps({"format": FORMAT, "character": st.character, "tiles": {str(k): v for k, v in st.tiles.items()},
                       "layers": [asdict(la) for la in st.layers]}, indent=1)


def from_json(text: str) -> Stack:
    try:
        d = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"not valid JSON: {e}") from None
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise ValueError("not an InsideOut texture stack")
    st = Stack(str(d.get("character", "")), {int(k): int(v) for k, v in d.get("tiles", {}).items()})
    for raw in d.get("layers", []):
        st.add(Layer(**{k: raw[k] for k in Layer.__dataclass_fields__ if k in raw}))
    return st


def udim_path(folder: str, character: str, map_id: str, version: str = "") -> str:
    """<folder>/<character>[_<version>]_<map>.<UDIM>.exr"""
    stem = f"{character}_{version}_{map_id}" if version else f"{character}_{map_id}"
    return f"{folder.rstrip('/')}/{stem}.<UDIM>.exr"


# ---- skin colour from melanin and blood ---------------------------------------------
# Beer-Lambert style absorption in linear ACEScg; coefficients chosen so melanin 0..1
# spans very fair to very dark skin and blood adds redness. Mirrored by the node group.
MELANIN_SIGMA = np.array([1.35, 2.15, 3.30])
BLOOD_SIGMA = np.array([0.18, 1.10, 1.00])
DEOXY_SIGMA = np.array([0.55, 0.95, 0.55])   # bluish-purple for cold / low oxygen
BASE_ALBEDO = np.array([0.82, 0.72, 0.64])
SKIN_FIT = Path(__file__).resolve().parent.parent / "data" / "skin_fit.json"
SKIN_SOURCE = "hand-tuned"


def _load_skin_fit(path=SKIN_FIT):
    """Coefficients fitted to measured skin (tools/fit_skin_nist.py), when present."""
    global MELANIN_SIGMA, BLOOD_SIGMA, DEOXY_SIGMA, BASE_ALBEDO, SKIN_SOURCE
    try:
        with open(path) as f:
            d = json.load(f)
        vals = [np.asarray(d[k], float) for k in ("sigma_m", "sigma_b", "sigma_deoxy", "base")]
    except (OSError, ValueError, KeyError):
        return False
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in vals) or (vals[1] < 0).any():
        return False
    MELANIN_SIGMA, BLOOD_SIGMA, DEOXY_SIGMA, BASE_ALBEDO = vals
    SKIN_SOURCE = d.get("source", "fitted")
    return True


_load_skin_fit()


def skin_albedo(melanin, blood, oxygen=1.0, detail=(1.0, 1.0, 1.0)) -> np.ndarray:
    """Linear ACEScg albedo of skin from pigment amounts (0..1 each); broadcasts."""
    m = np.asarray(melanin, float)[..., None]
    b = np.asarray(blood, float)[..., None]
    o = np.asarray(oxygen, float)[..., None]
    sigma = m * MELANIN_SIGMA + b * (o * BLOOD_SIGMA + (1 - o) * DEOXY_SIGMA)
    return np.clip(BASE_ALBEDO * np.exp(-sigma) * np.asarray(detail, float), 0.0, 1.0)


def blood_controls(blood, flush=0.0, pale=0.0, cold=0.0, flush_mask=1.0):
    """(blood amount, oxygen) after the nb_flush / nb_pale / nb_cold lookdev controls;
    ``flush_mask`` (the flush map) says where flushing shows."""
    b = np.clip(np.asarray(blood, float) * (1 + 1.2 * flush * np.asarray(flush_mask, float)) * (1 - 0.7 * pale), 0, 1)
    oxygen = np.clip(1 - 0.6 * cold, 0, 1)
    return b, oxygen
