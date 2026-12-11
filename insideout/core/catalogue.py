# SPDX-License-Identifier: GPL-3.0-or-later
"""Slider catalogue: turns Anny's raw labels into named, grouped sliders.

Pure Python, so the whole catalogue is unit tested outside Blender.

A *slider* drives one or two Anny parameters:

* phenotype sliders (``gender``, ``age`` ...) take 0..1,
* local-change sliders take -1..1; left/right pairs share one slider while
  symmetry is on, and split into two when it is off.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

TABS = [
    # id, label, icon, phase when it gets real content
    ("BODY", "Body", "OUTLINER_OB_ARMATURE", 1),
    ("FACE", "Face", "USER", 1),
    ("HEALTH", "Lifestyle", "HEART", 2),
    ("ANATOMY", "Anatomy", "BONE_DATA", 4),
    ("SKIN", "Skin", "MATERIAL", 1),
    ("HAIR", "Hair", "CURVES", 1),
    ("RIG", "Rig", "ARMATURE_DATA", 1),
]
TAB_IDS = [t[0] for t in TABS]


@dataclass(frozen=True)
class Slider:
    key: str                 # stable id, used as the property key
    label: str               # what the artist reads
    tab: str
    group: str
    params: tuple            # Anny labels driven by this slider
    kind: str = "local"      # "phenotype" | "local"
    soft_min: float = -1.0
    soft_max: float = 1.0
    default: float = 0.0
    side: str = ""           # "", "L" or "R"
    tip: str = ""
    lr_pair: str = ""        # for split L/R sliders: key of the shared slider

    @property
    def bipolar(self) -> bool:
        return self.soft_min < 0


@dataclass
class Group:
    tab: str
    name: str
    icon: str
    sliders: list = field(default_factory=list)


# ---- phenotypes -------------------------------------------------------
PHENOTYPE_SLIDERS = [
    # key, label, group, tip
    ("gender", "Sex", "Shape", "0 male, 1 female; continuous in between"),
    ("age", "Age", "Shape", "Baby to elderly; shown in years"),
    ("muscle", "Muscle", "Shape", "Overall muscle mass"),
    ("weight", "Body fat", "Shape", "Overall body fat"),
    ("height", "Height", "Shape", "Overall height; shown in cm"),
    ("proportions", "Proportions", "Shape", "Ideal to uncommon body proportions"),
    ("cupsize", "Breast volume", "Chest", "Overall breast volume"),
    ("firmness", "Breast firmness", "Chest", "Low values sag (ptosis), high values lift"),
    ("african", "African", "Heritage mix", "Blend weight of the African reference shapes"),
    ("asian", "Asian", "Heritage mix", "Blend weight of the Asian reference shapes"),
    ("caucasian", "European", "Heritage mix", "Blend weight of the European reference shapes"),
]

# ---- region routing for local changes ----------------------------------
REGION_GROUP = {
    # region -> (tab, group, icon)
    "head": ("FACE", "Head", "USER"),
    "forehead": ("FACE", "Forehead and brows", "USER"),
    "eyebrows": ("FACE", "Forehead and brows", "USER"),
    "eye": ("FACE", "Eyes", "HIDE_OFF"),
    "nose": ("FACE", "Nose", "USER"),
    "mouth": ("FACE", "Mouth and lips", "USER"),
    "cheek": ("FACE", "Cheeks", "USER"),
    "chin": ("FACE", "Chin and jaw", "USER"),
    "ear": ("FACE", "Ears", "USER"),
    "neck": ("BODY", "Neck", "USER"),
    "torso": ("BODY", "Torso", "MOD_ARMATURE"),
    "breast": ("BODY", "Chest", "MOD_ARMATURE"),
    "stomach": ("BODY", "Torso", "MOD_ARMATURE"),
    "hip": ("BODY", "Hips and pelvis", "MOD_ARMATURE"),
    "pelvis": ("BODY", "Hips and pelvis", "MOD_ARMATURE"),
    "buttocks": ("BODY", "Hips and pelvis", "MOD_ARMATURE"),
    "bulge": ("ANATOMY", "Clothing proxy", "MOD_CLOTH"),
    "upperarm": ("BODY", "Arms", "MOD_ARMATURE"),
    "lowerarm": ("BODY", "Arms", "MOD_ARMATURE"),
    "hand": ("BODY", "Hands", "VIEW_PAN"),
    "upperleg": ("BODY", "Legs", "MOD_ARMATURE"),
    "upperlegs": ("BODY", "Legs", "MOD_ARMATURE"),
    "lowerleg": ("BODY", "Legs", "MOD_ARMATURE"),
    "lowerlegs": ("BODY", "Legs", "MOD_ARMATURE"),
    "leg": ("BODY", "Legs", "MOD_ARMATURE"),
    "foot": ("BODY", "Feet", "MOD_ARMATURE"),
}
MEASURE_GROUP = ("BODY", "Measurements", "DRIVER_DISTANCE")

GROUP_ORDER = [
    "Shape", "Heritage mix", "Measurements", "Neck", "Torso", "Chest", "Hips and pelvis",
    "Arms", "Hands", "Legs", "Feet",
    "Head", "Forehead and brows", "Eyes", "Nose", "Mouth and lips", "Cheeks", "Chin and jaw", "Ears",
    "Clothing proxy",
]
GROUP_ICON = {"Shape": "OUTLINER_OB_ARMATURE", "Heritage mix": "WORLD", "Chest": "MOD_ARMATURE"}

WORDS = {
    "upperarm": "upper arm", "lowerarm": "forearm", "upperleg": "thigh", "upperlegs": "thighs",
    "lowerleg": "calf", "lowerlegs": "lower legs", "circ": "circumference", "dist": "distance",
    "trans": "move", "vert": "vertical", "horiz": "horizontal", "napetowaist": "nape to waist",
    "waisttohip": "waist to hip", "frontchest": "front chest", "underbust": "underbust",
    "cupidsbow": "cupid's bow", "vshape": "V shape", "dorsi": "lats", "prognathism": "jaw jut",
    "epicanthus": "epicanthic fold", "eyefold": "eyelid fold", "septumangle": "septum angle",
    "nubian": "brow ridge", "ext": "corners", "lobe": "lobe", "point": "tip",
    "bulge": "groin volume", "double": "double chin",
}
# trailing direction word -> (negative end, positive end)
DIRECTIONS = {
    "incr": ("less", "more"), "decr": ("more", "less"), "up": ("down", "up"), "down": ("up", "down"),
    "out": ("in", "out"), "in": ("out", "in"), "forward": ("back", "forward"),
    "backward": ("forward", "back"), "convex": ("concave", "convex"),
    "round": ("pointed", "round"), "triangle": ("square", "triangle"),
    "uncompress": ("compressed", "uncompressed"),
}


def _words(parts):
    return " ".join(WORDS.get(p, p) for p in parts)


def humanise(label: str) -> tuple[str, str, str, tuple[str, str]]:
    """``l-ear-lobe-incr`` -> (side, region, "Lobe", ("less", "more"))."""
    side = ""
    parts = label.split("-")
    if parts[0] in ("l", "r"):
        side = parts[0].upper()
        parts = parts[1:]
    region = parts[0]
    direction = DIRECTIONS.get(parts[-1], ("less", "more"))
    body = parts[1:-1] if parts[-1] in DIRECTIONS else parts[1:]
    if region == "measure":
        text = _words(body)
    elif not body:
        text = WORDS.get(region, region)
    else:
        text = _words(body)
    text = re.sub(r"\s+", " ", text).strip()
    text = text[:1].upper() + text[1:]
    return side, region, text, direction


def build_catalogue(phenotype_labels, local_change_labels, symmetric: bool = True) -> list[Slider]:
    """All sliders, in display order. With ``symmetric`` L/R pairs merge."""
    out: list[Slider] = []
    for key, label, group, tip in PHENOTYPE_SLIDERS:
        if key not in phenotype_labels:
            continue
        tab = "BODY"
        default = 1.0 / 3.0 if group == "Heritage mix" else 0.5
        out.append(Slider(key=key, label=label, tab=tab, group=group, params=(key,), kind="phenotype",
                          soft_min=0.0, soft_max=1.0, default=default, tip=tip))
    seen = set()
    labels = list(local_change_labels)
    label_set = set(labels)
    for lab in labels:
        if lab in seen:
            continue
        side, region, text, direction = humanise(lab)
        if region == "measure":
            tab, group, _ = MEASURE_GROUP
            # measure-*-circ etc. also belong with their region for findability via search
        else:
            tab, group, _ = REGION_GROUP.get(region, ("BODY", "Other", "QUESTION"))
        tip = f"-1 {direction[0]}, +1 {direction[1]}"
        if side:
            other = ("r" if side == "L" else "l") + lab[1:]
            pair_key = "lr:" + lab[2:]
            if other in label_set:
                seen.add(other)
                if symmetric:
                    out.append(Slider(key=pair_key, label=text, tab=tab, group=group,
                                      params=(lab, other), tip=tip + " (both sides)"))
                else:
                    for s, l2 in (("L", lab if side == "L" else other), ("R", other if side == "L" else lab)):
                        out.append(Slider(key=l2, label=f"{text} ({s})", tab=tab, group=group,
                                          params=(l2,), side=s, tip=tip, lr_pair=pair_key))
                seen.add(lab)
                continue
        seen.add(lab)
        out.append(Slider(key=lab, label=text, tab=tab, group=group, params=(lab,), tip=tip))
    order = {g: i for i, g in enumerate(GROUP_ORDER)}
    out.sort(key=lambda s: (TAB_IDS.index(s.tab), order.get(s.group, 99)))
    return out


def groups(sliders, tab: str, search: str = "") -> list[Group]:
    """Sliders of one tab grouped for display, filtered by a search string.

    Search matches label, group or raw parameter names, case-insensitive, and
    every word must match (``"arm fat"`` finds upper arm fat)."""
    words = [w for w in search.lower().split() if w]
    res: dict[str, Group] = {}
    for s in sliders:
        if s.tab != tab and not words:
            continue
        hay = " ".join([s.label, s.group, *s.params]).lower()
        if words and not all(w in hay for w in words):
            continue
        g = res.get(s.group)
        if g is None:
            icon = GROUP_ICON.get(s.group) or next((v[2] for v in REGION_GROUP.values() if v[1] == s.group), "DOT")
            g = res[s.group] = Group(tab=s.tab, name=s.group, icon=icon)
        g.sliders.append(s)
    return list(res.values())


def to_parameters(sliders, values: dict[str, float]) -> tuple[dict, dict]:
    """Slider values -> (phenotypes, local_changes) for ``AnnyBase``."""
    phen, local = {}, {}
    for s in sliders:
        if s.key not in values:
            continue
        v = float(values[s.key])
        for p in s.params:
            if s.kind == "phenotype":
                phen[p] = v
            elif v != 0.0:
                local[p] = v
    return phen, local
