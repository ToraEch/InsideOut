# SPDX-License-Identifier: GPL-3.0-or-later
"""Slider catalogue: turns Anny's raw labels into named, grouped sliders.

Pure Python, so the whole catalogue is unit tested outside Blender.

A *slider* drives one or two Anny parameters:

* phenotype sliders (``gender``, ``age`` ...) take 0..1,
* local-change sliders take -1..1; left/right pairs share one slider while
  symmetry is on, and split into two when it is off.
"""
from __future__ import annotations

from dataclasses import dataclass, field

TABS = [
    # id, label, icon, phase when it gets real content
    ("BODY", "Body", "OUTLINER_OB_ARMATURE", 1),
    ("FACE", "Face", "USER", 1),
    ("SKIN", "Skin", "MATERIAL", 1),
    ("HAIR", "Hair", "CURVES", 1),
    ("RIG", "Rig", "POSE_HLT", 1),
    ("HEALTH", "Lifestyle", "FUND", 2),
    ("ANATOMY", "Anatomy", "BONE_DATA", 4),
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
    ("gender", "Sex", "Shape", "0% male, 100% female; continuous in between"),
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
    "neck": ("BODY", "Neck", "MOD_SKIN"),
    "torso": ("BODY", "Torso", "MESH_CYLINDER"),
    "breast": ("BODY", "Chest", "MESH_UVSPHERE"),
    "stomach": ("BODY", "Torso", "MESH_CYLINDER"),
    "hip": ("BODY", "Hips and pelvis", "MESH_TORUS"),
    "pelvis": ("BODY", "Hips and pelvis", "MESH_TORUS"),
    "buttocks": ("BODY", "Hips and pelvis", "MESH_TORUS"),
    "bulge": ("ANATOMY", "Clothing proxy", "MOD_CLOTH"),
    "upperarm": ("BODY", "Arms", "BONE_DATA"),
    "lowerarm": ("BODY", "Arms", "BONE_DATA"),
    "hand": ("BODY", "Hands", "VIEW_PAN"),
    "upperleg": ("BODY", "Legs", "CON_KINEMATIC"),
    "upperlegs": ("BODY", "Legs", "CON_KINEMATIC"),
    "lowerleg": ("BODY", "Legs", "CON_KINEMATIC"),
    "lowerlegs": ("BODY", "Legs", "CON_KINEMATIC"),
    "leg": ("BODY", "Legs", "CON_KINEMATIC"),
    "foot": ("BODY", "Feet", "SNAP_FACE"),
}
MEASURE_GROUP = ("BODY", "Measurements", "DRIVER_DISTANCE")
GROUP_ICON_OVERRIDE = {"Measurements": "DRIVER_DISTANCE", "Eyes": "HIDE_OFF", "Nose": "TRIA_DOWN",
                       "Mouth and lips": "MOD_SMOOTH", "Ears": "SOUND", "Head": "USER",
                       "Forehead and brows": "LIGHT_AREA", "Cheeks": "SHADING_SOLID", "Chin and jaw": "MOD_LATTICE"}

GROUP_ORDER = [
    "Shape", "Heritage mix", "Measurements", "Neck", "Torso", "Chest", "Hips and pelvis",
    "Arms", "Hands", "Legs", "Feet",
    "Head", "Forehead and brows", "Eyes", "Nose", "Mouth and lips", "Cheeks", "Chin and jaw", "Ears",
    "Clothing proxy",
]
GROUP_ICON = {"Shape": "OUTLINER_OB_ARMATURE", "Heritage mix": "WORLD", "Chest": "MESH_UVSPHERE"}

REGION_NAME = {
    "upperarm": "Upper arm", "lowerarm": "Forearm", "upperleg": "Thigh", "lowerleg": "Calf",
    "upperlegs": "Thigh", "lowerlegs": "Lower leg", "leg": "Leg", "hand": "Hand", "foot": "Foot",
    "buttocks": "Buttocks", "pelvis": "Pelvis", "stomach": "Belly", "hip": "Hip", "torso": "Torso",
    "eyebrows": "Brow", "forehead": "Forehead", "breast": "Breast", "neck": "Neck", "head": "Head",
    "nose": "Nose", "mouth": "Mouth", "cheek": "Cheek", "chin": "Chin", "ear": "Ear", "eye": "Eye",
}
# groups that mix regions: their sliders get the region as a prefix
MIXED_GROUPS = {"Arms", "Legs", "Hips and pelvis", "Forehead and brows", "Torso"}
PRIMARY_REGION = {"Hips and pelvis": "hip", "Torso": "torso", "Forehead and brows": None, "Arms": None, "Legs": None}

# Full names for labels the rules below cannot name well (key: label without l-/r- prefix).
# Inner/outer for the numbered eye shapes was measured from where each shape moves vertices.
OVERRIDES = {
    "eye-corner1-up": "Outer corner height", "eye-corner2-up": "Inner corner height",
    "eye-height1-incr": "Upper lid height (inner)", "eye-height2-incr": "Upper lid height (middle)",
    "eye-height3-incr": "Upper lid height (outer)", "eye-push1-out": "Outer corner depth",
    "eye-push2-out": "Inner corner depth", "eye-scale-incr": "Eye size", "eye-bag-incr": "Eye bags",
    "eye-bag-out": "Eye bag puffiness", "eye-bag-height-incr": "Eye bag height", "eye-eyefold-up": "Eyelid fold",
    "eye-eyefold-angle-up": "Eyelid fold angle", "eye-epicanthus-out": "Epicanthic fold",
    "nose-width1-incr": "Bridge width (top)", "nose-width2-incr": "Bridge width (middle)",
    "nose-width3-incr": "Lower nose width", "nose-point-width-incr": "Tip width", "nose-point-up": "Tip height",
    "nose-base-up": "Base height", "nose-greek-incr": "Straight (Greek) bridge", "nose-hump-incr": "Hump",
    "nose-curve-convex": "Profile concave to convex", "nose-compression-uncompress": "Compression",
    "nose-volume-incr": "Volume", "nose-flaring-incr": "Nostril flare", "nose-septumangle-incr": "Septum angle",
    "nose-nostrils-angle-up": "Nostril angle", "nose-nostrils-width-incr": "Nostril width",
    "mouth-angles-up": "Mouth corners", "mouth-upperlip-ext-up": "Upper lip corners",
    "mouth-lowerlip-ext-up": "Lower lip corners", "mouth-upperlip-middle-up": "Upper lip centre",
    "mouth-lowerlip-middle-up": "Lower lip centre", "mouth-cupidsbow-incr": "Cupid's bow",
    "mouth-cupidsbow-width-incr": "Cupid's bow width", "mouth-laugh-lines-out": "Laugh lines",
    "mouth-dimples-out": "Dimples", "mouth-philtrum-volume-incr": "Philtrum volume",
    "head-age-incr": "Aged look", "head-fat-incr": "Fullness", "head-angle-out": "Tilt",
    "head-back-scale-depth-incr": "Back of head depth",
    "forehead-temple-incr": "Temples", "forehead-nubian-incr": "Brow ridge", "forehead-trans-forward": "Forehead depth",
    "forehead-scale-vert-incr": "Forehead height", "eyebrows-angle-up": "Brow angle",
    "eyebrows-trans-up": "Brow height", "eyebrows-trans-forward": "Brow depth",
    "cheek-inner-incr": "Inner cheek fullness", "cheek-bones-incr": "Cheekbones", "cheek-volume-incr": "Fullness",
    "cheek-trans-up": "Cheek height",
    "chin-bones-incr": "Jawline", "chin-prominent-incr": "Prominence", "chin-jaw-drop-incr": "Jaw drop",
    "chin-prognathism-incr": "Jaw jut", "chin-cleft-incr": "Cleft",
    "ear-shape-round": "Round shape", "ear-shape-triangle": "Pointed shape", "ear-flap-incr": "Flap",
    "ear-wing-incr": "Stick-out", "ear-rot-forward": "Rotation", "ear-lobe-incr": "Lobe",
    "breast-point-incr": "Breast pointiness", "breast-dist-incr": "Breast spacing",
    "breast-volume-vert-up": "Breast volume position", "breast-trans-up": "Breast height",
    "stomach-pregnant-incr": "Pregnancy", "stomach-navel-out": "Navel depth", "stomach-navel-up": "Navel height",
    "stomach-tone-incr": "Belly tone", "torso-vshape-incr": "V shape", "torso-muscle-pectoral-incr": "Pectorals",
    "torso-muscle-dorsi-incr": "Lats", "hip-waist-up": "Waist height", "buttocks-volume-incr": "Buttocks volume",
    "pelvis-tone-incr": "Pelvis tone", "neck-double-incr": "Double chin",
    "upperarm-shoulder-muscle-incr": "Shoulder muscle", "leg-valgus-incr": "Knock-kneed to bow-legged",
    "upperlegs-height-incr": "Thigh length", "lowerlegs-height-incr": "Lower leg length",
    "hand-fingers-length-incr": "Finger length", "hand-fingers-diameter-incr": "Finger thickness",
    "hand-fingers-distance-incr": "Finger spacing", "bulge-incr": "Groin volume",
}
SCALE = {("scale", "vert"): "Height", ("scale", "horiz"): "Width", ("scale", "depth"): "Depth",
         ("scale",): "Size", ("back", "scale", "depth"): "Back depth"}
MEASURE_WORDS = {"circ": "circumference", "dist": "distance", "upperarm": "upper arm", "lowerarm": "forearm",
                 "upperleg": "thigh", "lowerleg": "calf", "napetowaist": "nape to waist",
                 "waisttohip": "waist to hip", "frontchest": "front chest", "height": "length"}
BODY_WORDS = {"lowerlip": "lower lip", "upperlip": "upper lip", "fat": "fat", "muscle": "muscle"}
MOVE = {"up": "Move down to up", "forward": "Move back to forward", "out": "Move in to out"}
CENTRED_OUT = "Shift sideways"
# trailing direction word -> (negative end, positive end)
DIRECTIONS = {
    "incr": ("less", "more"), "decr": ("more", "less"), "up": ("down", "up"), "down": ("up", "down"),
    "out": ("in", "out"), "in": ("out", "in"), "forward": ("back", "forward"),
    "backward": ("forward", "back"), "convex": ("concave", "convex"),
    "round": ("pointed", "round"), "triangle": ("square", "triangle"),
    "uncompress": ("compressed", "uncompressed"),
}


def _cap(t):
    return t[:1].upper() + t[1:]


def humanise(label: str, group: str = "") -> tuple[str, str, str, tuple[str, str]]:
    """``l-ear-lobe-incr`` -> (side, region, "Lobe", ("less", "more")).

    ``group`` adds the region as a prefix in groups that mix regions
    (``Fat`` becomes ``Upper arm fat`` in Arms)."""
    side = ""
    parts = label.split("-")
    if parts[0] in ("l", "r"):
        side = parts[0].upper()
        parts = parts[1:]
    bare = "-".join(parts)
    region = parts[0]
    last = parts[-1]
    direction = DIRECTIONS.get(last, ("less", "more"))
    body = parts[1:-1] if last in DIRECTIONS else parts[1:]
    if bare in OVERRIDES:
        return side, region, OVERRIDES[bare], direction
    if region == "measure":
        words = [MEASURE_WORDS.get(p, p) for p in body]
        return side, region, _cap(" ".join(words)), direction
    prefix = ""
    if group in MIXED_GROUPS and region != PRIMARY_REGION.get(group):
        prefix = REGION_NAME.get(region, region) + " "
    key = tuple(body)
    if key in SCALE:
        text = SCALE[key]
    elif body == ["trans"]:
        if last == "out" and not side:
            text = CENTRED_OUT
        else:
            text = MOVE.get(last, "Move")
    elif not body:
        text = REGION_NAME.get(region, region)
    else:
        text = " ".join(BODY_WORDS.get(b, b) for b in body)
    if prefix:
        text = prefix + text[:1].lower() + text[1:]
    return side, region, _cap(text.strip()), direction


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
        region = (lab[2:] if lab[:2] in ("l-", "r-") else lab).split("-")[0]
        if region == "measure":
            tab, group, _ = MEASURE_GROUP
        else:
            tab, group, _ = REGION_GROUP.get(region, ("BODY", "Other", "QUESTION"))
        side, region, text, direction = humanise(lab, group)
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
            icon = (GROUP_ICON.get(s.group) or GROUP_ICON_OVERRIDE.get(s.group)
                    or next((v[2] for v in REGION_GROUP.values() if v[1] == s.group), "DOT"))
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
