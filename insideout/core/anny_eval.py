# SPDX-License-Identifier: GPL-3.0-or-later
"""Numpy evaluator for the baked Anny body model.

Rebuilds Anny's rest shape (vertices and bone heads/tails) from phenotype and
local-change values with numpy only, so it runs inside Blender's Python.
The maths follows Anny's ``phenotype_blendshape_weights`` (NAVER, Apache-2.0):
each phenotype corner shape is weighted by the product of 1-D linear
interpolation coefficients, the corners are projected onto the compact basis,
and local changes use separate ``incr``/``decr`` shapes.
"""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Order of the 26 corner variations (Anny's PHENOTYPE_VARIATIONS).
PHENOTYPE_VARIATIONS: dict[str, list[str]] = {
    "race": ["african", "asian", "caucasian"],
    "gender": ["male", "female"],
    "age": ["newborn", "baby", "child", "young", "old"],
    "muscle": ["minmuscle", "averagemuscle", "maxmuscle"],
    "weight": ["minweight", "averageweight", "maxweight"],
    "height": ["minheight", "maxheight"],
    "proportions": ["idealproportions", "uncommonproportions"],
    "cupsize": ["mincup", "averagecup", "maxcup"],
    "firmness": ["minfirmness", "averagefirmness", "maxfirmness"],
}
INTERPOLATED = ["age", "gender", "muscle", "weight", "height", "proportions", "cupsize", "firmness"]
ANCESTRY = ["african", "asian", "caucasian"]

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data" / "anny_base.npz"


def interpolation_coefficients(value: float, anchors: np.ndarray, extrapolate: bool = False) -> np.ndarray:
    """1-D piecewise-linear interpolation weights of ``value`` over ``anchors``."""
    anchors = np.asarray(anchors, dtype=np.float64)
    n = len(anchors)
    v = float(value)
    if not extrapolate:
        v = min(max(v, anchors[0]), anchors[-1])
    idx = int(np.searchsorted(anchors, v, side="left"))
    idx = min(max(idx, 1), n - 1)
    lo, hi = anchors[idx - 1], anchors[idx]
    alpha = (v - lo) / (hi - lo)
    w = np.zeros(n)
    w[idx - 1] = 1.0 - alpha
    w[idx] = alpha
    return w


@dataclass
class AnnyBase:
    """Baked Anny data plus the evaluator."""

    meta: dict
    arrays: dict = field(repr=False)

    # ---- loading -----------------------------------------------------
    @classmethod
    def load(cls, path: str | Path = DEFAULT_DATA) -> "AnnyBase":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing. Run tools/bake_anny_base.py (see docs/ANNY_BASE.md)."
            )
        try:
            with np.load(path) as z:
                arrays = {k: z[k] for k in z.files}
            meta = json.loads(arrays.pop("meta").tobytes().decode())
        except (zipfile.BadZipFile, KeyError, ValueError, EOFError) as e:
            raise ValueError(f"{path} is damaged ({e}). Bake it again with tools/bake_anny_base.py.") from None
        return cls(meta=meta, arrays=arrays)

    # ---- labels --------------------------------------------------------
    @property
    def phenotype_labels(self) -> list[str]:
        return self.meta["phenotype_labels"]

    @property
    def local_change_labels(self) -> list[str]:
        return self.meta["local_change_labels"]

    @property
    def bone_labels(self) -> list[str]:
        return self.meta["bone_labels"]

    @property
    def vertex_count(self) -> int:
        return int(self.arrays["template_vertices"].shape[0])

    # ---- coefficients --------------------------------------------------
    def phenotype_corner_weights(self, phenotypes: dict[str, float] | None = None) -> np.ndarray:
        """Weights of the 624 phenotype corner shapes (before compaction)."""
        phenotypes = phenotypes or {}
        unknown = set(phenotypes) - set(self.phenotype_labels)
        if unknown:
            raise KeyError(f"unknown phenotypes: {sorted(unknown)}")
        val = {k: float(phenotypes.get(k, 0.5)) for k in self.phenotype_labels}
        per_var: dict[str, float] = {}
        for feat in INTERPOLATED:
            c = interpolation_coefficients(val[feat], self.arrays[f"anchor_{feat}"])
            per_var.update(zip(PHENOTYPE_VARIATIONS[feat], c))
        race = np.array([val[k] for k in ANCESTRY])
        s = race.sum()
        race = race / s if s > 0 else np.full(3, 1 / 3)
        per_var.update(zip(ANCESTRY, race))
        phens = np.array([per_var[k] for ks in PHENOTYPE_VARIATIONS.values() for k in ks])
        mask = self.arrays["phen_mask"].astype(np.float64)  # (K, 26)
        return np.prod(phens[None, :] * mask + (1.0 - mask), axis=1)

    def basis_coefficients(self, phenotypes: dict[str, float] | None = None) -> np.ndarray:
        return self.phenotype_corner_weights(phenotypes) @ self.arrays["phen_proj"].astype(np.float64)

    def local_coefficients(self, local_changes: dict[str, float] | None = None) -> np.ndarray:
        local_changes = local_changes or {}
        labels = self.local_change_labels
        unknown = set(local_changes) - set(labels)
        if unknown:
            raise KeyError(f"unknown local changes: {sorted(unknown)[:5]}")
        out = np.zeros(2 * len(labels))
        for name, v in local_changes.items():
            i = labels.index(name)
            v = float(np.clip(v, -1.0, 1.0))
            out[2 * i] = max(v, 0.0)
            out[2 * i + 1] = max(-v, 0.0)
        return out

    # ---- evaluation ----------------------------------------------------
    def rest_vertices(self, phenotypes=None, local_changes=None, symmetric: bool = False) -> np.ndarray:
        """(V, 3) rest-pose vertices in metres (Anny space: Z up); ``symmetric`` mirrors left onto right."""
        a = self.arrays
        coeff = self.basis_coefficients(phenotypes)
        basis = a["phen_basis"]
        v = a["template_vertices"].astype(np.float64) + np.tensordot(coeff, basis, axes=(0, 0))
        lc = self.local_coefficients(local_changes)
        if lc.any():
            off, idx, dl = a["local_offsets"], a["local_idx"], a["local_delta"]
            for s in np.nonzero(lc)[0]:
                sl = slice(off[s], off[s + 1])
                np.add.at(v, idx[sl], lc[s] * dl[sl])
        return self.symmetrise(v, self.vertex_mirror) if symmetric else v

    # ---- symmetry --------------------------------------------------------
    @property
    def vertex_mirror(self) -> np.ndarray:
        """Index of each vertex's mirror image across X (-1 where there is none)."""
        if getattr(self, "_vmirror", None) is None:
            t = self.arrays["template_vertices"].astype(np.float64)
            key = {tuple(np.round(p, 4)): i for i, p in enumerate(t)}
            self._vmirror = np.array([key.get((round(-p[0], 4) + 0.0, round(p[1], 4), round(p[2], 4)), -1)
                                      for p in t])
        return self._vmirror

    @property
    def bone_mirror(self) -> np.ndarray:
        """Index of each bone's mirror (``.L`` <-> ``.R``; centre bones map to themselves)."""
        if getattr(self, "_bmirror", None) is None:
            names = self.bone_labels
            idx = {n: i for i, n in enumerate(names)}

            def other(n):
                if n.endswith(".L"):
                    return n[:-2] + ".R"
                if n.endswith(".R"):
                    return n[:-2] + ".L"
                return n
            self._bmirror = np.array([idx.get(other(n), -1) for n in names])
        return self._bmirror

    @staticmethod
    def symmetrise(points: np.ndarray, mirror: np.ndarray) -> np.ndarray:
        """Average every point with its mirror image, so the result is exactly mirror-symmetric.
        (The MakeHuman targets are a few millimetres lopsided at some extreme bodies.)"""
        out = points.copy()
        ok = mirror >= 0
        mirrored = points[mirror[ok]] * np.array([-1.0, 1.0, 1.0])
        out[ok] = 0.5 * (points[ok] + mirrored)
        return out

    def _all_coefficients(self, phenotypes, local_changes) -> np.ndarray:
        return np.concatenate([self.basis_coefficients(phenotypes), self.local_coefficients(local_changes)])

    def rest_bones(self, phenotypes=None, local_changes=None, symmetric: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """(heads, tails), each (B, 3)."""
        a = self.arrays
        c = self._all_coefficients(phenotypes, local_changes)
        heads = a["bone_heads"] + np.tensordot(c, a["bone_heads_shapes"], axes=(0, 0))
        tails = a["bone_tails"] + np.tensordot(c, a["bone_tails_shapes"], axes=(0, 0))
        if symmetric:
            heads = self.symmetrise(heads, self.bone_mirror)
            tails = self.symmetrise(tails, self.bone_mirror)
        return heads, tails

    # ---- topology --------------------------------------------------------
    def faces(self) -> np.ndarray:
        return self.arrays["faces"]

    def face_uvs(self) -> np.ndarray:
        """(F, 4, 2) UV per face corner."""
        return self.arrays["uv"][self.arrays["face_uv"]]

    def skin(self) -> tuple[np.ndarray, np.ndarray]:
        return self.arrays["skin_bones"], self.arrays["skin_weights"]
