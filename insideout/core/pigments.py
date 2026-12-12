# SPDX-License-Identifier: GPL-3.0-or-later
"""Split painted skin colour into pigment maps.

The AI view painting gives one colour multiplier (``albedo_detail``) over the skin made
by the melanin and blood maps. Kept as colour, a freckle or a red lip does not follow
the character's tan, flush, pallor or cold: it is fixed paint. ``decompose`` inverts the
skin model of core.texstack per texel instead:

    log(albedo / base) = -melanin * sigma_m - blood * sigma_b + g

three channels, three unknowns: melanin, blood and a grey shade ``g`` (pores, cavities,
fine shadow the bake left). The solve is damped (towards the starting pigments, and ``g``
towards 0) so noise does not swing the pigments, and both pigments stay in 0..1; what the
pigments and grey cannot explain stays in a much smaller colour residual.

The result is stored as multipliers of the starting pigment values, so a texture-stack
MULTIPLY layer carries it and the other UDIM tiles (multiplier 1) keep their own maps."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import texstack as ts


@dataclass
class Pigments:
    melanin: np.ndarray        # (..., ) 0..1
    blood: np.ndarray          # (..., ) 0..1
    grey: np.ndarray           # (..., ) shade multiplier exp(g)
    residual: np.ndarray       # (..., 3) colour detail left over (1 = none)
    melanin_scale: np.ndarray  # melanin / starting melanin, for a MULTIPLY layer
    blood_scale: np.ndarray    # blood / starting blood


def _system(prior: float, grey_weight: float):
    A = np.stack([-ts.MELANIN_SIGMA, -ts.BLOOD_SIGMA, np.ones(3)], 1)      # (3 channels, 3 unknowns)
    N = A.T @ A + np.diag([prior, prior, grey_weight])
    return A, N


def decompose(detail: np.ndarray, mask: np.ndarray | None = None, melanin: float = None, blood: float = None,
              prior: float = 0.01, grey_weight: float = 0.05, limit: float = 4.0) -> Pigments:
    """``detail``: (..., 3) albedo_detail multiplier over skin_albedo(melanin, blood);
    ``mask``: texels that hold painting (others come back unchanged: scales 1, residual 1).
    ``melanin`` / ``blood``: the starting pigment amounts (default: the map defaults)."""
    m0 = ts.SPEC["melanin"].default[0] if melanin is None else float(melanin)
    b0 = ts.SPEC["blood"].default[0] if blood is None else float(blood)
    d = np.asarray(detail, float)[..., :3]
    shape = d.shape[:-1]
    mask = np.ones(shape, bool) if mask is None else np.asarray(mask, bool)
    base = ts.skin_albedo(m0, b0)
    a = np.clip(base * d[mask], 1e-4, None)
    y = np.log(a / ts.BASE_ALBEDO)                                        # (n, 3)
    A, N = _system(prior, grey_weight)
    rhs = y @ A + np.array([prior * m0, prior * b0, 0.0])
    u = np.linalg.solve(N, rhs.T).T                                       # (n, 3)
    m = np.clip(u[:, 0], 0.0, 1.0)
    b = np.clip(u[:, 1], 0.0, 1.0)
    # with a pigment clipped, the grey takes the least-squares share of what is left
    g = (y + m[:, None] * ts.MELANIN_SIGMA + b[:, None] * ts.BLOOD_SIGMA).mean(1)
    g = np.minimum(g, np.log(limit))
    model = ts.BASE_ALBEDO * np.exp(-(m[:, None] * ts.MELANIN_SIGMA + b[:, None] * ts.BLOOD_SIGMA))
    res = np.clip(a / np.maximum(model * np.exp(g)[:, None], 1e-6), 0.0, limit)

    mel = np.full(shape, m0)
    bl = np.full(shape, b0)
    grey = np.ones(shape)
    resid = np.ones(shape + (3,))
    mel[mask], bl[mask], grey[mask], resid[mask] = m, b, np.exp(g), res
    return Pigments(mel, bl, grey, resid,
                    mel / max(m0, 1e-4), bl / max(b0, 1e-4))


def detail_after(p: Pigments) -> np.ndarray:
    """The albedo_detail multiplier that goes with the pigment maps: grey shade times residual."""
    return p.grey[..., None] * p.residual


def recompose(p: Pigments, oxygen: float = 1.0) -> np.ndarray:
    """Skin colour from the split maps (for checks): skin_albedo(melanin, blood) * detail."""
    return ts.skin_albedo(p.melanin, p.blood, oxygen) * detail_after(p)
