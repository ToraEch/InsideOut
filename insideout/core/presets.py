# SPDX-License-Identifier: GPL-3.0-or-later
"""Body presets as plain JSON (slider values by Anny label), and randomising."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

FORMAT = "insideout.body/1"


def to_json(values: dict[str, float], name: str = "") -> str:
    clean = {k: round(float(v), 5) for k, v in sorted(values.items())}
    return json.dumps({"format": FORMAT, "name": name, "values": clean}, indent=1)


def from_json(text: str) -> dict[str, float]:
    """Parse a preset. Anything that is not a well-formed preset raises ValueError,
    so a broken file is reported to the artist and never half-applied."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, RecursionError) as e:
        raise ValueError(f"not valid JSON: {e}") from None
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        got = data.get("format") if isinstance(data, dict) else type(data).__name__
        raise ValueError(f"not an InsideOut body preset (format {got!r})")
    values = data.get("values")
    if not isinstance(values, dict):
        raise ValueError("preset has no 'values' table")
    out = {}
    for k, v in values.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"preset value for {k!r} is not a finite number: {v!r}")
        out[str(k)] = float(v)
    return out


def save(path: str | Path, values: dict[str, float], name: str = "") -> None:
    Path(path).write_text(to_json(values, name), encoding="utf-8")


def load(path: str | Path) -> dict[str, float]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise ValueError(f"preset is not UTF-8 text: {e}") from None
    return from_json(text)


def randomise(values: dict[str, float], kinds: dict[str, str], amount: float, seed: int,
              locked: set[str] = frozenset(), only: set[str] | None = None) -> dict[str, float]:
    """Jitter values around their current setting.

    Phenotypes stay in 0..1, local changes in -1..1. Locked keys never change;
    ``only`` limits the change to some keys. L/R pairs get the same offset so
    a random body stays symmetric (asymmetry is a deliberate choice)."""
    rng = random.Random(seed)
    out = dict(values)
    offsets: dict[str, float] = {}
    for k in sorted(values):
        if k in locked or (only is not None and k not in only):
            continue
        base_key = k[2:] if k[:2] in ("l-", "r-") else k
        if base_key not in offsets:
            offsets[base_key] = rng.uniform(-1.0, 1.0) * amount
        lo, hi = (0.0, 1.0) if kinds.get(k) == "PHENOTYPE" else (-1.0, 1.0)
        out[k] = min(hi, max(lo, values[k] + offsets[base_key]))
    return out
