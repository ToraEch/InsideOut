# SPDX-License-Identifier: GPL-3.0-or-later
"""Body presets as plain JSON (slider values by Anny label), and randomising."""
from __future__ import annotations

import json
import random
from pathlib import Path

FORMAT = "insideout.body/1"


def to_json(values: dict[str, float], name: str = "") -> str:
    clean = {k: round(float(v), 5) for k, v in sorted(values.items())}
    return json.dumps({"format": FORMAT, "name": name, "values": clean}, indent=1)


def from_json(text: str) -> dict[str, float]:
    data = json.loads(text)
    if data.get("format") != FORMAT:
        raise ValueError(f"not an InsideOut body preset (format {data.get('format')!r})")
    return {str(k): float(v) for k, v in data["values"].items()}


def save(path: str | Path, values: dict[str, float], name: str = "") -> None:
    Path(path).write_text(to_json(values, name), encoding="utf-8")


def load(path: str | Path) -> dict[str, float]:
    return from_json(Path(path).read_text(encoding="utf-8"))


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
