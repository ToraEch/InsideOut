# SPDX-License-Identifier: GPL-3.0-or-later
"""Model licence allow-list for AI texture painting.

Rule from the plan: only models cleared for commercial use may write a
shipped texture. Research-only models (Qwen-Image 2.1) stay for concepts.
The check fails closed: a model missing from ``licenses.json`` is treated
as not cleared.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_LICENSES = Path(__file__).resolve().parent.parent / "film_tools" / "nb_gen" / "licenses.json"

SHIPPED = "SHIPPED"
CONCEPT = "CONCEPT"


@dataclass(frozen=True)
class Verdict:
    workflow: str
    use: str                  # SHIPPED or CONCEPT
    blocked_models: tuple     # files that are not cleared
    reason: str

    @property
    def shippable(self) -> bool:
        return self.use == SHIPPED


def load_table(path: str | Path = DEFAULT_LICENSES) -> dict[str, dict]:
    """file basename -> licence entry."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {Path(e["file"]).name: e for e in data.get("files", [])}


def is_commercial(entry: dict | None) -> bool:
    if not entry:
        return False
    return str(entry.get("commercial", "")).strip().lower().startswith("yes")


def judge(workflow: str, models: list[dict], table: dict[str, dict]) -> Verdict:
    """``models`` as nb_gen registers them: ``[{"folder":..., "file":...}]``."""
    blocked = tuple(m["file"] for m in models if not is_commercial(table.get(Path(m["file"]).name)))
    if not models:
        return Verdict(workflow, CONCEPT, (), "no models listed; cannot verify")
    if blocked:
        return Verdict(workflow, CONCEPT, blocked, "not cleared for commercial use: " + ", ".join(blocked))
    return Verdict(workflow, SHIPPED, (), "every model is cleared for commercial use")


def judge_all(registry: dict, table: dict[str, dict]) -> dict[str, Verdict]:
    """``registry`` as returned by ``nb_gen.workflows()``."""
    return {name: judge(name, w.get("models", []), table) for name, w in registry.items()}
