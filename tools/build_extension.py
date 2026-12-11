# SPDX-License-Identifier: GPL-3.0-or-later
"""Zip the add-on as a Blender extension (Edit > Preferences > Get Extensions > Install from Disk).

Same layout ``blender --command extension build`` produces, without needing a
Blender install: the manifest at the zip root, caches excluded."""
import argparse
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "insideout"
SKIP_DIRS = {"__pycache__"}
SKIP_SUFFIX = {".pyc", ".blend1"}


def build(out_dir: Path) -> Path:
    manifest = tomllib.loads((PKG / "blender_manifest.toml").read_text())
    if not (PKG / "data" / "anny_base.npz").exists():
        sys.exit("insideout/data/anny_base.npz missing: run tools/bake_anny_base.py first")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{manifest['id']}-{manifest['version']}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(PKG.rglob("*")):
            if p.is_dir() or SKIP_DIRS & set(p.parts) or p.suffix in SKIP_SUFFIX:
                continue
            z.write(p, p.relative_to(PKG).as_posix())
        z.write(ROOT / "LICENSE", "LICENSE")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dist")
    print(build(Path(ap.parse_args().out)))
