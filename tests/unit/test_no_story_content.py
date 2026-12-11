# SPDX-License-Identifier: GPL-3.0-or-later
"""Guard for the public repo: no film story names and no built film assets.

The banned words are stored as hashes so this file does not leak them."""
import hashlib
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BANNED = {  # sha256(word)[:16]: character, species and project names, personal handles
    "07f15cde5b181425", "b4077d14684da53e", "3ba87d39a6d1c4cf", "ac6fdb10c3096d40",
    "654443a7da4cb374", "0e509fad9d3dbba4", "2fea09fe7b093e61", "5fe2bcf67707bdcc", "dc735ebc2e1367be",
}
ASSET_EXT = {".blend", ".blend1", ".exr", ".tif", ".tiff", ".tga", ".fbx", ".abc", ".usd", ".usdc", ".usdz", ".mp4", ".mov"}


def _h(w):
    return hashlib.sha256(w.encode()).hexdigest()[:16]


def _tracked():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        return [ROOT / p for p in out.splitlines()]
    except (OSError, subprocess.CalledProcessError):
        return [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]


def test_no_story_words():
    hits = []
    for p in _tracked():
        if p.suffix in (".npz", ".png", ".jpg") or not p.exists():
            continue
        try:
            text = p.read_text(encoding="utf-8").lower()
        except (UnicodeDecodeError, OSError):
            continue
        words = re.findall(r"[a-z0-9]+", text)
        grams = set(words) | {f"{a} {b}" for a, b in zip(words, words[1:])}
        bad = [g for g in grams if _h(g) in BANNED]
        if bad:
            hits.append((str(p.relative_to(ROOT)), len(bad)))
    assert not hits, f"story/project names found in: {hits}"


def test_no_film_assets_tracked():
    assets = [str(p.relative_to(ROOT)) for p in _tracked() if p.suffix.lower() in ASSET_EXT]
    assert not assets, assets
