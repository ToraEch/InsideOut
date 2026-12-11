# SPDX-License-Identifier: GPL-3.0-or-later
from insideout.core import licenses


def test_bundled_table_parses():
    t = licenses.load_table()
    assert t["RealVisXL_V5.0_fp16.safetensors"]["commercial"] == "yes"
    assert not licenses.is_commercial(t["qwen_image_2.1_vae_bf16.safetensors"])


def test_judge_fails_closed():
    t = {"a.safetensors": {"commercial": "yes"}, "b.safetensors": {"commercial": "no"}}
    ok = licenses.judge("w", [{"folder": "x", "file": "a.safetensors"}], t)
    assert ok.shippable
    bad = licenses.judge("w", [{"folder": "x", "file": "a.safetensors"}, {"folder": "x", "file": "b.safetensors"}], t)
    assert not bad.shippable and bad.blocked_models == ("b.safetensors",)
    unknown = licenses.judge("w", [{"folder": "x", "file": "zzz.safetensors"}], t)
    assert not unknown.shippable
    assert not licenses.judge("w", [], t).shippable


def test_real_nb_gen_workflows():
    """Only the SDXL route is cleared for shipped textures; all Qwen flows are concept-only."""
    import importlib
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(licenses.DEFAULT_LICENSES).parent.parent))
    nb = importlib.import_module("nb_gen")
    v = licenses.judge_all(nb.workflows(), licenses.load_table())
    assert v["sdxl_union_ipadapter"].shippable
    assert {k for k, x in v.items() if not x.shippable} == {k for k in v if k.startswith("qwen")}
