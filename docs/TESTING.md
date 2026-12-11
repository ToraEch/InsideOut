# Testing

InsideOut is tested to the same level as Orrun FX: fast checks on every pull
request, and long stress runs every night. Nothing merges unless CI is green.

## Layers

| Layer | Where | What it proves |
|---|---|---|
| Unit | `tests/unit` | The numpy core: Anny evaluator parity, slider catalogue, measurements, presets, licences, no story content in the repo. |
| Golden | `tests/unit/test_golden.py`, `tests/golden/bodies.json` | Eight fixed bodies keep the same height, mass, bounding box and probe vertices. |
| Property | `tests/property` | Hypothesis searches for inputs that break invariants: any body is finite and human-sized, symmetric settings give a mirror-symmetric body, presets round-trip, randomise keeps locks and limits. |
| Blender | `tests/blender` | Real add-on in Blender 5.3 (`bpy` wheel): characters, sliders, rig refit, poses, UI properties, film lookdev and groom on a synthetic CC4 stand-in. |
| Monkey | `tests/blender/test_monkey.py` | Seeded random sessions hammer every operator (sliders past their limits, bursts, deleting the body or rig, renaming, broken preset files, save and reload) and check invariants after every action. |
| Crash | `tests/blender/test_crash.py` | Broken presets, corrupt or missing base data, deleted objects, edit mode, bad CLI arguments, CC4 rigs with missing parts: always a clear error, never a traceback or a half-changed body. |
| Huge | `tests/blender/test_huge.py` | Crowds of characters with time budgets: adding, slider drags, save and reload. |
| Real UI | `tools/ui_screenshots.py --check` | Real Blender under a virtual display: opens the Character workspace, draws every tab and search, runs the operators, takes six screenshots and fails on any draw error, wrong workspace name, blank or identical screenshot. |
| Package | `tools/package_selftest.py` | Builds the extension zip, installs it into a clean Blender profile on Linux and Windows, and checks the installed copy works. |

## Running locally

```
pip install numpy pytest pytest-cov hypothesis bpy==5.3.1
python -m pytest -q tests                    # everything quick (about a minute)
python -m pytest -q tests --nightly          # plus soak and big crowds
INSIDEOUT_STRESS_SEEDS=37 INSIDEOUT_STRESS_STEPS=300 python -m pytest -q tests/blender/test_monkey.py
python -m pytest tests/unit/test_golden.py --update-goldens   # only for an intended body change; say why in the PR
blender --factory-startup --python tools/ui_screenshots.py -- shots --check
```

A failed monkey session names its seed, step and last actions, so the same
command reproduces it.

## Options

| Option | Meaning |
|---|---|
| `--nightly` / `INSIDEOUT_NIGHTLY=1` | Run the long tests (soak, 50-character crowd). |
| `--update-goldens` | Rewrite `tests/golden/bodies.json`. |
| `INSIDEOUT_STRESS_SEEDS` | A count (`30`) or a list (`4,9,37`) of monkey seeds. |
| `INSIDEOUT_STRESS_STEPS` | Actions per monkey session (default 60). |
| `INSIDEOUT_SOAK_MINUTES` | Soak length (default 10). |
| `INSIDEOUT_HYPOTHESIS_EXAMPLES` | Examples per property (default 40; nightly 2000). |
| `INSIDEOUT_BUDGET_SCALE` | Multiplies time budgets for slow machines (CI uses 3). |

## CI

`ci.yml` runs on every pull request and push to main:

- bake the Anny base (cached), lint with ruff
- unit, golden and property tests on Ubuntu and Windows, Python 3.11 to 3.13, with core coverage at 95% or more
- Blender tests on Ubuntu and Windows (8 monkey seeds of 120 actions), with add-on coverage at 72% or more
- the real UI check under xvfb (software OpenGL): it fails on any crash, draw error or panel that never draws; the identical-screenshot check runs on a real desktop, because under xvfb Blender's screenshot reads a stale buffer
- the package build and install self-test on Ubuntu and Windows

`nightly.yml` runs at 09:17 UTC every day and on every push to main:
30 monkey seeds of 300 actions in three shards, a 20-minute soak, deep
property runs, the big crowd, and the real UI check three times in a row.

InsideOut is a public repository, so it uses GitHub-hosted runners only: a
self-hosted runner there would let pull-request code run on a home PC. GPU
work (AI texture painting through ComfyUI) is tested on the private side.
