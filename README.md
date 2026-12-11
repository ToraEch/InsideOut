# InsideOut

A film character creator for Blender: shape a body and face on an open base
mesh, check deformation in test poses, and run the lookdev, hair and texture
tools from one **Character workspace**. GPL-3.0-or-later.

| Area | What it does |
|---|---|
| Body and Face tabs | ~180 named sliders over 265 parameters of the Anny body model (MakeHuman topology), grouped, searchable, with symmetry, locks, reset and randomise. Height, mass, BMI and age are shown in real units. |
| Rig tab | 104-bone skeleton refitted to the body; pose-test strip (T-pose, arms up, elbows, squat, twist). |
| Skin tab | One-button lookdev rebuild (skin layer, wetness, sweat, tears, eyes, peach fuzz) and its live controls; prop texture pass; AI texture painting through `nb_gen` with a commercial-licence gate. |
| Hair tab | Hair cards to real strands that follow the rig, plus grown brows. |
| Lifestyle and Anatomy tabs | Planned slider sets, shown disabled until their phase lands. |

The lookdev, groom and texture tools currently run on characters imported from
Character Creator 4; they move onto InsideOut's own body in phase 4.

## Install

1. Download `insideout-<version>.zip` from the latest CI run (artifact
   **insideout-extension**).
2. Blender 4.2+ (tested on 5.3): *Edit > Preferences > Get Extensions >
   Install from Disk*.
3. *Window > Character Workspace*, then **New Character**.

## Develop

```bash
# bake the base body once (needs PyTorch; Blender itself does not)
python -m venv .anny && .anny/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu anny==0.6.2
.anny/bin/python tools/bake_anny_base.py --out insideout/data/anny_base.npz

# tests: numpy core, then headless Blender (bpy wheel, Python 3.13)
pip install numpy pytest bpy==5.3.1
python -m pytest tests/unit tests/blender

# headless use
blender -b char.blend --python tools/io_headless.py -- rebuild-lookdev --rig HeroA --out out.blend
blender -b --python tools/io_headless.py -- new-character --name Test --out test.blend
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/ANNY_BASE.md](docs/ANNY_BASE.md)
and [docs/LICENSES.md](docs/LICENSES.md).
