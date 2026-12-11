# USD character package

Phase 2 of the plan. Every character is published as a versioned USD package
that Blender shots and Orrun FX both read. Layers are separate, so a look or
groom fix reaches every shot without re-animating.

```
<packages folder>/
  HeroA/
    versions.json          every publish: number, date, note, breaking changes, fingerprint
    hero_a_v001/
      hero_a.usda          root: sublayers below, variant sets "lod" and "outfit", measurements
      geo.usda             meshes in metres, Z up, rest pose; UVs as primvars:st; collision proxy
      rig.usda             UsdSkel skeleton, skin weights (up to 8 per vertex), blend shapes
      looks.usda           materials (UsdPreviewSurface for now) and lookdev controls
      groom.usda           hair guide curves (BasisCurves)
```

## What is in it

| Prim | Contents |
|---|---|
| `/HeroA` | `SkelRoot`. `insideout:format`, `insideout:version`, `insideout:source`, `insideout:measure:*` (height_cm, mass_kg, bmi, age_years) for the Orrun FX pattern maker. |
| `/HeroA/Geo/<Mesh>` | One mesh per skinned Blender mesh (lookdev helper meshes are left out, they are rebuilt from the controls). `insideout:blenderName` keeps the original name. Several materials become `GeomSubset`s. |
| `/HeroA/Geo/<Body>_Proxy` | The collision body for cloth and hair: `purpose = "proxy"`, `insideout:collider = true`. It inherits the body, so it costs nothing on disk and skins with it. |
| `/HeroA/Skel` | Joints as slash paths of sanitised bone names, parents first; `bindTransforms` and `restTransforms` in world space; `insideout:jointNames` keeps Blender's bone names. |
| `/HeroA/Looks` | One `Material` per Blender material, plus `insideout:nb_*` lookdev controls (wet, sweat, pores...). |
| `/HeroA/Groom/<Curves>` | Linear `BasisCurves` with widths, from Blender hair curves on the character. |

## Versions

Each publish writes a new `<name>_vNNN` folder and never touches older ones,
because shots pin a version. `versions.json` records a fingerprint (topology
hash, bone names, face-shape names). A new version that removes or renames a
bone or face shape, or changes topology, is listed as breaking. With "Allow
breaking changes" off (the default in the UI, `--strict` on the command line)
such a version is refused.

Writing is atomic: a version folder appears under its real name only when all
its files are written.

## Publishing

- In Blender: the Publish button (Rig tab, the title row, or the Skin tab for CC4 characters).
- Headless: `blender -b char.blend --python tools/io_headless.py -- publish --rig HeroA --out /path/to/usd --note "new brows"`

## How it is checked

- `tests/unit/test_usd_package.py` opens packages with Pixar's USD library (usd-core): composition, mesh round trip, blend shapes, material binding, the proxy, and UsdSkel skinning against our own linear blend skinning for a bent joint.
- `tests/blender/test_package.py` publishes real InsideOut and CC4 characters, re-imports the package with Blender's USD importer (same vertex count, 104 bones, 1.63 m tall, Z up), and checks that Pixar's skinning leaves the real body unchanged at its bind pose.

## Not yet

Materials are UsdPreviewSurface with the base values; OpenPBR / MaterialX
networks and UDIM texture sets come with the texture stack (phase 3). LOD and
outfit variant sets exist with one variant each.
