# Architecture

```
insideout/
  core/        pure Python + numpy (unit tested without Blender)
    anny_eval.py   rebuilds any Anny body from the baked data (matches Anny to 1e-5 m)
    catalogue.py   raw labels -> named, grouped sliders; tabs; search; symmetry
    measure.py     height, volume -> mass, BMI, age in years
    presets.py     JSON body presets, seeded randomise with locks
    poses.py       pose-test library (armature-space rotations)
    licenses.py    fail-closed licence verdicts for AI models
    roadmap.py     planned slider sets for tabs not built yet
  base/builder.py  bpy: mesh, UVs, skeleton, skin weights; reshape and refit
  props.py         obj.insideout: every parameter, symmetry, readouts, debounced updates
  ui/              operators, sidebar panels, Character workspace, pose strip in the Timeline
  wrap/film.py     loads the film tool scripts and exposes them as operators
  film_tools/      the film lookdev/groom/texture/nb_gen scripts, unchanged apart from scrubbing
  cli.py           headless commands (tools/io_headless.py)
tools/             bake_anny_base.py, build_extension.py, io_headless.py
tests/unit         core tests (numpy only)
tests/blender      bpy tests, incl. a synthetic CC4 stand-in for the lookdev gate
```

## Data flow while shaping

1. A slider changes one parameter (`SliderParam.uni` or `.bi`); with symmetry
   on, its left/right twin follows.
2. `props._schedule` reshapes at once: `AnnyBase.rest_vertices` (~25 ms for
   13,718 vertices) is written to the mesh with `foreach_set`, feet kept on Z=0,
   and the readouts update.
3. The skeleton refit needs Edit Mode, so it is debounced (0.6 s after the last
   change, configurable). The Armature modifier at rest deforms nothing, so the
   body is always correct while the bones catch up.

## Film tool wrapping

The scripts are imported as they are, from the bundled copy or from a folder set
in the add-on preferences. The wrapper only adds what a repeatable button needs:

* `prepare_cc4`: Blender 5.3 hides *Subsurface IOR* unless the Principled BSDF
  already uses Random Walk (Skin); the script sets that method after it writes
  the IOR, so it is set first.
* `clear_groom`: the groom script expects a fresh file; on a rerun its brow
  step deletes a material still used by earlier strands. Old strands are removed
  before a rebuild.

## Coordinates

Anny space is Z up, -Y front, metres, the character's left on +X. The rest
pose is an A-pose. CC4 characters stay in their own centimetre space inside a
0.01-scaled armature.
