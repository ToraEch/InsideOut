# SPDX-License-Identifier: GPL-3.0-or-later
"""Run inside a real Blender after installing the packaged extension:

    blender --command extension install-file -r user_default --enable dist/insideout-*.zip
    blender -b --factory-startup --python tools/package_selftest.py

Fails (exit 1) unless the installed copy, not the source tree, registers and builds a character."""
import sys

import addon_utils
import bpy

MOD = "bl_ext.user_default.insideout"
fails = []


def check(cond, msg):
    if not cond:
        fails.append(msg)
        print("INSIDEOUT FAIL", msg)


addon_utils.enable(MOD, default_set=True)
mod = sys.modules.get(MOD)
check(mod is not None, f"{MOD} did not import")
if mod is not None:
    check("user_default" in mod.__file__ and "site-packages" not in mod.__file__, f"loaded from {mod.__file__}")
    check(hasattr(bpy.ops.insideout, "character_add"), "operators not registered")
    check(bpy.ops.insideout.character_add(name="Selftest") == {'FINISHED'}, "character_add failed")
    rig = bpy.context.view_layer.objects.active
    check(rig is not None and rig.insideout.is_character, "no character made")
    if rig is not None:
        check(len(rig.insideout.body.data.vertices) == 13718, "wrong vertex count")
        check(abs(rig.insideout.height_cm - 162.6) < 0.5, f"height {rig.insideout.height_cm}")
        rig.insideout.params["age"].uni = 0.9
        check(rig.insideout.age_years > 60, "age slider has no effect")
    for name in ("nb_lookdev", "nb_groom", "texture_pass"):
        try:
            from importlib import import_module
            film = import_module(MOD + ".wrap.film")
            film.load(name)
        except Exception as e:  # noqa: BLE001
            check(False, f"film tool {name} not loadable from the package: {e!r}")
    addon_utils.disable(MOD)
    check(not hasattr(bpy.types.Object, "insideout") or "insideout" not in bpy.types.Object.bl_rna.properties,
          "properties left behind after disable")

print("INSIDEOUT PACKAGE", "FAILED" if fails else "PASSED")
sys.stdout.flush()
sys.exit(1 if fails else 0)
