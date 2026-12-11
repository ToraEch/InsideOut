# SPDX-License-Identifier: GPL-3.0-or-later
"""Publish the generic base body (default sliders, no film content) as a sample USD package.

    python tools/sample_package.py out_dir        # needs bpy and the baked base data

Used by Orrun FX to test its character importer and mesh colliders."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bpy  # noqa: E402

import insideout  # noqa: E402
from insideout.wrap import package  # noqa: E402


def main(out):
    insideout.register()
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.insideout.character_add(name="BaseBody")
    rig = bpy.context.view_layer.objects.active
    pub = package.publish(rig, out, note="generic InsideOut base body, default sliders (Anny, Apache-2.0 / CC0 data)")
    print(pub.path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sample_usd")
