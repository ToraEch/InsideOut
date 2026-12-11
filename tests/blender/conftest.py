# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender tests run on the ``bpy`` wheel (Blender as a Python module, headless)."""
import os
import sys

import pytest

bpy = pytest.importorskip("bpy")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="session", autouse=True)
def addon():
    import insideout
    insideout.register()
    yield insideout
    insideout.unregister()


@pytest.fixture(autouse=True)
def clean_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)
    for coll in (bpy.data.meshes, bpy.data.armatures, bpy.data.curves, bpy.data.hair_curves, bpy.data.materials,
                 bpy.data.node_groups, bpy.data.images):
        for d in list(coll):
            coll.remove(d)
    yield


@pytest.fixture
def ctx():
    return bpy.context
