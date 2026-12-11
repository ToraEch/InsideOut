# SPDX-License-Identifier: GPL-3.0-or-later
"""Open Blender's UI with InsideOut and save screenshots of the Character workspace.

    blender --factory-startup --python tools/ui_screenshots.py -- <out_dir>

Needs a desktop session (it opens a real window), then quits by itself."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bpy  # noqa: E402

import insideout  # noqa: E402

OUT = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else os.path.join(ROOT, "screenshots")
os.makedirs(OUT, exist_ok=True)
insideout.register()

STEPS = []


def step(fn):
    STEPS.append(fn)
    return fn


def _win():
    return bpy.context.window_manager.windows[0]


def _view3d():
    scr = _win().screen
    return max((a for a in scr.areas if a.type == 'VIEW_3D'), key=lambda a: a.width * a.height)


def _shot(name):
    w = _win()
    with bpy.context.temp_override(window=w, screen=w.screen):
        bpy.ops.screen.screenshot(filepath=os.path.join(OUT, name + ".png"))
    print("INSIDEOUT screenshot", name)


def _rig():
    return bpy.data.objects.get("Character")


@step
def open_workspace():
    w = _win()
    with bpy.context.temp_override(window=w):
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        bpy.ops.insideout.workspace_open()


@step
def create():
    w = _win()
    a = _view3d()
    with bpy.context.temp_override(window=w, area=a, region=[r for r in a.regions if r.type == 'WINDOW'][0]):
        bpy.ops.insideout.character_add(name="Character")
        sp = a.spaces.active
        sp.shading.type = 'SOLID'
        sp.shading.light = 'STUDIO'
        sp.shading.color_type = 'MATERIAL'
        sp.overlay.show_floor = True
        r3d = sp.region_3d
        r3d.view_perspective = 'PERSP'
        bpy.ops.view3d.view_axis(type='FRONT')
        bpy.ops.view3d.view_selected()
    rig = _rig()
    rig.data.display_type = 'WIRE'
    rig.show_in_front = False
    rig.hide_viewport = False


@step
def body_tab():
    rig = _rig()
    rig.insideout.tab = "BODY"
    rig.insideout.params["muscle"].uni = 0.7
    rig.insideout.params["weight"].uni = 0.45


@step
def shot_body():
    _shot("01_body_tab")


@step
def face_tab():
    rig = _rig()
    rig.insideout.tab = "FACE"
    a = _view3d()
    with bpy.context.temp_override(window=_win(), area=a, region=[r for r in a.regions if r.type == 'WINDOW'][0]):
        bpy.ops.view3d.view_axis(type='FRONT')
    rig.insideout.params["nose-hump-incr"].bi = 0.5


@step
def shot_face():
    _shot("02_face_tab")


@step
def search():
    rig = _rig()
    rig.insideout.tab = "BODY"
    rig.insideout.search = "arm"


@step
def shot_search():
    _shot("03_search_arm")


@step
def rig_tab():
    rig = _rig()
    rig.insideout.search = ""
    rig.insideout.tab = "RIG"
    w = _win()
    a = _view3d()
    with bpy.context.temp_override(window=w, area=a, active_object=rig, object=rig):
        bpy.ops.insideout.pose_test(pose="SQUAT")
        bpy.ops.view3d.view_axis(type='RIGHT')


@step
def shot_rig():
    _shot("04_rig_squat")


@step
def lifestyle():
    _rig().insideout.tab = "HEALTH"


@step
def shot_lifestyle():
    _shot("05_lifestyle_planned")


@step
def done():
    bpy.ops.wm.quit_blender()


def _tick():
    if not STEPS:
        return None
    fn = STEPS.pop(0)
    try:
        fn()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("INSIDEOUT step failed", fn.__name__, e)
    return 1.0


bpy.app.timers.register(_tick, first_interval=2.0)
