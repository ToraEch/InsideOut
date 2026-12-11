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


def _redraw():
    w = _win()
    for a in w.screen.areas:
        a.tag_redraw()
    with bpy.context.temp_override(window=w, screen=w.screen):
        bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=1)


def _override(area=None):
    w = _win()
    a = area or _view3d()
    region = next(r for r in a.regions if r.type == 'WINDOW')
    return bpy.context.temp_override(window=w, screen=w.screen, area=a, region=region)


def _shot(name):
    _redraw()
    w = _win()
    with bpy.context.temp_override(window=w, screen=w.screen):
        bpy.ops.screen.screenshot(filepath=os.path.join(OUT, name + ".png"))
    print("INSIDEOUT screenshot", name, "workspace=" + w.workspace.name)


def _rig():
    return bpy.data.objects.get("Character")


@step
def open_workspace():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    with bpy.context.temp_override(window=_win()):
        bpy.ops.insideout.workspace_open()


@step
def wait_workspace():
    """The workspace is finished in a timer; nothing to do but give it a tick."""


@step
def create():
    with _override():
        bpy.ops.insideout.character_add(name="Character")
    sp = _view3d().spaces.active
    sp.shading.type = 'SOLID'
    sp.shading.light = 'STUDIO'
    sp.shading.color_type = 'MATERIAL'
    rig = _rig()
    rig.data.display_type = 'WIRE'
    rig.show_in_front = False
    from insideout.ui import workspace
    workspace.frame(_win().screen, rig, "BODY")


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
    with _override():
        rig.insideout.tab = "FACE"
    from insideout.ui import workspace
    workspace.frame(_win().screen, rig, "FACE")
    rig.insideout.params["nose-hump-incr"].bi = 0.5


@step
def shot_face():
    _shot("02_face_tab")


@step
def search():
    rig = _rig()
    rig.insideout.tab = "BODY"
    rig.insideout.search = "arm"
    from insideout.ui import workspace
    workspace.frame(_win().screen, rig, "BODY")


@step
def shot_search():
    _shot("03_search_arm")


@step
def rig_tab():
    rig = _rig()
    rig.insideout.search = ""
    rig.insideout.tab = "RIG"
    with _override():
        bpy.context.view_layer.objects.active = rig
        bpy.ops.insideout.pose_test(pose="SQUAT")
        bpy.ops.view3d.view_axis(type='RIGHT')


@step
def shot_rig():
    _shot("04_rig_squat")


@step
def lifestyle():
    rig = _rig()
    with _override():
        bpy.ops.insideout.pose_test(pose="REST")
        bpy.ops.view3d.view_axis(type='FRONT')
    rig.insideout.tab = "HEALTH"


@step
def shot_lifestyle():
    _shot("05_lifestyle_planned")


@step
def skin_tab():
    _rig().insideout.tab = "SKIN"


@step
def shot_skin():
    _shot("06_skin_tab")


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
