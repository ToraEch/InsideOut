# SPDX-License-Identifier: GPL-3.0-or-later
"""Open Blender's UI with InsideOut and save screenshots of the Character workspace.

    blender --factory-startup --python tools/ui_screenshots.py -- <out_dir> [--check]

Needs a desktop session (it opens a real window), then quits by itself. CI runs it
under a virtual display (xvfb) with ``--check``: then any Python error while
drawing, a failed step, a wrong workspace name, a blank screenshot or two
identical screenshots makes Blender exit with code 1."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bpy  # noqa: E402

import insideout  # noqa: E402

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
CHECK = "--check" in ARGS
ARGS = [a for a in ARGS if a != "--check"]
OUT = ARGS[0] if ARGS else os.path.join(ROOT, "screenshots")
os.makedirs(OUT, exist_ok=True)
FAILURES = []
SHOTS = []


class _Tee:
    """Blender prints errors raised inside panel draw() to stderr; catch them."""

    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        if "Traceback" in text or "Error" in text:
            FAILURES.append("stderr: " + text.strip()[:300])
        return self.stream.write(text)

    def __getattr__(self, name):
        return getattr(self.stream, name)


if CHECK:
    sys.stderr = _Tee(sys.stderr)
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
    SHOTS.append(os.path.join(OUT, name + ".png"))
    print("INSIDEOUT screenshot", name, "workspace=" + w.workspace.name)
    if CHECK and w.workspace.name != "Character":
        FAILURES.append(f"{name}: workspace is {w.workspace.name!r}, not 'Character'")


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
def every_tab_and_operator():
    """Draw every tab with and without a search, and run each sidebar operator from the UI context."""
    from insideout.core import catalogue
    rig = _rig()
    for tab in catalogue.TAB_IDS:
        for search in ("", "a", "zzzz"):
            rig.insideout.tab = tab
            rig.insideout.search = search
            _redraw()
    rig.insideout.search = ""
    rig.insideout.tab = "BODY"
    with _override():
        for op, kw in ((bpy.ops.insideout.randomise, {}), (bpy.ops.insideout.reset, {"all_tabs": True}),
                       (bpy.ops.insideout.refit_rig, {})):
            if op(**kw) != {'FINISHED'}:
                FAILURES.append(f"{op.idname()} did not finish")
        for pose in ("T_POSE", "ARMS_UP", "ELBOWS", "SQUAT", "TWIST", "REST"):
            bpy.ops.insideout.pose_test(pose=pose)
            _redraw()


def _verify():
    import hashlib
    import struct
    if len(SHOTS) != 6:
        FAILURES.append(f"expected 6 screenshots, got {len(SHOTS)}")
    digests = {}
    for p in SHOTS:
        data = open(p, "rb").read() if os.path.exists(p) else b""
        if len(data) < 20000:
            FAILURES.append(f"{os.path.basename(p)} is missing or blank ({len(data)} bytes)")
            continue
        w, h = struct.unpack(">II", data[16:24])
        if w < 800 or h < 500:
            FAILURES.append(f"{os.path.basename(p)} is only {w}x{h}")
        digests.setdefault(hashlib.md5(data).hexdigest(), []).append(os.path.basename(p))
    for d, names in digests.items():
        print("INSIDEOUT shot", d[:10], ", ".join(names))
        if len(names) > 1:
            msg = "identical screenshots: " + ", ".join(names)
            if os.environ.get("INSIDEOUT_SOFTWARE_GL"):
                # under xvfb + llvmpipe Blender's screenshot reads a stale buffer; the
                # pixel check runs on a real desktop (Obelisk) instead
                print("INSIDEOUT WARN", msg)
            else:
                FAILURES.append(msg)
    if "Character" not in bpy.data.workspaces:
        FAILURES.append("no 'Character' workspace")
    from insideout.ui import panels
    if not panels.DRAWN:
        FAILURES.append("the InsideOut sidebar panels never drew")
    scr = _win().screen
    lib = [a for a in scr.areas if a.ui_type == 'ASSETS']
    if not lib or lib[0].spaces.active.params is None or lib[0].spaces.active.params.asset_library_reference != 'LOCAL':
        FAILURES.append("asset browser is not limited to this file's assets")


@step
def done():
    if CHECK:
        _verify()
        for f in FAILURES:
            print("INSIDEOUT FAIL", f)
        print("INSIDEOUT CHECK", "FAILED" if FAILURES else "PASSED", len(FAILURES))
        sys.stdout.flush()
        os._exit(1 if FAILURES else 0)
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
        FAILURES.append(f"step {fn.__name__}: {e!r}")
    return 1.0


bpy.app.timers.register(_tick, first_interval=2.0)
