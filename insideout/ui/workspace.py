# SPDX-License-Identifier: GPL-3.0-or-later
"""The Character workspace: library left, viewport centre, sliders right,
pose-test strip at the bottom. Built from Blender's own editors so it stays
themeable, undoable and searchable with F3."""
import bpy

WORKSPACE = "Character"

# Layout plan (pure data, unit tested): how the duplicated Layout screen is changed.
LAYOUT = {
    "library": {"split_from": "VIEW_3D", "direction": 'VERTICAL', "factor": 0.14, "ui_type": 'ASSETS',
                "asset_library": 'LOCAL'},
    # the sliders live in the Properties editor's Tool tab, a column wider than the sidebar can be
    "viewport": {"sidebar": False, "toolbar": False, "category": "InsideOut", "shading": 'MATERIAL'},
    "sliders": {"area": 'PROPERTIES', "context": 'TOOL', "absorbs": 'OUTLINER'},
    "closeup": {"split_from": 'PROPERTIES', "direction": 'HORIZONTAL', "factor": 0.62, "ui_type": 'VIEW_3D'},
    "bottom": {"ui_type": 'TIMELINE'},
}


def _biggest(screen, kind):
    areas = [a for a in screen.areas if a.type == kind]
    return max(areas, key=lambda a: a.width * a.height) if areas else None


def configure(window, screen):
    """Shape an existing screen into the Character layout. Returns the 3D area."""
    view = _biggest(screen, 'VIEW_3D')
    if view is None:
        return None
    if not any(a.ui_type == 'ASSETS' for a in screen.areas):
        lib = LAYOUT["library"]
        before = set(screen.areas[:])
        with bpy.context.temp_override(window=window, screen=screen, area=view,
                                       region=next(r for r in view.regions if r.type == 'WINDOW')):
            bpy.ops.screen.area_split(direction=lib["direction"], factor=lib["factor"])
        new = [a for a in screen.areas if a not in before]
        # the new area may be either side; put the library on the left
        if new:
            left = min((view, new[0]), key=lambda a: a.x)
            left.ui_type = lib["ui_type"]
            view = new[0] if left is view else view
            try:  # only this file's assets: the user's own libraries do not belong in a character library
                left.spaces.active.params.asset_library_reference = lib["asset_library"]
            except (AttributeError, TypeError):
                pass
    space = view.spaces.active
    vp = LAYOUT["viewport"]
    space.show_region_ui = vp["sidebar"]
    space.show_region_toolbar = vp["toolbar"]
    try:
        space.shading.type = vp["shading"]
    except TypeError:
        pass
    for r in view.regions:
        if r.type == 'UI' and hasattr(r, "active_panel_category"):
            try:
                r.active_panel_category = vp["category"]
            except (AttributeError, TypeError):
                pass
    for a in screen.areas:
        if a.type == 'DOPESHEET_EDITOR' and a.y < view.y:
            a.ui_type = LAYOUT["bottom"]["ui_type"]
    _right_column(window, screen)
    _set_library(screen)
    return view


def _right_column(window, screen):
    """Outliner goes, Properties (Tool tab, our wide slider column) fills the right column,
    and a face close-up view is split off its top."""
    sl = LAYOUT["sliders"]
    props = _biggest(screen, sl["area"])
    if props is None:
        return
    for a in list(screen.areas):
        if a.type == sl["absorbs"] and abs(a.x - props.x) < 4:
            try:
                with bpy.context.temp_override(window=window, screen=screen, area=a):
                    bpy.ops.screen.area_close()
            except RuntimeError:
                a.ui_type = 'PROPERTIES'
    props = _biggest(screen, sl["area"])
    try:
        props.spaces.active.context = sl["context"]
    except TypeError:
        pass
    if any(a.type == 'VIEW_3D' and abs(a.x - props.x) < 4 for a in screen.areas):
        return
    cu = LAYOUT["closeup"]
    before = set(screen.areas[:])
    with bpy.context.temp_override(window=window, screen=screen, area=props,
                                   region=next(r for r in props.regions if r.type == 'WINDOW')):
        bpy.ops.screen.area_split(direction=cu["direction"], factor=cu["factor"])
    new = [a for a in screen.areas if a not in before]
    if not new:
        return
    top = max((props, new[0]), key=lambda a: a.y)
    top.ui_type = cu["ui_type"]
    bottom = new[0] if top is props else props
    bottom.ui_type = 'PROPERTIES'
    try:
        bottom.spaces.active.context = sl["context"]
    except TypeError:
        pass
    sp = top.spaces.active
    sp.show_region_ui = False
    sp.show_region_toolbar = False
    sp.show_region_header = False
    sp.overlay.show_floor = False
    sp.overlay.show_axis_x = sp.overlay.show_axis_y = False
    sp.overlay.show_bones = False  # no bone tips poking through the face
    sp.overlay.show_extras = False
    sp.shading.type = 'SOLID'
    sp.shading.color_type = 'MATERIAL'


def _set_library(screen, tries=20):
    """Show only this file's assets. The browser's params exist only after its first draw,
    so keep trying for a couple of seconds."""
    lib = LAYOUT["library"]
    for a in screen.areas:
        if a.ui_type == lib["ui_type"]:
            params = getattr(a.spaces.active, "params", None)
            if params is None:
                if tries > 0:
                    bpy.app.timers.register(lambda: _set_library(screen, tries - 1), first_interval=0.1)
                return None
            try:
                params.asset_library_reference = lib["asset_library"]
                a.tag_redraw()
            except (AttributeError, TypeError):
                pass
    return None


def view_areas(screen):
    """(main 3D view, [close-up 3D views]) of a screen."""
    views = [a for a in screen.areas if a.type == 'VIEW_3D']
    if not views:
        return None, []
    main = max(views, key=lambda a: a.width * a.height)
    return main, [a for a in views if a is not main and a.width < main.width * 0.6]


def frame(screen, rig, mode="BODY", closeups_only=False):
    """Frame the character: the main view on the body or the head, close-ups on the head."""
    from mathutils import Euler, Vector
    if rig is None or screen is None:
        return
    char = rig.insideout
    height = max(char.height_cm / 100.0, 0.5)
    head = rig.pose.bones.get("head")  # posed, so the close-up follows a squat or a twist
    head_pt = rig.matrix_world @ (head.head + Vector((0, 0, 0.09))) if head else \
        rig.matrix_world @ Vector((0, 0, height * 0.9))
    body_pt = rig.matrix_world @ Vector((0, 0, height * 0.5))
    front = Euler((1.5708, 0.0, 0.0)).to_quaternion()
    main, closeups = view_areas(screen)

    def aim(area, loc, dist):
        r3d = area.spaces.active.region_3d
        r3d.view_rotation = front
        r3d.view_location = loc
        r3d.view_distance = dist
        r3d.view_perspective = 'PERSP'
        area.tag_redraw()

    if main is not None and not closeups_only:
        if mode == "FACE":
            aim(main, head_pt, 0.75)
        else:
            aim(main, body_pt, height * 1.9)
    for a in closeups:  # the close-up shows what the main view does not
        if mode == "FACE":
            aim(a, body_pt, height * 2.2)
        else:
            aim(a, head_pt, 0.62)


class IO_OT_workspace_open(bpy.types.Operator):
    """Open the Character workspace (created on first use)"""
    bl_idname = "insideout.workspace_open"
    bl_label = "Character Workspace"

    def execute(self, context):
        ws = bpy.data.workspaces.get(WORKSPACE)
        if ws is not None:
            context.window.workspace = ws
            return {'FINISHED'}
        # Duplicate the current workspace (from Layout when possible). The switch to the copy is only
        # done by Blender on the next event loop, so renaming and layout happen in a timer afterwards:
        # switching workspaces twice in one call, or renaming before the switch, crashed Blender 5.3.
        before = set(bpy.data.workspaces.keys())
        bpy.ops.workspace.duplicate()
        window = context.window
        bpy.app.timers.register(lambda: _finish(window, before), first_interval=0.1)
        return {'FINISHED'}


def _finish(window, before):
    new = [w for w in bpy.data.workspaces if w.name not in before]
    if not new:
        return 0.1  # the duplicate is not there yet
    ws = new[0]
    if window.workspace != ws:
        return 0.1  # wait for Blender to finish switching
    try:
        ws.name = WORKSPACE
        view = configure(window, window.screen)
        from ..base import builder
        rig = builder.active_character()
        if view is not None and rig is not None:
            frame(window.screen, rig, "BODY")
    except Exception as e:  # never break the UI over layout cosmetics
        print("InsideOut: workspace layout skipped:", e)
    return None


def _menu(self, context):
    self.layout.operator(IO_OT_workspace_open.bl_idname, icon='OUTLINER_OB_ARMATURE')


CLASSES = (IO_OT_workspace_open,)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.TOPBAR_MT_window.append(_menu)


def unregister():
    bpy.types.TOPBAR_MT_window.remove(_menu)
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
