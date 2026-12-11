# SPDX-License-Identifier: GPL-3.0-or-later
"""The Character workspace: library left, viewport centre, sliders right,
pose-test strip at the bottom. Built from Blender's own editors so it stays
themeable, undoable and searchable with F3."""
import bpy

WORKSPACE = "Character"

# Layout plan (pure data, unit tested): how the duplicated Layout screen is changed.
LAYOUT = {
    "library": {"split_from": "VIEW_3D", "direction": 'VERTICAL', "factor": 0.20, "ui_type": 'ASSETS'},
    "viewport": {"sidebar": True, "toolbar": False, "category": "InsideOut", "shading": 'MATERIAL'},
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
    return view


class IO_OT_workspace_open(bpy.types.Operator):
    """Open the Character workspace (created on first use)"""
    bl_idname = "insideout.workspace_open"
    bl_label = "Character Workspace"

    def execute(self, context):
        ws = bpy.data.workspaces.get(WORKSPACE)
        if ws is not None:
            context.window.workspace = ws
            return {'FINISHED'}
        base_ws = bpy.data.workspaces.get("Layout") or context.workspace
        context.window.workspace = base_ws
        with context.temp_override(workspace=base_ws):
            bpy.ops.workspace.duplicate()
        ws = context.window.workspace
        ws.name = WORKSPACE
        bpy.app.timers.register(lambda: _finish(context.window, ws), first_interval=0.05)
        return {'FINISHED'}


def _finish(window, ws):
    try:
        configure(window, window.screen)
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
