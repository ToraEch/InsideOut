# SPDX-License-Identifier: GPL-3.0-or-later
"""Operators for the Character workspace."""
import math
import os

import bpy
from mathutils import Matrix

from ..base import builder
from ..core import poses, presets


def _char_poll(context):
    return builder.active_character(context) is not None


def _values(char):
    return {p.name: (p.uni if p.kind == 'PHENOTYPE' else p.bi) for p in char.params}


def _set_values(rig, values):
    char = rig.insideout
    values = _mirror_values(char, values)
    char.mute_updates = True
    try:
        for k, v in values.items():
            it = char.params.get(k)
            if it is None:
                continue
            if it.kind == 'PHENOTYPE':
                it.uni = v
            else:
                it.bi = v
    finally:
        char.mute_updates = False
    builder.apply_shape(rig, refit_rig=True)


def _partner(name):
    if name.startswith("l-"):
        return "r-" + name[2:]
    if name.startswith("r-"):
        return "l-" + name[2:]
    return None


def _mirror_values(char, values):
    """With symmetry on, a left/right pair moves together: both sides get the value,
    and a lock on either side keeps both still."""
    if not char.symmetric:
        return values
    out = {}
    for k, v in values.items():
        other = _partner(k)
        if other is None:
            out[k] = v
            continue
        a, b = char.params.get(k), char.params.get(other)
        if (a is not None and a.locked) or (b is not None and b.locked):
            continue
        if k.startswith("r-") and other in values:
            continue  # the left side's value wins
        out[k] = v
        if b is not None:
            out[other] = v
    return out


def _group_keys(char, tab, group):
    keys = set()
    for s in builder.sliders(char.symmetric):
        if s.tab == tab and (not group or s.group == group):
            keys.update(s.params)
    return keys


class IO_OT_character_add(bpy.types.Operator):
    """Create a new character on the InsideOut base body"""
    bl_idname = "insideout.character_add"
    bl_label = "New Character"
    bl_options = {'REGISTER', 'UNDO'}

    name: bpy.props.StringProperty(name="Name", default="Character")

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def execute(self, context):
        if not builder.base_available():
            self.report({'ERROR'}, "Base body data missing: run tools/bake_anny_base.py (see docs/ANNY_BASE.md)")
            return {'CANCELLED'}
        rig = builder.create_character(context, self.name, location=context.scene.cursor.location.copy())
        for o in context.selected_objects:
            o.select_set(False)
        context.view_layer.objects.active = rig
        rig.select_set(True)
        self.report({'INFO'}, f"Created {rig.name}: {rig.insideout.height_cm:.0f} cm, {rig.insideout.mass_kg:.0f} kg")
        return {'FINISHED'}


class IO_OT_reset(bpy.types.Operator):
    """Reset sliders to their defaults (one group, or the whole tab)"""
    bl_idname = "insideout.reset"
    bl_label = "Reset"
    bl_options = {'REGISTER', 'UNDO'}

    group: bpy.props.StringProperty(default="")
    all_tabs: bpy.props.BoolProperty(default=False)

    poll = classmethod(lambda cls, c: _char_poll(c))

    def execute(self, context):
        rig = builder.active_character(context)
        char = rig.insideout
        if self.all_tabs:
            keys = {p.name for p in char.params}
        else:
            keys = _group_keys(char, char.tab, self.group)
        vals = {}
        for k in keys:
            it = char.params.get(k)
            if it is None or it.locked:
                continue
            vals[k] = (1.0 / 3.0 if k in ("african", "asian", "caucasian") else 0.5) if it.kind == 'PHENOTYPE' else 0.0
        _set_values(rig, vals)
        return {'FINISHED'}


class IO_OT_randomise(bpy.types.Operator):
    """Randomise unlocked sliders around their current values"""
    bl_idname = "insideout.randomise"
    bl_label = "Randomise"
    bl_options = {'REGISTER', 'UNDO'}

    group: bpy.props.StringProperty(default="")
    amount: bpy.props.FloatProperty(name="Amount", min=0.0, max=1.0, default=0.35, subtype='FACTOR')
    seed: bpy.props.IntProperty(name="Seed", default=0, min=0)
    keep_sex_age: bpy.props.BoolProperty(name="Keep sex and age", default=True)

    poll = classmethod(lambda cls, c: _char_poll(c))

    def invoke(self, context, event):
        char = builder.active_character(context).insideout
        self.amount = char.random_amount
        char.random_seed += 1
        self.seed = char.random_seed
        return self.execute(context)

    def execute(self, context):
        rig = builder.active_character(context)
        char = rig.insideout
        vals = _values(char)
        kinds = {p.name: p.kind for p in char.params}
        locked = {p.name for p in char.params if p.locked}
        if self.keep_sex_age:
            locked |= {"gender", "age"}
        only = _group_keys(char, char.tab, self.group) if self.group else _group_keys(char, char.tab, "")
        _set_values(rig, presets.randomise(vals, kinds, self.amount, self.seed, locked, only))
        return {'FINISHED'}


class IO_OT_refit_rig(bpy.types.Operator):
    """Refit the skeleton to the current body shape"""
    bl_idname = "insideout.refit_rig"
    bl_label = "Refit Skeleton"
    bl_options = {'REGISTER', 'UNDO'}

    poll = classmethod(lambda cls, c: _char_poll(c) and c.mode == 'OBJECT')

    def execute(self, context):
        builder.refit_rig(builder.active_character(context))
        return {'FINISHED'}


def apply_pose(rig, pose_id):
    for pb in rig.pose.bones:
        pb.rotation_mode = 'QUATERNION'
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
    for bone, axis, deg in poses.pose(pose_id)[3]:
        pb = rig.pose.bones.get(bone)
        if pb is None:
            continue
        m = pb.bone.matrix_local.to_3x3()
        r = Matrix.Rotation(math.radians(deg), 3, axis)
        pb.rotation_quaternion = (m.inverted() @ r @ m).to_quaternion()
    rig.insideout.pose_test = pose_id
    ground(rig)


def ground(rig):
    """Move the root so the lowest point of the posed body touches the floor (a squat must not float)."""
    body = rig.insideout.body
    root = rig.pose.bones.get("root")
    if body is None or root is None:
        return 0.0
    root.location = (0, 0, 0)
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = body.evaluated_get(dg)
    n = len(ev.data.vertices)
    import numpy as np
    co = np.empty(n * 3, np.float32)
    ev.data.vertices.foreach_get("co", co)
    # body vertices are in rig space (parented, identity) -> lowest point relative to the rig origin
    dz = -float(co.reshape(-1, 3)[:, 2].min())
    if abs(dz) < 1e-4:
        return 0.0
    m = root.bone.matrix_local.to_3x3()
    from mathutils import Vector
    root.location = m.inverted() @ Vector((0.0, 0.0, dz))
    return dz


class IO_OT_pose_test(bpy.types.Operator):
    """Put the character in a test pose to check deformation"""
    bl_idname = "insideout.pose_test"
    bl_label = "Pose Test"
    bl_options = {'REGISTER', 'UNDO'}

    pose: bpy.props.EnumProperty(items=[(p[0], p[1], "", p[2], i) for i, p in enumerate(poses.POSES)])

    poll = classmethod(lambda cls, c: _char_poll(c))

    def execute(self, context):
        rig = builder.active_character(context)
        if rig.insideout.rig_dirty and context.mode == 'OBJECT':
            builder.refit_rig(rig)
        apply_pose(rig, self.pose)
        screen = getattr(context, "screen", None)
        if screen is not None and not bpy.app.background:
            from . import workspace  # keep the close-up on the posed head
            _, closeups = workspace.view_areas(screen)
            if closeups:
                context.view_layer.update()
                workspace.frame(screen, rig, "FACE" if rig.insideout.tab == "FACE" else "BODY", closeups_only=True)
        return {'FINISHED'}


class IO_OT_preset_save(bpy.types.Operator):
    """Save the body sliders as a JSON preset"""
    bl_idname = "insideout.preset_save"
    bl_label = "Save Body Preset"

    filepath: bpy.props.StringProperty(subtype='FILE_PATH')
    filter_glob: bpy.props.StringProperty(default="*.json", options={'HIDDEN'})

    poll = classmethod(lambda cls, c: _char_poll(c))

    def invoke(self, context, event):
        self.filepath = builder.active_character(context).name + "_body.json"
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        rig = builder.active_character(context)
        presets.save(self.filepath, _values(rig.insideout), rig.name)
        self.report({'INFO'}, f"Saved {os.path.basename(self.filepath)}")
        return {'FINISHED'}


class IO_OT_preset_load(bpy.types.Operator):
    """Load body sliders from a JSON preset"""
    bl_idname = "insideout.preset_load"
    bl_label = "Load Body Preset"
    bl_options = {'REGISTER', 'UNDO'}

    filepath: bpy.props.StringProperty(subtype='FILE_PATH')
    filter_glob: bpy.props.StringProperty(default="*.json", options={'HIDDEN'})

    poll = classmethod(lambda cls, c: _char_poll(c))

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        try:
            vals = presets.load(self.filepath)
        except (OSError, ValueError) as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        _set_values(builder.active_character(context), vals)
        return {'FINISHED'}


class IO_OT_floating_editor(bpy.types.Operator):
    """Open the slider editor in its own window (drag it to a second monitor)"""
    bl_idname = "insideout.floating_editor"
    bl_label = "Open Floating Editor"

    def execute(self, context):
        bpy.ops.wm.window_new()
        win = context.window_manager.windows[-1]
        area = max(win.screen.areas, key=lambda a: a.width * a.height)
        area.ui_type = 'VIEW_3D'
        space = area.spaces.active
        space.show_region_ui = True
        space.show_region_toolbar = False
        space.overlay.show_overlays = True
        return {'FINISHED'}


CLASSES = (IO_OT_character_add, IO_OT_reset, IO_OT_randomise, IO_OT_refit_rig, IO_OT_pose_test,
           IO_OT_preset_save, IO_OT_preset_load, IO_OT_floating_editor)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
