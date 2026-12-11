# SPDX-License-Identifier: GPL-3.0-or-later
"""Sidebar panels of the Character workspace (View3D > Sidebar > InsideOut)."""
import bpy

from ..base import builder
from ..core import catalogue, poses, roadmap
from ..wrap import film

CATEGORY = "InsideOut"


def slider_text(char, s):
    """Slider caption; phenotypes carry their real-world meaning."""
    if s.key == "gender":
        return "Sex (male to female)"
    if s.key == "height":
        return f"Height ({char.height_cm:.0f} cm)"
    if s.key == "weight":
        return f"Body fat (BMI {char.bmi:.1f})"
    return s.label


def _draw_slider(layout, char, s, rig):
    p = char.params.get(s.params[0])
    if p is None:
        return
    row = layout.row(align=True)
    if s.key == "age":
        row.prop(char, "age_years", text="Age (years)", slider=True)
    elif p.kind == 'PHENOTYPE':
        row.prop(p, "pct_uni", text=slider_text(char, s), slider=True)
    else:
        # two-way: a plain number field, because Blender fills slider bars from the left,
        # which makes 0% look half full
        row.prop(p, "pct_bi", text=slider_text(char, s), slider=False)
    row.prop(p, "locked", text="", icon='LOCKED' if p.locked else 'UNLOCKED', emboss=False)


def _draw_groups(layout, context, rig, tab):
    char = rig.insideout
    sl = builder.sliders(char.symmetric)
    gs = catalogue.groups(sl, tab, char.search)
    if not gs:
        layout.label(text="No sliders match the search", icon='VIEWZOOM')
        return
    searching = bool(char.search)
    for g in gs:
        # search results open by default (their own panel ids, so the normal open/closed state is kept)
        pid = f"io_{tab}_{g.name}" + ("_found" if searching else "")
        header, body = layout.panel(pid, default_closed=not searching and g.name not in ("Shape", "Head", "Chest"))
        hr = header.row(align=True)
        hr.label(text=f"{g.name}", icon=g.icon)
        sub = hr.row(align=True)
        sub.alignment = 'RIGHT'
        sub.label(text=str(len(g.sliders)))
        op = sub.operator("insideout.randomise", text="", icon='FILE_REFRESH', emboss=False)
        op.group = g.name
        op = sub.operator("insideout.reset", text="", icon='LOOP_BACK', emboss=False)
        op.group = g.name
        if body is None:
            continue
        col = body.column(align=True)
        for s in g.sliders:
            _draw_slider(col, char, s, rig)


def wrap(layout, context, text, icon='NONE'):
    """Labels that wrap to the region width instead of being cut off."""
    import textwrap
    width = getattr(getattr(context, "region", None), "width", 300) or 300
    scale = bpy.context.preferences.system.ui_scale if bpy.context.preferences else 1.0
    chars = max(18, int(width / (7.0 * scale)) - 4)
    col = layout.column(align=True)
    for i, line in enumerate(textwrap.wrap(text, chars)):
        col.label(text=line, icon=icon if i == 0 else ('BLANK1' if icon != 'NONE' else 'NONE'))
    return col


def _draw_planned(layout, tab, context=None):
    phase, sets = roadmap.PLANNED[tab]
    box = layout.box()
    wrap(box, context, f"Arrives in phase {phase}. The sliders below are planned and shown greyed out.", icon='TIME')
    for name, items in sets:
        header, body = layout.panel(f"io_plan_{tab}_{name}", default_closed=False)
        header.label(text=name, icon='DOT')
        if body:
            col = body.column(align=True)
            col.enabled = False
            for it in items:
                col.label(text=it, icon='BLANK1')


class IO_PT_character(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY
    bl_label = "Character"
    bl_options = {'HIDE_HEADER'}

    def draw(self, context):
        layout = self.layout
        rig = builder.active_character(context)
        if rig is None:
            self._draw_empty(context, layout)
            return
        char = rig.insideout
        # title row
        row = layout.row(align=True)
        row.label(text=rig.name, icon='OUTLINER_OB_ARMATURE')
        sub = row.row(align=True)
        sub.alignment = 'RIGHT'
        sub.operator("insideout.preset_load", text="", icon='FILEBROWSER')
        sub.operator("insideout.preset_save", text="", icon='FILE_TICK')
        sub.operator("insideout.floating_editor", text="", icon='WINDOW')
        sub.operator("insideout.character_add", text="", icon='ADD')
        # readout strip: real units
        box = layout.box()
        r = box.row(align=True)
        r.scale_y = 0.9
        r.label(text=f"{char.height_cm:.1f} cm", icon='EMPTY_SINGLE_ARROW')
        r.label(text=f"{char.mass_kg:.1f} kg", icon='MOD_PHYSICS')
        r = box.row(align=True)
        r.scale_y = 0.9
        r.label(text=f"BMI {char.bmi:.1f}", icon='DRIVER_DISTANCE')
        r.label(text=f"{char.age_years:.0f} years", icon='TIME')
        # tab bar: icon + name in two rows; when the column is too narrow for names, icons only
        wide = (getattr(context.region, "width", 400) or 400) / max(context.preferences.system.ui_scale, 0.5) > 330
        col = layout.column(align=True)
        col.scale_y = 1.25
        ids = catalogue.TAB_IDS
        for chunk in (ids[:4], ids[4:]):
            row = col.row(align=True)
            for t in chunk:
                if wide:
                    row.prop_enum(char, "tab", t)
                else:
                    row.prop_enum(char, "tab", t, text="")
        if not wide:
            layout.label(text=dict((t[0], t[1]) for t in catalogue.TABS)[char.tab])
        if char.tab in ("BODY", "FACE", "ANATOMY"):
            row = layout.row(align=True)
            row.prop(char, "search", text="", icon='VIEWZOOM')
            row.separator()
            row.prop(char, "symmetric", text="", icon='MOD_MIRROR')
            row.operator("insideout.randomise", text="", icon='FILE_REFRESH').group = ""
            row.operator("insideout.reset", text="", icon='LOOP_BACK').group = ""


    def _draw_empty(self, context, layout):
        col = layout.column(align=True)
        col.label(text="No character selected", icon='INFO')
        col.separator()
        if not builder.base_available():
            col.label(text="Base body data is missing", icon='ERROR')
            col.label(text="Run tools/bake_anny_base.py")
        row = col.row()
        row.scale_y = 1.6
        row.operator("insideout.character_add", icon='ADD')
        chars = builder.characters(context)
        if chars:
            col.separator()
            col.label(text="In this scene:")
            for c in chars:
                col.label(text=c.name, icon='OUTLINER_OB_ARMATURE')
        rigs = [o for o in context.scene.objects if film.is_cc4_rig(o)]
        if rigs:
            col.separator()
            col.label(text="CC4 characters (lookdev in Skin tab):", icon='IMPORT')
            for o in rigs:
                col.label(text=o.name, icon='ARMATURE_DATA')


class _TabPanel:
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY
    bl_options = {'HIDE_HEADER'}
    TAB = ""

    @classmethod
    def poll(cls, context):
        rig = builder.active_character(context)
        return rig is not None and rig.insideout.tab in cls.TABS


class IO_PT_sliders(_TabPanel, bpy.types.Panel):
    bl_label = "Sliders"
    TABS = ("BODY", "FACE", "ANATOMY", "HEALTH")

    @classmethod
    def poll(cls, context):
        rig = builder.active_character(context)
        if rig is None:
            return False
        return rig.insideout.tab in cls.TABS or bool(rig.insideout.search)

    def draw(self, context):
        rig = builder.active_character(context)
        tab = rig.insideout.tab
        if tab in roadmap.PLANNED and not rig.insideout.search:
            if tab == "ANATOMY":
                _draw_groups(self.layout, context, rig, tab)
            _draw_planned(self.layout, tab, context)
            return
        _draw_groups(self.layout, context, rig, tab)


class IO_PT_rig(_TabPanel, bpy.types.Panel):
    bl_label = "Rig"
    TABS = ("RIG",)

    def draw(self, context):
        rig = builder.active_character(context)
        layout = self.layout
        col = layout.column(align=True)
        if rig.insideout.rig_dirty:
            col.label(text="Skeleton waits for a refit", icon='ERROR')
        col.operator("insideout.refit_rig", icon='BONE_DATA')
        header, body = layout.panel("io_rig_pose", default_closed=False)
        header.label(text="Pose test", icon='POSE_HLT')
        if body:
            grid = body.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            for pid, label, icon, _ in poses.POSES:
                op = grid.operator("insideout.pose_test", text=label, icon=icon,
                                   depress=rig.insideout.pose_test == pid)
                op.pose = pid
        header, body = layout.panel("io_rig_display", default_closed=True)
        header.label(text="Display", icon='HIDE_OFF')
        if body:
            body.prop(rig.data, "display_type", text="Bones")
            body.prop(rig, "show_in_front", text="Bones in front")
            body.prop(rig.data, "show_names")


class IO_PT_skin(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY
    bl_label = "Skin and lookdev"
    bl_options = {'HIDE_HEADER'}

    @classmethod
    def poll(cls, context):
        rig = builder.active_character(context)
        if rig is not None:
            return rig.insideout.tab == "SKIN"
        return film.is_cc4_rig(film.active_rig(context))

    def draw(self, context):
        layout = self.layout
        rig = film.active_rig(context)
        if film.is_cc4_rig(rig):
            self._draw_lookdev(context, layout, rig)
        else:
            wrap(layout.box(), context, "Lookdev works on CC4 characters today. InsideOut bodies get it in "
                 "phase 4.", icon='INFO')
        header, body = layout.panel("io_skin_texpass", default_closed=True)
        header.label(text="Prop texture pass", icon='TEXTURE')
        if body:
            body.label(text="Breakup, smudges, tone and micro-bump")
            body.operator("insideout.texture_pass", icon='BRUSH_DATA')
        self._draw_gen(context, layout)

    def _draw_lookdev(self, context, layout, rig):
        row = layout.row()
        row.scale_y = 1.6
        row.operator("insideout.lookdev_rebuild", icon='SHADING_RENDERED')
        header, body = layout.panel("io_ld_parts", default_closed=True)
        header.label(text="Parts", icon='MODIFIER')
        if body:
            body.prop(rig.insideout_groom, "parts", expand=True)
            body.operator("insideout.lookdev_apply", icon='PLAY')
        if not film.has_lookdev(rig):
            layout.label(text="Build the lookdev to get its controls", icon='INFO')
            return
        for group, controls in film.LOOKDEV_CONTROLS:
            if group == "Hair":
                continue
            header, body = layout.panel(f"io_ld_{group}", default_closed=group not in ("Look", "Wetness"))
            header.label(text=group)
            if body:
                col = body.column(align=True)
                for label, prop in controls:
                    if prop in rig.keys():
                        if prop == "nb_realism":
                            col.prop(rig, f'["{prop}"]', text=f"{label}: {film.REALISM_NAMES[int(rig[prop])]}")
                        elif prop == "nb_lod":
                            col.prop(rig, f'["{prop}"]', text=f"{label}: {film.LOD_NAMES[int(rig[prop])]}")
                        else:
                            col.prop(rig, f'["{prop}"]', text=label, slider=True)

    def _draw_gen(self, context, layout):
        g = context.scene.insideout_gen
        header, body = layout.panel("io_gen", default_closed=True)
        header.label(text="AI texture painting", icon='BRUSHES_ALL')
        if not body:
            return
        row = body.row(align=True)
        row.prop(g, "workflow", text="")
        row.operator("insideout.gen_refresh", text="", icon='FILE_REFRESH')
        body.prop(g, "for_shipping")
        body.prop(g, "prompt")
        body.prop(g, "negative")
        row = body.row(align=True)
        row.prop(g, "seed")
        row.prop(g, "size", text="")
        body.prop(g, "out_dir")
        row = body.row()
        row.scale_y = 1.3
        row.operator("insideout.gen_texture", icon='RENDER_STILL')
        if g.status:
            body.label(text=g.status, icon='INFO')


class IO_PT_hair(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY
    bl_label = "Hair"
    bl_options = {'HIDE_HEADER'}

    @classmethod
    def poll(cls, context):
        rig = builder.active_character(context)
        return rig is not None and rig.insideout.tab == "HAIR" or (rig is None and film.is_cc4_rig(film.active_rig(context)))

    def draw(self, context):
        layout = self.layout
        rig = film.active_rig(context)
        if not film.is_cc4_rig(rig):
            wrap(layout.box(), context, "Strands from hair cards work on CC4 characters today. Groom on "
                 "InsideOut bodies arrives in phase 4.", icon='INFO')
            return
        r = rig.insideout_groom
        header, body = layout.panel("io_hair_groom", default_closed=False)
        header.label(text="Cards to strands", icon='CURVES')
        if body:
            col = body.column()
            col.prop(r, "cards")
            col.prop(r, "boost")
            col.prop(r, "per_cm")
            row = col.row(align=True)
            row.prop(r, "root")
            row.prop(r, "tip")
        header, body = layout.panel("io_hair_brows", default_closed=True)
        header.prop(r, "grow_brows", text="")
        header.label(text="Brows")
        if body:
            col = body.column()
            col.active = r.grow_brows
            col.prop(r, "brows")
            col.prop(r, "brow_density")
            col.prop(r, "brow_seed")
            row = col.row(align=True)
            row.prop(r, "brow_root")
            row.prop(r, "brow_tip")
        row = layout.row()
        row.scale_y = 1.4
        row.operator("insideout.groom_build", icon='OUTLINER_OB_CURVES')
        if film.has_lookdev(rig):
            col = layout.column(align=True)
            for label, prop in dict(film.LOOKDEV_CONTROLS)["Hair"]:
                if prop in rig.keys():
                    col.prop(rig, f'["{prop}"]', text=label, slider=True)


def _timeline_strip(self, context):
    """Pose-test strip in the Timeline header of the Character workspace."""
    if context.space_data.mode != 'TIMELINE':
        return
    rig = builder.active_character(context)
    if rig is None:
        return
    row = self.layout.row(align=True)
    row.label(text="Pose test", icon='POSE_HLT')
    for pid, label, icon, _ in poses.POSES:
        op = row.operator("insideout.pose_test", text=label, depress=rig.insideout.pose_test == pid)
        op.pose = pid


SIDEBAR = (IO_PT_character, IO_PT_sliders, IO_PT_rig, IO_PT_skin, IO_PT_hair)

# Twins in the Properties editor's Tool tab: the Character workspace shows the sliders there,
# in a column as wide as we like (Blender gives add-ons no way to set the sidebar's width).
DRAWN = set()  # space types the panels have drawn in; the real-UI CI check reads it


def _twin(cls):
    base = cls.draw

    def draw(self, context):
        DRAWN.add(context.space_data.type if context.space_data else "?")
        base(self, context)
    return type(cls.__name__.replace("IO_PT_", "IO_PT_props_"), (cls,), {
        "bl_space_type": 'PROPERTIES', "bl_region_type": 'WINDOW', "bl_context": ".objectmode",
        "bl_category": "", "draw": draw})


PROPERTIES = tuple(_twin(c) for c in SIDEBAR)
CLASSES = SIDEBAR + PROPERTIES


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.DOPESHEET_HT_header.append(_timeline_strip)


def unregister():
    bpy.types.DOPESHEET_HT_header.remove(_timeline_strip)
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
