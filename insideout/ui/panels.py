# SPDX-License-Identifier: GPL-3.0-or-later
"""Sidebar panels of the Character workspace (View3D > Sidebar > InsideOut)."""
import bpy

from ..base import builder
from ..core import catalogue, poses, roadmap
from ..wrap import film

CATEGORY = "InsideOut"
DRAWN = set()  # panels that have drawn at least once; the real-UI CI check reads it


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
    chars = max(16, int(width / (8.5 * scale)) - 5)  # conservative: Blender cuts long labels with '…'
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
        DRAWN.add(type(self).__name__)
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
        sub.operator("insideout.package_publish", text="", icon='EXPORT')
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
        # tab bar: icon + name, in rows of 3, 2 and 2 so names fit a default-width sidebar
        col = layout.column(align=True)
        col.scale_y = 1.2
        ids = catalogue.TAB_IDS
        for chunk in (ids[:3], ids[3:5], ids[5:]):
            row = col.row(align=True)
            for t in chunk:
                row.prop_enum(char, "tab", t)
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
        DRAWN.add(type(self).__name__)
        rig = builder.active_character(context)
        tab = rig.insideout.tab
        if tab in roadmap.PLANNED and not rig.insideout.search:
            if tab == "ANATOMY":
                _draw_groups(self.layout, context, rig, tab)
            _draw_planned(self.layout, tab, context)
            return
        if tab == "FACE" and not rig.insideout.search:
            _draw_face_shapes(self.layout, context, rig)
        if tab == "BODY" and not rig.insideout.search:
            _draw_body_fit(self.layout, context, rig)
        _draw_groups(self.layout, context, rig, tab)


FACE_GROUPS = (("Brows", "brow"), ("Eyes", "eye"), ("Cheeks and nose", ("cheek", "nose")),
               ("Jaw", "jaw"), ("Mouth", "mouth"))


def _draw_face_shapes(layout, context, rig):
    from ..wrap import face
    names = face.shape_names(rig)
    header, body = layout.panel("io_face_shapes", default_closed=not names)
    header.label(text=f"Expressions ({len(names)})" if names else "Expressions", icon='MONKEY')
    if not body:
        return
    row = body.row(align=True)
    row.scale_y = 1.3
    row.operator("insideout.face_build", icon='SHAPEKEY_DATA',
                 text="Rebuild Face Shapes" if names else "Build Face Shapes")
    if not names:
        wrap(body, context, "Fits the ICT face onto this head: 53 ARKit expressions, eyes, teeth and tongue. "
             "Audio2Face and face capture drive these names.")
        return
    row.operator("insideout.face_reset", text="", icon='LOOP_BACK')
    keys = rig.insideout.body.data.shape_keys.key_blocks
    for label, prefix in FACE_GROUPS:
        pre = prefix if isinstance(prefix, tuple) else (prefix,)
        group = [n for n in names if n.startswith(pre)]
        if not group:
            continue
        h, b = body.panel(f"io_face_{label}", default_closed=True)
        h.label(text=label)
        if b:
            col = b.column(align=True)
            for n in group:
                col.prop(keys[n], "value", text=n, slider=True)


def _draw_body_fit(layout, context, rig):
    from ..wrap import body_fit
    char = rig.insideout
    keys = char.body.data.shape_keys if char.body else None
    fitted = bool(keys and keys.key_blocks.get(body_fit.FIT_KEY))
    header, body = layout.panel("io_body_fit", default_closed=True)
    header.label(text="Fit to Mesh", icon='MOD_SHRINKWRAP')
    if not body:
        return
    body.prop(char, "fit_target")
    row = body.row(align=True)
    row.scale_y = 1.3
    row.operator("insideout.body_fit", icon='MOD_SHRINKWRAP')
    if fitted:
        row.operator("insideout.body_fit_clear", text="", icon='X')
        body.prop(keys.key_blocks[body_fit.FIT_KEY], "value", text="Fit Detail", slider=True)
    else:
        wrap(body, context, "Sets the sliders to match a scan or sculpt in the A-pose, then stores what "
             "sliders can't reach as the IO_Fit shape key.")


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
        header, body = layout.panel("io_rig_correctives", default_closed=True)
        header.label(text="Correctives", icon='SHAPEKEY_DATA')
        if body:
            from ..wrap import correctives
            names = correctives.correctives(rig)
            wrap(body, context, "Pose the rig, select the driving bones, add a corrective and sculpt the fix. "
                 "Solve blends the fixes across every pose.")
            row = body.row(align=True)
            row.operator("insideout.corrective_add", icon='ADD')
            row.operator("insideout.correctives_solve", icon='DRIVER')
            keys = rig.insideout.body.data.shape_keys if rig.insideout.body else None
            col = body.column(align=True)
            for n in names:
                if keys and n in keys.key_blocks:
                    col.prop(keys.key_blocks[n], "value", text=n[len(correctives.PREFIX):], slider=True)
        header, body = layout.panel("io_rig_publish", default_closed=False)
        header.label(text="Publish", icon='EXPORT')
        if body:
            wrap(body, context, "One USD package per version: geometry, skeleton and weights, looks and groom, "
                 "with a collision body for Orrun FX.")
            body.operator("insideout.package_publish", icon='EXPORT')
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
            self._draw_texture_stack(context, layout)
        header, body = layout.panel("io_skin_texpass", default_closed=True)
        header.label(text="Prop texture pass", icon='TEXTURE')
        if body:
            body.label(text="Breakup, smudges, tone and micro-bump")
            body.operator("insideout.texture_pass", icon='BRUSH_DATA')
        self._draw_gen(context, layout)

    def _draw_texture_stack(self, context, layout):
        from ..core import texstack as ts
        from ..wrap import textures
        rig = builder.active_character(context)
        if rig is None:
            return
        mat = bpy.data.materials.get(textures.MATERIAL_PREFIX + rig.name)
        row = layout.row()
        row.scale_y = 1.5
        row.operator("insideout.textures_create", icon='MATERIAL',
                     text="Rebuild Skin Material" if mat else "Create Skin Material")
        if mat is None:
            wrap(layout, context, "UDIM tiles: head 8K, body, hands and feet 4K. Colour in ACEScg, data raw.")
            return
        row = layout.row(align=True)
        row.operator("insideout.textures_paint", icon='BRUSH_DATA')
        row.operator("insideout.textures_save", icon='FILE_TICK', text="Save")
        self._draw_viewpaint(context, layout)
        header, body = layout.panel("io_skin_blood", default_closed=False)
        header.label(text="Blood and colour", icon='MATERIAL')
        if body:
            col = body.column(align=True)
            for prop, label, _ in textures.CONTROLS:
                if prop in rig.keys():
                    col.prop(rig, f'["{prop}"]', text=label, slider=True)
        header, body = layout.panel("io_skin_layers", default_closed=True)
        header.label(text="Layers", icon='RENDERLAYERS')
        if body:
            try:
                st = textures.stack(rig)
            except ValueError as e:
                body.label(text=str(e), icon='ERROR')
                return
            for spec in ts.MAPS:
                col = body.column(align=True)
                col.label(text=spec.label, icon='IMAGE_DATA' if spec.colorspace == ts.ACESCG else 'IMAGE_ZDEPTH')
                for la in reversed(st.for_map(spec.id)):
                    r = col.row(align=True)
                    r.active = la.enabled
                    r.label(text=f"   {la.name}", icon='NODE_TEXTURE' if la.kind == "PROCEDURAL" else 'BRUSH_DATA')
                    r.label(text=f"{la.blend.title()} {la.opacity:.0%}")
            bad = st.shipping_ok()
            if bad:
                wrap(body.box(), context, "Concept-only layers are on: " + ", ".join(bad), icon='ERROR')

    def _draw_viewpaint(self, context, layout):
        g, s = context.scene.insideout_gen, context.scene.insideout_viewpaint
        header, body = layout.panel("io_micro", default_closed=True)
        header.label(text="Micro-detail", icon='MOD_DISPLACE')
        if body:
            wrap(body, context, "Pores and the fine wrinkle network, in real millimetres, into displacement "
                 "and cavity. Largest pores on the nose and cheeks; none on the lips.")
            body.operator("insideout.micro_detail", icon='MOD_DISPLACE')
        header, body = layout.panel("io_skin_viewpaint", default_closed=True)
        header.label(text="Paint from views (AI)", icon='CAMERA_DATA')
        if not body:
            return
        row = body.row(align=True)
        row.prop(g, "workflow", text="")
        row.operator("insideout.gen_refresh", text="", icon='FILE_REFRESH')
        col = body.column(align=True)
        col.prop(s, "tile")
        row = col.row(align=True)
        row.prop(s, "views", expand=True)
        row = col.row(align=True)
        row.prop(g, "size", text="View px")
        row.prop(s, "resolution", text="Texels")
        body.prop(g, "prompt", text="", placeholder="Prompt (a default skin prompt is used when empty)")
        body.prop(g, "negative", text="", placeholder="Negative prompt")
        row = body.row(align=True)
        row.prop(g, "seed")
        row.prop(s, "keep_tone", toggle=True, icon='COLOR')
        body.prop(g, "for_shipping")
        row = body.row()
        row.scale_y = 1.4
        row.operator("insideout.viewpaint", icon='RENDER_STILL')
        row = body.row(align=True)
        row.operator("insideout.viewpaint_guides", icon='MOD_WIREFRAME')
        row.operator("insideout.viewpaint_bake", icon='TEXTURE')
        body.operator("insideout.split_pigments", icon='NODE_MATERIAL')
        if s.status:
            wrap(body, context, s.status, icon='INFO')

    def _draw_lookdev(self, context, layout, rig):
        row = layout.row()
        row.scale_y = 1.6
        row.operator("insideout.lookdev_rebuild", icon='SHADING_RENDERED')
        layout.operator("insideout.package_publish", icon='EXPORT')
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


CLASSES = (IO_PT_character, IO_PT_sliders, IO_PT_rig, IO_PT_skin, IO_PT_hair)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.DOPESHEET_HT_header.append(_timeline_strip)


def unregister():
    bpy.types.DOPESHEET_HT_header.remove(_timeline_strip)
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
