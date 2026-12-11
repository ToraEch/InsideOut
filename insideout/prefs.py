# SPDX-License-Identifier: GPL-3.0-or-later
import bpy

ADDON_ID = __package__


def get(context=None):
    context = context or bpy.context
    addon = context.preferences.addons.get(ADDON_ID)
    return addon.preferences if addon else None


class InsideOutPreferences(bpy.types.AddonPreferences):
    bl_idname = ADDON_ID

    film_tools_dir: bpy.props.StringProperty(
        name="Film tools folder",
        description="Use the film tool scripts from this folder (e.g. lookdev\\tools) instead of the copy "
                    "bundled with the add-on. Leave empty to use the bundled copy",
        subtype='DIR_PATH', default="")
    nb_gen_dir: bpy.props.StringProperty(
        name="nb_gen folder",
        description="Folder that contains the nb_gen package. Empty = bundled copy",
        subtype='DIR_PATH', default="")
    comfy_url: bpy.props.StringProperty(
        name="ComfyUI address", default="http://127.0.0.1:8188",
        description="Local ComfyUI server used by nb_gen (sets NB_COMFY)")
    live_update: bpy.props.BoolProperty(
        name="Live slider preview", default=True,
        description="Reshape the body while dragging a slider")
    auto_frame: bpy.props.BoolProperty(
        name="Frame view on tab change", default=True,
        description="Face tab frames the head, other tabs the whole body")
    package_dir: bpy.props.StringProperty(
        name="USD packages folder", subtype='DIR_PATH', default="",
        description="Where character packages are published. Empty = a 'usd' folder next to the .blend file")
    rig_refit_delay: bpy.props.FloatProperty(
        name="Rig refit delay", default=0.6, min=0.1, max=5.0, unit='TIME_ABSOLUTE',
        description="Seconds after the last slider change before the skeleton is refitted")

    def draw(self, context):
        col = self.layout.column()
        col.use_property_split = True
        col.label(text="Film tools", icon='SCRIPT')
        col.prop(self, "film_tools_dir")
        col.prop(self, "nb_gen_dir")
        col.prop(self, "comfy_url")
        col.separator()
        col.label(text="Publishing", icon='EXPORT')
        col.prop(self, "package_dir")
        col.separator()
        col.label(text="Editing", icon='MODIFIER')
        col.prop(self, "live_update")
        col.prop(self, "auto_frame")
        col.prop(self, "rig_refit_delay")


def register():
    bpy.utils.register_class(InsideOutPreferences)


def unregister():
    bpy.utils.unregister_class(InsideOutPreferences)
