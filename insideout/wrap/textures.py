# SPDX-License-Identifier: GPL-3.0-or-later
"""Texture stack in Blender: UDIM image sets per map and the skin material built from them.

The stack description lives on the character (``rig["insideout_texstack"]``, JSON
from ``core.texstack``). ``build`` turns it into tiled images (ACEScg or raw) and
one material whose node tree composites each map's layers bottom to top, turns
melanin and blood into skin colour, and exposes the nb_flush / nb_pale / nb_cold
controls on the rig through drivers."""
import os

import bpy

from ..core import texstack as ts

PROP = "insideout_texstack"
CONTROLS = (("nb_flush", "Flush", 0.0), ("nb_pale", "Pale", 0.0), ("nb_cold", "Cold", 0.0))
MATERIAL_PREFIX = "IO_Skin_"
BLEND_TO_MIX = {"MIX": 'MIX', "MULTIPLY": 'MULTIPLY', "ADD": 'ADD', "OVERLAY": 'OVERLAY'}


def stack(rig, tiles=None) -> ts.Stack:
    """The character's stack; a default one (procedural base on every map) the first time."""
    raw = rig.get(PROP)
    if raw:
        return ts.from_json(raw)
    if tiles is None:
        from ..core import udim
        tiles = {udim.TILES[r]: udim.TILE_RES[r] for r in udim.TILES}
    st = ts.default_stack(rig.name, tiles)
    save_stack(rig, st)
    return st


def save_stack(rig, st: ts.Stack):
    rig[PROP] = ts.to_json(st)


def image_name(rig, map_id):
    return f"{rig.name}_{map_id}"


def painted_images(rig):
    """map id -> the character's painted UDIM image set, for maps that have one."""
    out = {}
    for spec in ts.MAPS:
        im = bpy.data.images.get(image_name(rig, spec.id))
        if im is not None:
            out[spec.id] = im
    return out


def ensure_images(rig, st: ts.Stack, scale: float = 1.0, maps=None):
    """A tiled float image for each map in ``maps`` (default all), tiles at the stack's
    resolution times ``scale``, filled with the map's default value.

    Blender holds float images as 32-bit RGBA in memory (an 8K tile is 1 GB), so only the
    maps someone paints get images; the others stay constants in the material."""
    out = {}
    for spec in ts.MAPS:
        if maps is not None and spec.id not in maps:
            continue
        name = image_name(rig, spec.id)
        im = bpy.data.images.get(name)
        first = min(st.tiles)
        res = max(8, int(st.tiles[first] * scale))
        if im is None:
            im = bpy.data.images.new(name, res, res, alpha=spec.channels == 4, float_buffer=True, tiled=True)
            im.tiles[0].number = first
            im.generated_color = _rgba(spec.default)
        for tile, tres in sorted(st.tiles.items()):
            if im.tiles.get(tile) is None:
                r = max(8, int(tres * scale))
                with bpy.context.temp_override(edit_image=im):
                    bpy.ops.image.tile_add(number=tile, count=1, fill=True, color=_rgba(spec.default),
                                           generated_type='BLANK', width=r, height=r, float=True,
                                           alpha=spec.channels == 4)
        im.colorspace_settings.name = spec.colorspace
        im.use_half_precision = spec.bits == 16
        im["insideout_map"] = spec.id
        out[spec.id] = im
    return out


def _rgba(v):
    v = list(v)
    if len(v) == 1:
        v = v * 3
    return tuple(v[:3]) + ((v[3],) if len(v) == 4 else (1.0,))


def _link(nt, a, b):
    nt.links.new(a, b)


def _layer_source(nt, la, spec, uv, x, y):
    """Output socket for one layer: a value / colour for procedural layers, an image otherwise."""
    if la.kind == "PROCEDURAL" or not la.source:
        if spec.channels == 1:
            n = nt.nodes.new("ShaderNodeValue")
            n.outputs[0].default_value = spec.default[0]
        else:
            n = nt.nodes.new("ShaderNodeRGB")
            n.outputs[0].default_value = _rgba(spec.default)
        n.label = f"{spec.label}: {la.name}"
        n.location = (x, y)
        return n.outputs[0]
    n = nt.nodes.new("ShaderNodeTexImage")
    path = bpy.path.abspath(la.source.replace("<UDIM>", "1001"))
    im = bpy.data.images.load(path, check_existing=True) if os.path.exists(path) else None
    if im is not None:
        im.source = 'TILED'
        im.colorspace_settings.name = spec.colorspace
        n.image = im
    n.label = f"{spec.label}: {la.name}"
    n.location = (x, y)
    _link(nt, uv.outputs["UV"], n.inputs["Vector"])
    return n.outputs["Color"]


def _map_output(nt, rig, st, spec, uv, images, x, y):
    """Composite the map's layers bottom to top over its painted image set (or its
    procedural base value when nobody has painted it yet)."""
    if spec.id in images:
        img = nt.nodes.new("ShaderNodeTexImage")
        img.image = images[spec.id]
        img.label = f"{spec.label} (painted)"
        img.interpolation = 'Cubic' if spec.id in ("displacement", "normal") else 'Linear'
        _link(nt, uv.outputs["UV"], img.inputs["Vector"])
    else:
        img = nt.nodes.new("ShaderNodeRGB")
        img.outputs[0].default_value = _rgba(spec.default)
        img.label = f"{spec.label} (base)"
    img.name = f"map:{spec.id}"
    img.location = (x - 300, y)
    out = img.outputs[0]
    for i, la in enumerate(st.for_map(spec.id)):
        if not la.enabled or la.kind == "PROCEDURAL":
            continue  # the procedural base is the painted set's starting value
        src = _layer_source(nt, la, spec, uv, x - 300, y - 220 * (i + 1))
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = 'RGBA'
        mix.blend_type = BLEND_TO_MIX[la.blend]
        mix.inputs["Factor"].default_value = la.opacity
        mix.label = la.name
        mix.location = (x, y - 220 * (i + 1))
        _link(nt, out, mix.inputs["A"])
        _link(nt, src, mix.inputs["B"])
        out = mix.outputs["Result"]
    if spec.channels == 1 and out.type == 'RGBA':
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (x + 200, y)
        _link(nt, out, sep.inputs["Color"])
        out = sep.outputs[0]
    return out


def _value(nt, rig, prop, label, x, y):
    n = nt.nodes.new("ShaderNodeValue")
    n.label = label
    n.name = prop
    n.location = (x, y)
    d = n.outputs[0].driver_add("default_value").driver
    d.type = 'AVERAGE'
    v = d.variables.new()
    v.targets[0].id = rig
    v.targets[0].data_path = f'["{prop}"]'
    return n.outputs[0]


def _math(nt, op, a, b, x, y):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.location = (x, y)
    for sock, val in ((n.inputs[0], a), (n.inputs[1], b)):
        if isinstance(val, (int, float)):
            sock.default_value = val
        else:
            _link(nt, val, sock)
    return n.outputs[0]


def _mad(nt, a, k, c, x, y):
    """a * k + c"""
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = 'MULTIPLY_ADD'
    n.location = (x, y)
    _link(nt, a, n.inputs[0])
    n.inputs[1].default_value = k
    n.inputs[2].default_value = c
    return n.outputs[0]


def _vmath(nt, op, a, b, x, y):
    n = nt.nodes.new("ShaderNodeVectorMath")
    n.operation = op
    n.location = (x, y)
    for sock, val in ((n.inputs[0], a), (n.inputs[1], b)):
        if val is None:
            continue
        if isinstance(val, (tuple, list)):
            sock.default_value = val
        else:
            _link(nt, val, sock)
    return n.outputs[0]


def _skin_colour(nt, rig, melanin, blood, detail, x, y, flush_mask=None):
    """Node version of core.texstack.skin_albedo with the blood controls."""
    flush = _value(nt, rig, "nb_flush", "Flush", x, y - 400)
    pale = _value(nt, rig, "nb_pale", "Pale", x, y - 480)
    cold = _value(nt, rig, "nb_cold", "Cold", x, y - 560)
    # blood * (1 + 1.2 flush * mask) * (1 - 0.7 pale), clamped; oxygen = 1 - 0.6 cold
    if flush_mask is not None:
        flush = _math(nt, 'MULTIPLY', flush, flush_mask, x + 75, y - 400)
    f1 = _mad(nt, flush, 1.2, 1.0, x + 150, y - 400)
    p1 = _mad(nt, pale, -0.7, 1.0, x + 150, y - 480)
    b = _math(nt, 'MULTIPLY', blood, f1, x + 300, y - 300)
    b2 = _math(nt, 'MULTIPLY', b, p1, x + 450, y - 300)
    b2.node.use_clamp = True
    oxy = _mad(nt, cold, -0.6, 1.0, x + 150, y - 580)
    oxy.node.use_clamp = True
    # sigma = m*SM + b*(o*SB + (1-o)*SD)
    one_minus_o = _math(nt, 'SUBTRACT', 1.0, oxy, x + 300, y - 600)
    sb = _vmath(nt, 'SCALE', tuple(ts.BLOOD_SIGMA), None, x + 450, y - 500)
    _link(nt, oxy, sb.node.inputs["Scale"])
    sd = _vmath(nt, 'SCALE', tuple(ts.DEOXY_SIGMA), None, x + 450, y - 600)
    _link(nt, one_minus_o, sd.node.inputs["Scale"])
    blood_sigma = _vmath(nt, 'ADD', sb, sd, x + 600, y - 550)
    bs = _vmath(nt, 'SCALE', blood_sigma, None, x + 750, y - 450)
    _link(nt, b2, bs.node.inputs["Scale"])
    ms = _vmath(nt, 'SCALE', tuple(ts.MELANIN_SIGMA), None, x + 450, y - 150)
    _link(nt, melanin, ms.node.inputs["Scale"])
    sigma = _vmath(nt, 'ADD', ms, bs, x + 900, y - 250)
    neg = _vmath(nt, 'SCALE', sigma, None, x + 1050, y - 250)
    neg.node.inputs["Scale"].default_value = -1.0
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (x + 1200, y - 250)
    _link(nt, neg, sep.inputs[0])
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    comb.location = (x + 1500, y - 250)
    for i in range(3):
        e = _math(nt, 'EXPONENT', sep.outputs[i], 0.0, x + 1350, y - 200 - 60 * i)
        _link(nt, e, comb.inputs[i])
    albedo = _vmath(nt, 'MULTIPLY', comb.outputs[0], tuple(ts.BASE_ALBEDO), x + 1650, y - 250)
    col = _vmath(nt, 'MULTIPLY', albedo, detail, x + 1800, y - 200)
    return col


CAVITY_COLOUR = 0.1   # how much of the cavity map darkens the skin colour (0.5 drew brown cracks)


def build(rig, body=None):
    """Create (or refresh) the images and the skin material, and assign it to the body."""
    body = body or getattr(rig.insideout, "body", None)
    if body is None:
        raise ValueError(f"{rig.name} has no body mesh")
    for prop, _label, default in CONTROLS:
        if prop not in rig.keys():
            rig[prop] = default
            ui = rig.id_properties_ui(prop)
            ui.update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0)
    st = stack(rig)
    images = painted_images(rig)
    name = MATERIAL_PREFIX + rig.name
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    uv = nt.nodes.new("ShaderNodeUVMap")
    from ..base import builder
    uv.uv_map = builder.UDIM_UV
    uv.location = (-1800, 0)
    outs = {}
    y = 1200
    for spec in ts.MAPS:
        outs[spec.id] = _map_output(nt, rig, st, spec, uv, images, -1300, y)
        y -= 320
    colour = _skin_colour(nt, rig, outs["melanin"], outs["blood"], outs["albedo_detail"], -900, 1400,
                          flush_mask=outs["flush"])
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (1200, 400)
    bsdf.subsurface_method = 'RANDOM_WALK_SKIN'
    # cavity darkens the colour a little and takes most of the shine out of pores and creases
    cav = nt.nodes.new("ShaderNodeMix")
    cav.data_type = 'RGBA'
    cav.blend_type = 'MULTIPLY'
    cav.inputs["Factor"].default_value = CAVITY_COLOUR
    cav.label = "Cavity"
    cav.location = (900, 700)
    _link(nt, colour, cav.inputs["A"])
    _link(nt, outs["cavity"], cav.inputs["B"])
    _link(nt, cav.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Subsurface Weight"].default_value = 1.0
    rad = _vmath(nt, 'SCALE', (1.0, 0.35, 0.2), None, 1000, 0)
    _link(nt, outs["sss_radius"], rad.node.inputs["Scale"])
    _link(nt, rad, bsdf.inputs["Subsurface Radius"])
    bsdf.inputs["Subsurface Scale"].default_value = 0.01
    _link(nt, outs["roughness"], bsdf.inputs["Roughness"])
    spec = _math(nt, 'MULTIPLY', outs["specular"], outs["cavity"], 1000, 200)
    _link(nt, spec, bsdf.inputs["Specular IOR Level"])
    # A Normal Map node on the BSDF replaces the bump that material displacement gives, so
    # micro-detail vanished under a flat default normal map. Use one only when a normal map
    # was painted, and then bump the displacement on top of it explicitly.
    has_normal = "normal" in images or any(la.enabled and la.kind != "PROCEDURAL" for la in st.for_map("normal"))
    if has_normal:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.uv_map = builder.UDIM_UV
        nm.location = (800, -300)
        _link(nt, outs["normal"], nm.inputs["Color"])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.location = (1000, -300)
        bump.inputs["Distance"].default_value = 1.0          # heights are metres
        _link(nt, outs["displacement"], bump.inputs["Height"])
        _link(nt, nm.outputs["Normal"], bump.inputs["Normal"])
        _link(nt, bump.outputs["Normal"], bsdf.inputs["Normal"])
    disp = nt.nodes.new("ShaderNodeDisplacement")
    disp.location = (1200, -400)
    disp.inputs["Midlevel"].default_value = 0.0
    disp.inputs["Scale"].default_value = 1.0
    _link(nt, outs["displacement"], disp.inputs["Height"])
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1600, 300)
    _link(nt, bsdf.outputs["BSDF"], out.inputs["Surface"])
    _link(nt, disp.outputs["Displacement"], out.inputs["Displacement"])
    try:
        # with the explicit bump node, the output's own bump would count the detail twice
        mat.displacement_method = 'DISPLACEMENT' if has_normal else 'BOTH'
    except (AttributeError, TypeError):
        pass
    mat["insideout_texstack"] = True
    # Drivers evaluated before the depsgraph knew about them are flagged invalid and stay
    # dead (Blender 5.3); clear the flag and re-tag so they follow the rig from now on.
    for fc in nt.animation_data.drivers if nt.animation_data else ():
        fc.driver.is_valid = True
    rig.update_tag()
    if body.data.materials:
        body.data.materials[0] = mat
    else:
        body.data.materials.append(mat)
    return mat, images


def save_textures(rig, folder: str, version: str = "") -> dict[str, str]:
    """Write every map as a UDIM EXR set (half or full float per map); returns map -> path."""
    os.makedirs(folder, exist_ok=True)
    out = {}
    for spec in ts.MAPS:
        im = bpy.data.images.get(image_name(rig, spec.id))
        if im is None:
            continue
        path = ts.udim_path(folder, rig.name, spec.id, version)
        # A generated image rebuilds its buffer lazily after a colour space change, and the new
        # buffer is PNG; make the buffer exist first so the format sticks.
        im.use_half_precision = spec.bits == 16
        im.update()
        im.file_format = 'OPEN_EXR'
        im.filepath_raw = path
        im.save()
        if im.file_format != 'OPEN_EXR':
            raise RuntimeError(f"{im.name} was not saved as EXR")
        out[spec.id] = path
    return out


class IO_OT_textures_create(bpy.types.Operator):
    """Create (or rebuild) the character's skin material from its texture stack: melanin and blood
    skin colour, subsurface, roughness, displacement and normal, on the UDIM layout"""
    bl_idname = "insideout.textures_create"
    bl_label = "Create Skin Material"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        from ..base import builder
        rig = builder.active_character(context)
        return rig is not None and rig.insideout.body is not None

    def execute(self, context):
        from ..base import builder
        rig = builder.active_character(context)
        try:
            mat, images = build(rig)
        except (ValueError, RuntimeError) as e:
            self.report({'ERROR'}, f"Skin material failed: {e}")
            return {'CANCELLED'}
        self.report({'INFO'}, f"{mat.name}: {len(images)} painted maps, {len(ts.MAPS) - len(images)} from base values")
        return {'FINISHED'}


class IO_OT_textures_paint(bpy.types.Operator):
    """Give one map its own UDIM image set to paint or bake into"""
    bl_idname = "insideout.textures_paint"
    bl_label = "Add Paint Layer"
    bl_options = {'REGISTER', 'UNDO'}

    map: bpy.props.EnumProperty(name="Map", items=[(m.id, m.label, m.note) for m in ts.MAPS])
    resolution: bpy.props.EnumProperty(name="Resolution", default='PREVIEW', items=[
        ('PREVIEW', "Preview (1/4)", "Quarter resolution while you work: 2K head, 1K body"),
        ('FULL', "Full", "8K head, 4K body, hands and feet (about 1 GB of memory per 8K tile)"),
    ])

    @classmethod
    def poll(cls, context):
        from ..base import builder
        rig = builder.active_character(context)
        return rig is not None and rig.insideout.body is not None

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        from ..base import builder
        rig = builder.active_character(context)
        ensure_images(rig, stack(rig), 0.25 if self.resolution == 'PREVIEW' else 1.0, maps={self.map})
        build(rig)
        self.report({'INFO'}, f"{ts.SPEC[self.map].label} now has its own UDIM image set")
        return {'FINISHED'}


class IO_OT_textures_save(bpy.types.Operator):
    """Save every map as UDIM EXR files (colour in ACEScg, data raw)"""
    bl_idname = "insideout.textures_save"
    bl_label = "Save Textures"

    directory: bpy.props.StringProperty(subtype='DIR_PATH')

    @classmethod
    def poll(cls, context):
        from ..base import builder
        rig = builder.active_character(context)
        return rig is not None and bool(painted_images(rig))

    def invoke(self, context, event):
        if not self.directory and bpy.data.filepath:
            self.directory = os.path.join(os.path.dirname(bpy.data.filepath), "textures")
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        from ..base import builder
        rig = builder.active_character(context)
        if not self.directory:
            self.report({'ERROR'}, "Choose a folder")
            return {'CANCELLED'}
        try:
            paths = save_textures(rig, bpy.path.abspath(self.directory))
        except (OSError, RuntimeError) as e:
            self.report({'ERROR'}, f"Saving failed: {e}")
            return {'CANCELLED'}
        self.report({'INFO'}, f"Saved {len(paths)} UDIM maps")
        return {'FINISHED'}


CLASSES = (IO_OT_textures_create, IO_OT_textures_paint, IO_OT_textures_save)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
