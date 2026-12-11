# SPDX-License-Identifier: GPL-3.0-or-later
"""A tiny synthetic stand-in for a CC4 character (no film assets).

It has just what the film lookdev and groom scripts look for: a 0.01-scaled
armature with CC_Base_* bones, a CC_Base_Body mesh in centimetres with
Std_Skin_* materials around an rl_head_shader group, CC_Base_Eye with
Std_Eye_* materials, hair-card meshes and a brow-card mesh.
"""
import bmesh
import bpy
from mathutils import Matrix, Vector

HEAD = Vector((0.0, 0.0, 160.0))
HEAD_R = 10.0
EYE_Z = 161.0


def _cc_group():
    ng = bpy.data.node_groups.get("rl_head_shader")
    if ng:
        return ng
    ng = bpy.data.node_groups.new("rl_head_shader", 'ShaderNodeTree')
    for name, t in (("Base Color", 'NodeSocketColor'), ("Roughness", 'NodeSocketFloat'),
                    ("Normal", 'NodeSocketVector'), ("Subsurface", 'NodeSocketFloat'),
                    ("Specular", 'NodeSocketFloat')):
        ng.interface.new_socket(name, in_out='OUTPUT', socket_type=t)
    ng.nodes.new('NodeGroupOutput')
    return ng


def _skin_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    g = m.node_tree.nodes.new('ShaderNodeGroup')
    g.node_tree = _cc_group()
    return m


def _eye_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    tex = nt.nodes.new('ShaderNodeRGB')
    nt.links.new(tex.outputs[0], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return m


def _mesh(name, bm, materials=()):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in materials:
        me.materials.append(m)
    return me


def _sphere(center, radius, segs=48, rings=24):
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=radius, calc_uvs=True,
                              matrix=Matrix.Translation(center))
    return bm


def _patch(select, scale, name):
    """Copy the head-sphere faces that pass ``select`` (centre -> bool), pushed outward by ``scale``."""
    bm = _sphere(HEAD, HEAD_R)
    kill = [f for f in bm.faces if not select(f.calc_center_median())]
    bmesh.ops.delete(bm, geom=kill, context='FACES')
    for v in bm.verts:
        v.co = HEAD + (v.co - HEAD) * scale
    return _mesh(name, bm)


def build(name="HeroA"):
    coll = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(coll)
    arm = bpy.data.armatures.new(name + "_arm")
    rig = bpy.data.objects.new(name, arm)
    rig.scale = (0.01, 0.01, 0.01)
    coll.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    for bname, h, t in (("CC_Base_Spine02", (0, 2, 120), (0, 2, 135)),
                        ("CC_Base_NeckTwist01", (0, 0, 145), (0, 0, 150)),
                        ("CC_Base_Head", (0, 0, 152), (0, 0, 172)),
                        ("CC_Base_L_Upperarm", (18, 0, 140), (40, 0, 120)),
                        ("CC_Base_R_Upperarm", (-18, 0, 140), (-40, 0, 120))):
        e = arm.edit_bones.new(bname)
        e.head, e.tail = h, t
    bpy.ops.object.mode_set(mode='OBJECT')

    # body: head sphere + torso
    bm = _sphere(HEAD, HEAD_R)
    bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=14, radius2=16, depth=50,
                          matrix=Matrix.Translation((0, 0, 125)), calc_uvs=True)
    for f in bm.faces:
        f.material_index = 0 if f.calc_center_median().z > 148 else 1
    skin = (_skin_mat("Std_Skin_Head"), _skin_mat("Std_Skin_Body"))
    body = bpy.data.objects.new("CC_Base_Body", _mesh("CC_Base_Body", bm, skin))
    eyes = _sphere(Vector((3.075, -8.6, EYE_Z)), 1.2, 16, 8)
    other = _sphere(Vector((-3.075, -8.6, EYE_Z)), 1.2, 16, 8)
    tmp = bpy.data.meshes.new("tmp")
    other.to_mesh(tmp)
    other.free()
    eyes.from_mesh(tmp)
    bpy.data.meshes.remove(tmp)
    eye = bpy.data.objects.new("CC_Base_Eye", _mesh("CC_Base_Eye", eyes, (_eye_mat("Std_Eye_R"), _eye_mat("Std_Cornea_R"))))
    cards = {
        "Hair_Base": _patch(lambda c: c.z > HEAD.z + 2, 1.04, "Hair_Base"),
        "Bang": _patch(lambda c: c.z > HEAD.z + 5 and c.y < -3, 1.07, "Bang"),
        "Female_Angled": _patch(lambda c: EYE_Z + 1.2 < c.z < EYE_Z + 3.0 and 1.0 < abs(c.x) < 6.0 and c.y < -5,
                                1.004, "Female_Angled"),
    }
    hair_mat = bpy.data.materials.new("Std_Hair")
    for ob in [body, eye]:
        coll.objects.link(ob)
        ob.parent = rig
        mod = ob.modifiers.new("Armature", 'ARMATURE')
        mod.object = rig
    for cname, me in cards.items():
        me.materials.append(hair_mat)
        ob = bpy.data.objects.new(cname, me)
        coll.objects.link(ob)
        ob.parent = rig
    return rig
