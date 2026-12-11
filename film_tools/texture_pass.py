# SPDX-License-Identifier: GPL-3.0-or-later
# Imported from the original film tool scripts (scrubbed of story content).
"""Texture pass (2026-12-09): no surface stays perfectly uniform. Every opaque material that is still a bare
Principled BSDF (chrome, ceramics, plastics, mirrors, frames, hardware...) gets real-world surface variation:
- roughness breakup (micro noise) and soft smudge/fingerprint patches
- a slight tonal variation in the base colour (sun fade, dye/batch variation)
- micro surface relief (bump) so highlights break up the way real finishes do
Glass, liquids, screens and light emitters are left alone (they read correctly clean).
Run at the end of the build, after the material-making modules."""
import bpy


def _is_clean(m):
    if not m or not m.node_tree or m.get("nb_texpass"):
        return False
    types = {n.type for n in m.node_tree.nodes}
    return types <= {"BSDF_PRINCIPLED", "OUTPUT_MATERIAL", "MIX", "VALTORGB"}


def _skip(p):
    em = p.inputs["Emission Strength"].default_value > 0.0
    tr = p.inputs["Transmission Weight"].default_value > 0.3
    return em or tr


def enhance(m):
    nt = m.node_tree; Ln = nt.links
    p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    if _skip(p):
        return False
    tc = nt.nodes.new("ShaderNodeTexCoord"); obj = tc.outputs["Object"]

    def noise(scale, detail=3.0, rough=0.6):
        n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail; n.inputs["Roughness"].default_value = rough
        Ln.new(obj, n.inputs["Vector"]); return n

    def math_(op, a, b):
        n = nt.nodes.new("ShaderNodeMath"); n.operation = op
        for i, v in enumerate((a, b)):
            if hasattr(v, "is_output"):
                Ln.new(v, n.inputs[i])
            else:
                n.inputs[i].default_value = v
        return n.outputs[0]
    # roughness: base * (0.85 .. 1.15) micro breakup, plus smudges that shift it ~ +0.12
    r0 = p.inputs["Roughness"].default_value
    rough_link = next((l for l in nt.links if l.to_socket == p.inputs["Roughness"]), None)
    base_r = rough_link.from_socket if rough_link else r0
    micro = noise(120.0, 4.0)
    smudge = nt.nodes.new("ShaderNodeMapRange"); smudge.clamp = True
    smudge.inputs["From Min"].default_value = 0.55; smudge.inputs["From Max"].default_value = 0.7
    Ln.new(noise(9.0, 3.0).outputs["Fac"], smudge.inputs["Value"])
    r = math_("MULTIPLY", base_r, math_("ADD", math_("MULTIPLY", micro.outputs["Fac"], 0.3), 0.85))
    r = math_("ADD", r, math_("MULTIPLY", smudge.outputs["Result"], 0.12 if r0 < 0.4 else 0.06))
    r = math_("MINIMUM", r, 1.0)
    Ln.new(r, p.inputs["Roughness"])
    # base colour tonal variation (multiply 0.95..1.03)
    col_link = next((l for l in nt.links if l.to_socket == p.inputs["Base Color"]), None)
    mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"
    fa = [s for s in mx.inputs if s.name == "Factor" and s.type == "VALUE"][0]
    sa = [s for s in mx.inputs if s.name == "A" and s.type == "RGBA"][0]
    sb = [s for s in mx.inputs if s.name == "B" and s.type == "RGBA"][0]
    fa.default_value = 1.0
    if col_link:
        Ln.new(col_link.from_socket, sa)
    else:
        sa.default_value = p.inputs["Base Color"].default_value
    tone = nt.nodes.new("ShaderNodeMapRange")
    tone.inputs["To Min"].default_value = 0.95; tone.inputs["To Max"].default_value = 1.03
    Ln.new(noise(3.0, 2.0).outputs["Fac"], tone.inputs["Value"])
    cmb = nt.nodes.new("ShaderNodeCombineColor")
    for i in range(3):
        Ln.new(tone.outputs["Result"], cmb.inputs[i])
    Ln.new(cmb.outputs[0], sb)
    Ln.new([s for s in mx.outputs if s.type == "RGBA"][0], p.inputs["Base Color"])
    # micro relief (unless the material already has a bump/normal chain)
    if not any(l.to_socket == p.inputs["Normal"] for l in nt.links):
        b = nt.nodes.new("ShaderNodeBump"); b.inputs["Distance"].default_value = 0.00006
        b.inputs["Strength"].default_value = 0.4
        Ln.new(noise(400.0, 5.0).outputs["Fac"], b.inputs["Height"]); Ln.new(b.outputs["Normal"], p.inputs["Normal"])
    m["nb_texpass"] = True
    return True


def build():
    used = set()
    for o in bpy.data.objects:
        if o.type == "MESH":
            used.update(m.name for m in o.data.materials if m)
    n = 0
    for m in bpy.data.materials:
        if m.name in used and _is_clean(m) and enhance(m):
            n += 1
    print(f"TEXTURE_PASS enhanced {n} materials")
