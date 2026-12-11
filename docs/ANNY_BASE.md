# The base body (Anny)

InsideOut's body is [Anny](https://github.com/naver/anny) 0.6.2 (NAVER, Apache-2.0),
a parametric model built on the MakeHuman base mesh and MPFB2 shape targets (CC0).

Blender's Python has no PyTorch, so `tools/bake_anny_base.py` runs Anny once and
stores what the add-on needs in `insideout/data/anny_base.npz` (~50 MB, not in git,
built by CI and shipped in the extension zip):

| Array | Shape | Meaning |
|---|---|---|
| template_vertices, faces | 13718x3, 13710x4 | quad mesh (`anny-quads` topology) |
| uv, face_uv | 21334x2, 13710x4 | UV layout |
| phen_basis, phen_mask, phen_proj | 310xVx3, 624x26, 624x310 | compact phenotype basis |
| local_idx, local_delta, local_offsets | sparse | 508 local-change shapes (254 bipolar sliders) |
| bone_* | 104 bones | heads, tails and their shape responses; roll axis |
| skin_weights, skin_bones | Vx9 | linear blend skinning |
| parity_* | 6 samples | Anny's own output, so CI proves the numpy port matches |

Phenotypes: gender, age, muscle, weight, height, proportions, cupsize, firmness and
three ancestry blend weights. Only the Anny topology is used: the SMPL/SMPL-X
interop topologies download non-commercial data and are never built.
