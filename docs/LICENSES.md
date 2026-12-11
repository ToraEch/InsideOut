# Licences

InsideOut is GPL-3.0-or-later (Blender add-ons must be GPL). Third-party pieces:

| Piece | Licence | Status |
|---|---|---|
| Anny 0.6.2 code (baked into data) | Apache-2.0 | Compatible with GPL-3.0; used. |
| MakeHuman / MPFB2 mesh and targets | CC0-1.0 | Used. |
| Anny SMPL/SMPL-X interop data | Non-commercial | Never downloaded or built. |
| ICT-FaceKit (light model) | MIT | Used: baked by `tools/bake_ict_face.py` into `insideout/data/ict_face.npz` (53 ARKit expressions, eyes, teeth, tongue). The *full* ICT model will use a separate USC licence: do not use it. |
| Z-Anatomy | CC BY-SA 4.0 | Usable for hero muscle work with attribution; derived assets must stay CC BY-SA. Its inner-ear (CC BY-NC-SA) and kidney (CC BY-NC) models are non-commercial: excluded. Source data BodyParts3D is CC BY-SA 2.1 JP. |
| IP-Adapter Plus SDXL ViT-H + CLIP-ViT-H-14 (used by nb_gen) | Apache-2.0 | Cleared. No FaceID / InsightFace model is used (InsightFace is non-commercial). |
| RealVisXL V5.0 | CreativeML Open RAIL++-M | Commercial use allowed within its use restrictions. |
| xinsir ControlNet union SDXL | Apache-2.0 | Cleared. |
| Qwen-Image 2.1 family | Qwen Research Licence | Concept work only; the add-on refuses it for shipped textures. |
| NIST Reference Data Set of Human Skin Reflectance | Public domain (US government) | Used to fit the skin colour model (`tools/fit_skin_nist.py`); only fitted numbers are stored. |
| ComfyUI, ComfyUI_IPAdapter_plus | GPL-3.0 (code) | No effect on generated images. |

The AI licence table lives in `insideout/film_tools/nb_gen/licenses.json`; the
add-on's check (`insideout/core/licenses.py`) fails closed for any model not listed.
