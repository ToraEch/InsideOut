# Harvest list: what to take from InsideOut

InsideOut is frozen. Character generation is moving into Orrun FX, with the anatomy core
plugged in as a Warp-based library. This note lists the parts worth carrying over and the
lessons the face gate runs taught. Every `core/` module is plain numpy: it has no Blender
import and comes with unit tests in `tests/unit/`. The `wrap/` modules are the Blender
side.

## Worth taking

| Part | Files | What it does | Notes |
|---|---|---|---|
| Pose-aware fitting to a scan | `insideout/core/pose_fit.py`, `core/body_fit.py` (`fit_sliders(matrices=...)`), `wrap/body_fit.py` | Gauss-Newton fit of joint rotations and placement using the base's own skinning, then slider fit in that pose. Detail offsets go back to the rest pose (`pose_fit.unpose`). | A plain slider fit on a posed target goes wild, so pose from the starting sliders. Keep the posed result only when it comes closer than the plain one. |
| Two-way hand fit | `core/body_fit.py` (`reverse`, `second_labels`) | Extra rounds that also match target points to the base, with only the hand sliders free, only hand vertices used, and at most 0.2 per round. Pulls short fingers out. | On the whole body this round dragged the face and hands to extremes on a real scan (lashes, mouth interior). Keep it local. The hands-only version passes the synthetic tests but was never checked on a real scan before the freeze. |
| Non-rigid ICP | `core/nricp.py` | Amberg 2007 style detail fit, written from the paper. | |
| Skin pigment model | `core/texstack.py` (`skin_albedo`, `blood_controls`), `core/skin_spectra.py`, `tools/fit_skin_nist.py` | Melanin and blood absorption model fitted to measured skin reflectance (NIST, public domain). The fit is anchored to physical slopes. | Regressing RGB directly on pigment amounts gave negative blood. Use the projected spectral slopes. |
| Pigment split | `core/pigments.py`, `wrap/pigments.py` | Inverts the skin model per texel: AI or painted colour becomes melanin and blood multipliers plus a small residual, so freckles follow tan and lips follow pallor and cold. | A damped 3x3 solve per texel. Leftover colour drops from about 0.11 to 0.004. |
| Flush regions | `wrap/pigments.py` (`flush_regions`) | Where blushing shows: cheeks, nose and ears most, lips and neck a little. | A global flush looked like sunburn. |
| View painting and delighting | `core/viewpaint.py`, `wrap/viewpaint.py` | Projects AI-painted views onto UDIM texels with per-view confidence, median-normalised detail and lid fade (`lid_mask`). | Normalise against the best-seen skin, not the whole tile, or filled-in areas tint the face. |
| Skin micro-detail | `core/microdetail.py`, `wrap/microdetail.py` | Pores plus a two-direction furrow network as height, normal and cavity maps, all vectorised (a 4K tile takes about 45 s). | It reads as cracks if cavity darkens the colour by more than about 0.1. Skip tiles whose texels are about 2x coarser than the finest, or the neck shows a seam. Pores need rounder, deeper cells before they look real. |
| ICT face transfer | `core/face_transfer.py`, `wrap/face.py` | ARKit-named expression shapes from ICT-FaceKit (MIT) on any head: `transfer`, `relax_pinches`, `close_lids`, `eye_showing`, `pupil_opening`, `mouth_interior`. | See the face lessons below. |
| RBF correctives | `core/rbf.py`, `wrap/correctives.py` | Pose-space corrective shapes. | Use the gaussian kernel: thin-plate overshoots. |
| UDIM layout and texture stack | `core/udim.py`, `core/texstack.py`, `wrap/textures.py` | Islands kept whole across four tiles, a layered map stack, and an ACEScg material. | |
| USD character package | `core/usd_package.py`, `wrap/package.py`, `docs/USD_PACKAGE.md` | Layered .usda with a proxy collider and versions. | |
| Turntable | `wrap/turntable.py` (`use_gpu`) | Gate turntables, rendered on OptiX or CUDA. | CPU renders were 10 to 25x slower. |

## Lessons from the face gates

- **Eyes.** The ICT eyeball is a closed, thick shell, so boundary edges never find the pupil. Count the surfaces a ray crosses instead: there are two fewer through the opening (`pupil_opening`). The opening sits about 1.3 mm outward of the mean point. A Coat or Specular on the inner iris shell draws rings, so keep the iris matte and put a Fresnel mix on the outer cornea.
- **Gaze.** The ICT eyeLook shapes move only the lids, so eye bones need drivers: axis-angle, simple expressions under 256 characters. Point them at the shape-key datablock, not the mesh object, or you get a dependency cycle.
- **Blink.** Transferred blinks leave the inner corner open. `close_lids` draws the lid skin onto any gap that front rays still see.
- **Mouth.** The base mouth bag stretches into "fangs" on jaw open. Hide it, keeping opaque lining within about 20 mm of the lips and see-through faces deeper. Ray tests must skip the face a ray starts from. Subdivision pulls closed lips apart. Creasing the lip line closes the slit in a headless ray test, but the real render still showed a dark slit at rest (rays there reach the ICT teeth), so this is still open: the base lips probably need sealing in the neutral shape.
- **Colour files.** A float image tagged with a colour space gets an sRGB curve when saved to EXR (0.5 becomes 0.735). Save raw and tag the colour space on load.
- **Materials.** A Normal Map node on the BSDF replaces the displacement bump. Use one only when a normal map exists, and then through a Bump node.
- **Blender 5.** New shape keys start at value 1. Drivers can need `view_layer.update()` before they evaluate. An operator that is CANCELLED with an ERROR report raises RuntimeError.
- **AI painting.** It bakes in lashes on lids, scalp patches and scratch lines, and freckles come out weak. The negative prompt helps only partly, so expect cleanup or masks.

## Not worth taking

- `insideout/film_tools/`: copies of the film's lookdev scripts.
- The UI and workspace (`insideout/ui/`).
