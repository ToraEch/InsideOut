# SPDX-License-Identifier: GPL-3.0-or-later
# Imported from the original film tool scripts (scrubbed of story content).
"""Built-in nb_gen workflows (API-format graphs built in code, checked against /object_info).
Node names/inputs verified against the PC's ComfyUI 0.48.0 object_info (2026-12-10)."""
from .comfy import Graph
from .core import register

R = Graph.ref
QWEN_LIC = "Qwen RESEARCH licence: evaluation/non-commercial only"
SDXL_LIC = "commercial OK (RealVisXL openrail++, xinsir union Apache-2.0, IP-Adapter Apache-2.0)"
QM = [dict(folder="diffusion_models", file="qwen_image_2.1_int8_convrot.safetensors"),
      dict(folder="text_encoders", file="qwen3vl_8b_int8_convrot.safetensors"),
      dict(folder="vae", file="qwen_image_2.1_vae_bf16.safetensors")]
QCN = dict(folder="model_patches", file="qwen_image_2.1_fun_controlnet_union_int8_convrot.safetensors")
SM = [dict(folder="checkpoints", file="RealVisXL_V5.0_fp16.safetensors"),
      dict(folder="controlnet", file="controlnet_union_sdxl_promax.safetensors"),
      dict(folder="ipadapter", file="ip-adapter-plus_sdxl_vit-h.safetensors"),
      dict(folder="clip_vision", file="CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors")]
COMMON = dict(prompt=("str", True, "what to paint"), negative=("str", False, "what to avoid"),
              seed=("int", False, "seed"), size=("(w,h)", False, "output size, multiples of 16"))


def _qwen(c, turbo=False, use_depth=True, cn_strength=0.85, cn_end=0.9, **kw):
    g = Graph()
    ex = kw["extra"]
    w, h = kw["size"]
    unet = g.add("UNETLoader", unet_name=("qwen_image_2.1_turbo_int8_convrot.safetensors" if turbo
                                          else "qwen_image_2.1_int8_convrot.safetensors"), weight_dtype="default")
    clip = g.add("CLIPLoader", clip_name="qwen3vl_8b_int8_convrot.safetensors", type="qwen_image", device="default")
    vae = g.add("VAELoader", vae_name=ex.get("vae", "qwen_image_2.1_vae_bf16.safetensors"))
    model = g.add("QwenImage21Cache", model=R(unet), device="auto", dtype="default")
    if use_depth and kw["up"].get("depth"):
        patch = g.add("ModelPatchLoader", name=QCN["file"])
        dimg = g.add("LoadImage", image=kw["up"]["depth"])
        model = g.add("QwenImageDiffsynthControlnet", model=R(model), model_patch=R(patch), vae=R(vae), image=R(dimg),
                      strength=float(ex.get("cn_strength", cn_strength)), start_percent=0.0,
                      end_percent=float(ex.get("cn_end", cn_end)))
    enc_in = dict(clip=R(clip), prompt=kw["prompt"], negative_prompt=kw["negative"] or "",
                  resolution=int(ex.get("ref_res", 1024)), vae=R(vae))
    for i, name in enumerate(kw["up_refs"][:16]):
        li = g.add("LoadImage", image=name)
        enc_in[f"images.image_{i + 1}"] = R(li)
    enc = g.add("TextEncodeQwenImage21", **enc_in)
    denoise = 1.0
    if kw["up"].get("init"):                 # img2img: start from the init image at strength = denoise
        ii = g.add("LoadImage", image=kw["up"]["init"])
        sc = g.add("ImageScale", image=R(ii), upscale_method="lanczos", width=int(w), height=int(h), crop="center")
        lat_ref = R(g.add("VAEEncode", pixels=R(sc), vae=R(vae)))
        denoise = float(kw["strength"] if kw["strength"] is not None else 0.6)
    elif ex.get("edit"):                     # edit mode: start from the first reference image's latent
        lat_ref = R(enc, 2)
    else:
        lat_ref = R(g.add("EmptyLatentImage", width=int(w), height=int(h), batch_size=1))
    ks = g.add("KSampler", model=R(model), positive=R(enc, 0), negative=R(enc, 1), latent_image=lat_ref,
               seed=kw["seed"], steps=int(kw["steps"] or (8 if turbo else 25)), cfg=float(ex.get("cfg", 1.0)),
               sampler_name="euler", scheduler="simple", denoise=denoise)
    dec = g.add("VAEDecode", samples=R(ks), vae=R(vae))
    g.add("SaveImage", images=R(dec), filename_prefix="nb_gen/qwen")
    return g.api()


def _sdxl(c, **kw):
    g = Graph()
    ex = kw["extra"]
    w, h = kw["size"]
    ck = g.add("CheckpointLoaderSimple", ckpt_name="RealVisXL_V5.0_fp16.safetensors")
    model = R(ck, 0)
    if kw["up_refs"]:
        ipa = g.add("IPAdapterModelLoader", ipadapter_file="ip-adapter-plus_sdxl_vit-h.safetensors")
        cv = g.add("CLIPVisionLoader", clip_name="CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors")
        ref = g.add("LoadImage", image=kw["up_refs"][0])
        model = R(g.add("IPAdapterAdvanced", model=model, ipadapter=R(ipa), image=R(ref), clip_vision=R(cv),
                        weight=float(ex.get("ip_weight", 0.75)), weight_type="linear", combine_embeds="concat",
                        start_at=0.0, end_at=1.0, embeds_scaling="V only"))
    pos = R(g.add("CLIPTextEncode", text=kw["prompt"], clip=R(ck, 1)))
    neg = R(g.add("CLIPTextEncode", text=kw["negative"] or "", clip=R(ck, 1)))
    cn = g.add("ControlNetLoader", control_net_name="controlnet_union_sdxl_promax.safetensors")
    for key, typ, s in (("depth", "depth", ex.get("depth_strength", 0.8)), ("normal", "normal", ex.get("normal_strength", 0.45)),
                        ("lines", "canny/lineart/anime_lineart/mlsd", ex.get("lines_strength", 0.0))):
        if kw["up"].get(key) and s > 0:
            ty = g.add("SetUnionControlNetType", control_net=R(cn), type=typ)
            im = g.add("LoadImage", image=kw["up"][key])
            a = g.add("ControlNetApplyAdvanced", positive=pos, negative=neg, control_net=R(ty), image=R(im),
                      strength=float(s), start_percent=0.0, end_percent=float(ex.get("cn_end", 0.85)), vae=R(ck, 2))
            pos, neg = R(a, 0), R(a, 1)
    lat = g.add("EmptyLatentImage", width=int(w), height=int(h), batch_size=1)
    ks = g.add("KSampler", model=model, positive=pos, negative=neg, latent_image=R(lat), seed=kw["seed"],
               steps=int(kw["steps"] or 32), cfg=float(ex.get("cfg", 5.0)), sampler_name="dpmpp_2m",
               scheduler="karras", denoise=1.0)
    dec = g.add("VAEDecode", samples=R(ks), vae=R(ck, 2))
    g.add("SaveImage", images=R(dec), filename_prefix="nb_gen/sdxl")
    return g.api()


register("qwen_refs_depth", lambda c, **k: _qwen(c, **k),
         dict(COMMON, refs=("[png]", False, "up to 16 reference images"), depth=("png", False, "depth guide, near=white")),
         QM + [QCN], QWEN_LIC, "Qwen Image 2.1 (25 steps): reference images + depth ControlNet. Best prompt-following.")
register("qwen_turbo_refs_depth", lambda c, **k: _qwen(c, turbo=True, **k),
         dict(COMMON, refs=("[png]", False, "up to 16 reference images"), depth=("png", False, "depth guide")),
         QM + [QCN], QWEN_LIC, "Qwen Image 2.1 turbo (8 steps): fast drafts.")
register("qwen_t2i", lambda c, **k: _qwen(c, use_depth=False, **k),
         dict(COMMON, refs=("[png]", False, "optional references")), QM, QWEN_LIC,
         "Qwen Image 2.1 text(+refs)-to-image: look-board options, concepts, structured reference images.")
register("qwen_edit", lambda c, **k: _qwen(c, use_depth=False, **dict(k, extra=dict(k["extra"], edit=True))),
         dict(COMMON, refs=("[png]", True, "image 1 = the image to edit; more = references")), QM, QWEN_LIC,
         "Qwen Image 2.1 image edit: change one thing in image 1 and keep the rest (composition from image 1).")
register("qwen_img2img", lambda c, **k: _qwen(c, use_depth=False, **k),
         dict(COMMON, init=("png", True, "image to start from"), strength=("float", False, "0..1 how much to repaint (default 0.6)"),
              refs=("[png]", False, "optional references")), QM, QWEN_LIC,
         "Qwen Image 2.1 img2img: start from the init image (keeps its layout/pattern), repaint by strength.")
register("sdxl_union_ipadapter", _sdxl,
         dict(COMMON, refs=("[png]", False, "first ref = IP-Adapter style image"), depth=("png", False, "depth guide"),
              normal=("png", False, "normal guide"), lines=("png", False, "line guide")),
         SM, SDXL_LIC, "RealVisXL + xinsir union ControlNet (depth/normal/lines) + IP-Adapter plus. Commercial-safe.")
