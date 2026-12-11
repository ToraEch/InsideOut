# SPDX-License-Identifier: GPL-3.0-or-later
# Imported from the original film tool scripts (scrubbed of story content).
"""nb_gen - the project's shared image-generation service (ComfyUI on the PC's 4090).

Any tool (nb_skin, nb_sculpt, look boards, lighting targets, environments, Hermes) calls:

    import nb_gen
    nb_gen.describe()                       # workflows, their inputs, models and licences (for AI callers)
    r = nb_gen.generate("qwen_edit_refs", prompt="...", refs=["a.png"], depth="d.png",
                        seed=7, size=(1024, 1024), out_path="out/x.png")
    r -> dict(images=[paths], meta=path_to_json)

Rules built in:
  * talks only to ComfyUI on 127.0.0.1:8188 (runs on the PC; cloud containers can't reach it)
  * ONE GPU job at a time: a lock file NB_AI/gpu.lock (holder, pid, start time; stale after 2 h)
  * refuses to run while a local LLM server (llama.cpp / Hermes) is running, unless force_llm=True
  * every output gets a sidecar JSON with workflow, models, seed, prompt and licence tags, and the
    licence is appended to NB_AI/licenses_used.json (non-commercial models must be logged)
No bpy dependency: works from Blender, ComfyUI's embedded Python, or plain Python.
"""
from .core import generate, describe, register, workflows, gpu_lock, GenError  # noqa: F401
__version__ = "0.1.0"
