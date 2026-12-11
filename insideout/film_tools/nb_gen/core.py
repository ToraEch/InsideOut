# SPDX-License-Identifier: GPL-3.0-or-later
# Imported from the original film tool scripts (scrubbed of story content).
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager

from .comfy import Client, ComfyError

NB_ROOT = os.environ.get("NB_ROOT", os.path.expanduser("~"))   # base folder; NB_AI lives under it
ROOT = os.environ.get("NB_AI", os.path.join(NB_ROOT, "NB_AI"))
URL = os.environ.get("NB_COMFY", "http://127.0.0.1:8188")
LLM_PROCS = ("llama-server", "llama-cli", "ollama_llama_server", "llama-box")  # model servers that hold VRAM (the Hermes gateway itself is fine)
STALE_S = 2 * 3600


class GenError(RuntimeError):
    pass


_REG = {}


def register(name, build, inputs, models, licence, about):
    """build(client, **kw) -> API graph. inputs: {name: (type, required, doc)}."""
    _REG[name] = dict(build=build, inputs=inputs, models=models, licence=licence, about=about)


def workflows():
    import importlib
    importlib.import_module(__package__ + ".flows")  # registers the built-ins
    return _REG


def describe(check_server=False):
    out = {}
    for n, w in workflows().items():
        out[n] = dict(about=w["about"], inputs={k: dict(type=t, required=r, doc=d) for k, (t, r, d) in w["inputs"].items()},
                      models=w["models"], licence=w["licence"])
        if check_server:
            try:
                c = Client(URL)
                miss = [m for m in w["models"] if not any(m["file"] == f for f in c.models(m["folder"]))]
                out[n]["missing_models"] = [m["file"] for m in miss]
            except Exception as e:  # server down
                out[n]["missing_models"] = f"server not reachable: {e}"
    return out


def _llm_running():
    try:
        if sys.platform == "win32":
            s = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True, timeout=20).stdout.lower()
        else:
            s = subprocess.run(["ps", "-eo", "comm"], capture_output=True, text=True, timeout=20).stdout.lower()
    except Exception:
        return []
    return sorted({p for p in LLM_PROCS if p in s})


@contextmanager
def gpu_lock(holder, wait_s=0):
    os.makedirs(ROOT, exist_ok=True)
    path = os.path.join(ROOT, "gpu.lock")
    t0 = time.time()
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, json.dumps(dict(holder=holder, pid=os.getpid(), start=time.time())).encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                info = json.load(open(path))
            except Exception:
                info = {}
            if time.time() - info.get("start", 0) > STALE_S:
                os.remove(path)
                continue
            if time.time() - t0 >= wait_s:
                raise GenError(f"GPU busy: held by {info.get('holder')} since "
                               f"{time.strftime('%H:%M', time.localtime(info.get('start', 0)))}")
            time.sleep(5)
    try:
        yield
    finally:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass


def _log_licence(w, name, out_paths):
    p = os.path.join(ROOT, "licenses_used.json")
    try:
        d = json.load(open(p))
    except Exception:
        d = {}
    e = d.setdefault(name, dict(licence=w["licence"], models=[m["file"] for m in w["models"]], uses=0, last=None))
    e["uses"] += len(out_paths)
    e["last"] = time.strftime("%Y-%m-%d %H:%M")
    json.dump(d, open(p, "w"), indent=1)


def generate(workflow, out_path, prompt="", negative="", refs=(), depth=None, normal=None, lines=None,
             mask=None, init=None, seed=0, size=(1024, 1024), steps=None, strength=None, extra=None,
             holder="nb_gen", wait_s=0, force_llm=False, timeout=1800, free_after=False):
    W = workflows()
    if workflow not in W:
        import difflib
        raise GenError(f"unknown workflow {workflow!r}; did you mean {difflib.get_close_matches(workflow, W)}?")
    w = W[workflow]
    kw = dict(prompt=prompt, negative=negative, refs=list(refs), depth=depth, normal=normal, lines=lines,
              mask=mask, init=init, seed=int(seed), size=tuple(size), steps=steps, strength=strength, extra=extra or {})
    for k, (t, req, _) in w["inputs"].items():
        if req and not kw.get(k):
            raise GenError(f"{workflow}: input {k!r} is required")
    if not force_llm:
        llm = _llm_running()
        if llm:
            raise GenError(f"a local LLM is running ({', '.join(llm)}): stop Hermes before generating")
    c = Client(URL)
    with gpu_lock(holder, wait_s):
        c.ping()
        up = {}
        for k in ("depth", "normal", "lines", "mask", "init"):
            if kw[k]:
                up[k] = c.upload(kw[k])
        kw["up"] = up
        kw["up_refs"] = [c.upload(r) for r in kw["refs"]]
        graph = w["build"](c, **kw)
        pid = c.queue(graph)
        outs = c.wait(pid, timeout=timeout)
        if not outs:
            raise GenError(f"{workflow}: ComfyUI returned no image (prompt {pid})")
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        base, ext = os.path.splitext(out_path)
        paths = []
        for i, o in enumerate(outs):
            p = out_path if i == 0 else f"{base}_{i}{ext or '.png'}"
            c.download(o, p)
            paths.append(p)
        if free_after:
            c.free()
    meta = dict(workflow=workflow, prompt=prompt, negative=negative, seed=seed, size=list(size), steps=steps,
                refs=[os.path.basename(r) for r in refs], models=w["models"], licence=w["licence"],
                comfy_prompt_id=pid, time=time.strftime("%Y-%m-%d %H:%M:%S"), holder=holder)
    mp = os.path.splitext(out_path)[0] + ".json"
    json.dump(meta, open(mp, "w"), indent=1)
    _log_licence(w, workflow, paths)
    return dict(images=paths, meta=mp)
