# SPDX-License-Identifier: GPL-3.0-or-later
# Imported from the original film tool scripts (scrubbed of story content).
"""nb_gen.comfy - a small, dependency-free client for a local ComfyUI server (127.0.0.1 only).

    c = Client("http://127.0.0.1:8188")
    c.ping()                                  # system_stats
    name = c.upload(png_path)                 # -> server-side image name for LoadImage
    pid = c.queue(graph)                      # graph = API-format prompt dict
    outs = c.wait(pid, timeout=900)           # -> list of (node_id, filename, subfolder, type)
    c.download(outs[0], "out.png")
    c.free()                                  # unload models / free VRAM (before Blender renders)

Graph helpers build API-format prompts by hand, validated against /object_info so a missing node
or a renamed input fails early with a clear message instead of a silent bad image.
Every job is resumable: callers keep a job file with prompt ids, and wait() can pick up a prompt
that was queued before a crash (ComfyUI keeps history until restart).
"""
import json
import os
import time
import urllib.parse
import urllib.request
import uuid


class ComfyError(RuntimeError):
    pass


class Client:
    def __init__(self, url="http://127.0.0.1:8188", client_id=None):
        u = urllib.parse.urlparse(url)
        if u.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ComfyError("nb_gen only talks to a ComfyUI on this machine (localhost)")
        self.url = url.rstrip("/")
        self.client_id = client_id or uuid.uuid4().hex
        self._info = None

    # -- http ------------------------------------------------------------------------------
    def _get(self, path, raw=False, timeout=60):
        with urllib.request.urlopen(self.url + path, timeout=timeout) as r:
            data = r.read()
        return data if raw else json.loads(data)

    def _post(self, path, payload, timeout=60):
        req = urllib.request.Request(self.url + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read()
        except urllib.error.HTTPError as e:
            raise ComfyError(f"{path}: HTTP {e.code}: {e.read().decode(errors='replace')[:2000]}")
        return json.loads(body) if body else {}

    def ping(self):
        return self._get("/system_stats")

    def object_info(self, refresh=False):
        if self._info is None or refresh:
            self._info = self._get("/object_info", timeout=120)
        return self._info

    def has(self, cls):
        return cls in self.object_info()

    def models(self, folder):
        """e.g. models('checkpoints') -> list of files ComfyUI sees."""
        try:
            return self._get(f"/models/{folder}")
        except Exception:
            return []

    # -- files -----------------------------------------------------------------------------
    def upload(self, path, name=None, overwrite=True, subfolder="nb_gen"):
        name = name or os.path.basename(path)
        boundary = uuid.uuid4().hex
        with open(path, "rb") as f:
            data = f.read()
        parts = []
        for k, v in (("overwrite", "true" if overwrite else "false"), ("subfolder", subfolder), ("type", "input")):
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        parts.append((f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
                      f'Content-Type: image/png\r\n\r\n').encode() + data + b"\r\n")
        parts.append(f"--{boundary}--\r\n".encode())
        req = urllib.request.Request(self.url + "/upload/image", data=b"".join(parts),
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            res = json.loads(r.read())
        return (res.get("subfolder") + "/" if res.get("subfolder") else "") + res["name"]

    def download(self, out, dest):
        node, fn, sub, typ = out
        q = urllib.parse.urlencode(dict(filename=fn, subfolder=sub, type=typ))
        data = self._get("/view?" + q, raw=True, timeout=300)
        os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
        with open(dest, "wb") as f:
            f.write(data)
        return dest

    # -- jobs ------------------------------------------------------------------------------
    def validate(self, graph):
        info = self.object_info()
        for nid, node in graph.items():
            cls = node["class_type"]
            if cls not in info:
                raise ComfyError(f"node {nid}: class '{cls}' not installed on this ComfyUI")
            spec = info[cls].get("input", {})
            known = set(spec.get("required", {})) | set(spec.get("optional", {}))
            for k in node["inputs"]:
                if known and k not in known and k.split(".")[0] not in known:
                    raise ComfyError(f"node {nid} ({cls}): unknown input '{k}'. Known: {sorted(known)}")
        return True

    def queue(self, graph, validate=True):
        if validate:
            self.validate(graph)
        r = self._post("/prompt", {"prompt": graph, "client_id": self.client_id})
        if r.get("node_errors"):
            raise ComfyError(json.dumps(r["node_errors"])[:3000])
        return r["prompt_id"]

    def wait(self, prompt_id, timeout=1800, poll=1.5):
        t0 = time.time()
        while True:
            h = self._get(f"/history/{prompt_id}")
            if prompt_id in h:
                st = h[prompt_id].get("status", {})
                if st.get("status_str") == "error":
                    msgs = [m for m in st.get("messages", []) if m[0] == "execution_error"]
                    raise ComfyError(f"ComfyUI job failed: {json.dumps(msgs)[:3000]}")
                outs = []
                for nid, o in h[prompt_id].get("outputs", {}).items():
                    for im in o.get("images", []):
                        outs.append((nid, im["filename"], im.get("subfolder", ""), im.get("type", "output")))
                if outs or st.get("completed"):
                    return outs
            if time.time() - t0 > timeout:
                raise ComfyError(f"timed out after {timeout}s waiting for {prompt_id}")
            time.sleep(poll)

    def free(self, unload=True):
        return self._post("/free", {"unload_models": unload, "free_memory": True})

    def interrupt(self):
        return self._post("/interrupt", {})


class Graph:
    """Tiny builder: g.add('KSampler', seed=1, model=g.ref(m, 0)) -> node id string."""

    def __init__(self):
        self.nodes = {}
        self._n = 0

    def add(self, cls, **inputs):
        self._n += 1
        nid = str(self._n)
        self.nodes[nid] = {"class_type": cls, "inputs": inputs}
        return nid

    @staticmethod
    def ref(nid, out=0):
        return [nid, out]

    def api(self):
        return json.loads(json.dumps(self.nodes))
