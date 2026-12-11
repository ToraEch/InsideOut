# SPDX-License-Identifier: GPL-3.0-or-later
"""Bake the Anny body model into a small numpy file the add-on can read.

Blender's Python has no PyTorch, so the add-on cannot run Anny directly.
This script runs once, in a separate venv with ``pip install anny==0.6.2``,
and writes ``insideout/data/anny_base.npz``: the quad template mesh, UVs,
the compact phenotype basis, sparse local-change shapes, the rig and the
skin weights. ``insideout.core.anny_eval`` then rebuilds any body with numpy
only, and the parity samples stored here let CI prove it matches Anny.

Anny code is Apache-2.0 (NAVER); its MakeHuman/MPFB2 data is CC0. We never
build the SMPL/SMPL-X topologies, which pull non-commercial data.

Usage::

    python tools/bake_anny_base.py --out insideout/data/anny_base.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ANNY_VERSION = "0.6.2"
TOPOLOGY = "anny-quads"
RIG = "anny-blender"
N_PARITY = 6
PARITY_STRIDE = 37  # store every Nth vertex of each parity sample


def _np(t):
    return t.detach().cpu().numpy()


def bake(out_path: str) -> dict:
    import torch
    import anny

    if anny.__version__ != ANNY_VERSION if hasattr(anny, "__version__") else False:
        print(f"warning: expected anny {ANNY_VERSION}", file=sys.stderr)

    torch.manual_seed(1234)
    model = anny.Anny(
        topology=TOPOLOGY,
        rig=RIG,
        local_changes="default",
        phenotypes="all",
    ).to(dtype=torch.float64)

    labels = list(model.blendshape_labels)
    n_phen = int(model.phenotype_blendshape_projection.shape[1])
    assert all(l.startswith("phenotype_basis:") for l in labels[:n_phen])
    assert all(l.startswith("local_change:") for l in labels[n_phen:])
    shapes = _np(model.blendshapes)  # (S, V, 3)

    # Sparse local-change shapes (each touches one body region).
    loc = shapes[n_phen:]
    idx_list, delta_list, offsets = [], [], [0]
    for s in loc:
        nz = np.nonzero(np.abs(s).max(axis=1) > 1e-7)[0]
        idx_list.append(nz.astype(np.int32))
        delta_list.append(s[nz].astype(np.float32))
        offsets.append(offsets[-1] + len(nz))

    anchors = {k: _np(getattr(model.anchors, k)) for k in
               ("age", "gender", "muscle", "weight", "height", "proportions", "cupsize", "firmness")}

    # Rest bone orientation (z axis) for the template, used for bone roll.
    rest = model.get_rest_model(torch.zeros(1, shapes.shape[0], dtype=torch.float64))
    bone_z = _np(rest["rest_bone_poses"][0, :, :3, 2])

    # Parity samples: random bodies evaluated by Anny itself.
    P = len(model.phenotype_labels)
    Lc = len(model.local_change_labels)
    phen = torch.rand(N_PARITY, P, dtype=torch.float64)
    phen[0] = 0.5
    local = torch.zeros(N_PARITY, Lc, dtype=torch.float64)
    for i in range(1, N_PARITY):
        pick = torch.randperm(Lc)[:12]
        local[i, pick] = torch.rand(12, dtype=torch.float64) * 2 - 1
    coeffs = model._get_phenotype_blendshape_coefficients(phen, local, torch.zeros(N_PARITY, 0, dtype=torch.float64))
    verts = _np(model.get_rest_vertices(coeffs))[:, ::PARITY_STRIDE]
    heads = _np(model.get_rest_model(coeffs)["rest_bone_heads"])

    meta = {
        "source": f"anny=={ANNY_VERSION} (NAVER, Apache-2.0); MakeHuman/MPFB2 data CC0-1.0",
        "topology": TOPOLOGY,
        "rig": RIG,
        "phenotype_labels": list(model.phenotype_labels),
        "local_change_labels": list(model.local_change_labels),
        "bone_labels": list(model.bone_labels),
        "n_phenotype_basis": n_phen,
        "parity_stride": PARITY_STRIDE,
    }

    data = dict(
        meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8),
        template_vertices=_np(model.template_vertices).astype(np.float32),
        faces=_np(model.faces).astype(np.int32),
        uv=_np(model.texture_coordinates).astype(np.float32),
        face_uv=_np(model.face_texture_coordinate_indices).astype(np.int32),
        phen_basis=shapes[:n_phen].astype(np.float32),
        phen_mask=_np(model.stacked_phenotype_blend_shapes_mask).astype(np.uint8),
        phen_proj=_np(model.phenotype_blendshape_projection).astype(np.float32),
        local_idx=np.concatenate(idx_list),
        local_delta=np.concatenate(delta_list),
        local_offsets=np.asarray(offsets, dtype=np.int64),
        bone_parents=np.asarray(model.bone_parents, dtype=np.int32),
        bone_heads=_np(model.template_bone_heads).astype(np.float32),
        bone_tails=_np(model.template_bone_tails).astype(np.float32),
        bone_heads_shapes=_np(model.bone_heads_blendshapes).astype(np.float32),
        bone_tails_shapes=_np(model.bone_tails_blendshapes).astype(np.float32),
        bone_z=bone_z.astype(np.float32),
        skin_weights=_np(model.vertex_bone_weights).astype(np.float32),
        skin_bones=_np(model.vertex_bone_indices).astype(np.int16),
        parity_phen=_np(phen).astype(np.float32),
        parity_local=_np(local).astype(np.float32),
        parity_verts=verts.astype(np.float32),
        parity_heads=heads.astype(np.float32),
        **{f"anchor_{k}": v.astype(np.float32) for k, v in anchors.items()},
    )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **data)
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="insideout/data/anny_base.npz")
    args = ap.parse_args(argv)
    meta = bake(args.out)
    print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in meta.items()}, indent=1))


if __name__ == "__main__":
    main()
