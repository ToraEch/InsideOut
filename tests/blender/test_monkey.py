# SPDX-License-Identifier: GPL-3.0-or-later
"""Seeded random sessions: a hurried artist hammering every InsideOut operator.

A session fails on any unexpected exception or on broken invariants (mesh size,
finite vertices, readouts that disagree with the mesh, lost parameters). The
failure names the seed and the last actions, so it reproduces:

    INSIDEOUT_STRESS_SEEDS=37 INSIDEOUT_STRESS_STEPS=300 python -m pytest -q tests/blender/test_monkey.py
"""
import os
import random
import tempfile
import time

import bpy
import numpy as np
import pytest

from insideout.base import builder
from insideout.core import catalogue, poses

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "insideout", "data", "anny_base.npz")
pytestmark = pytest.mark.skipif(not os.path.exists(DATA), reason="baked base data missing")

OK_ERRORS = ("poll() failed", "context is incorrect")


def _seeds(default):
    env = os.environ.get("INSIDEOUT_STRESS_SEEDS")
    if env:
        # "30" means seeds 0..29; "4,9,37" (or "37,") is a list
        return [int(s) for s in env.split(",") if s.strip()] if "," in env else list(range(int(env)))
    return default


STEPS = int(os.environ.get("INSIDEOUT_STRESS_STEPS", 60))


class Monkey:
    def __init__(self, seed, tmp):
        self.rng = random.Random(seed)
        self.seed = seed
        self.tmp = tmp
        self.log = []
        self.n = 0

    # ---- helpers ----
    def chars(self):
        return builder.characters(bpy.context)

    def pick(self):
        c = self.chars()
        if not c:
            return None
        rig = self.rng.choice(c)
        bpy.context.view_layer.objects.active = rig
        return rig

    def op(self, fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except RuntimeError as e:
            if any(s in str(e) for s in OK_ERRORS):
                return {'CANCELLED'}
            raise

    # ---- actions ----
    def add(self):
        if len(self.chars()) < 3:
            self.n += 1
            self.op(bpy.ops.insideout.character_add, name=f"M{self.n}")

    def slider(self):
        rig = self.pick()
        if rig is None:
            return
        p = self.rng.choice(list(rig.insideout.params))
        if p.kind == 'PHENOTYPE':
            p.pct_uni = self.rng.uniform(-20, 120)  # past the limits on purpose
        else:
            p.pct_bi = self.rng.uniform(-150, 150)

    def burst(self):
        rig = self.pick()
        if rig is None:
            return
        p = self.rng.choice(list(rig.insideout.params))
        for _ in range(self.rng.randint(5, 25)):
            if p.kind == 'PHENOTYPE':
                p.uni = self.rng.random()
            else:
                p.bi = self.rng.uniform(-1, 1)

    def symmetry(self):
        rig = self.pick()
        if rig:
            rig.insideout.symmetric = not rig.insideout.symmetric

    def tab(self):
        rig = self.pick()
        if rig:
            rig.insideout.tab = self.rng.choice(catalogue.TAB_IDS)
            rig.insideout.search = self.rng.choice(["", "", "arm", "nose", "zz", "upper lip", "x" * 200])

    def randomise(self):
        rig = self.pick()
        if rig:
            g = self.rng.choice(["", "Shape", "Nose", "Arms", "Chest", "nonexistent"])
            self.op(bpy.ops.insideout.randomise, 'EXEC_DEFAULT', group=g, amount=self.rng.random(),
                    seed=self.rng.randint(0, 9999), keep_sex_age=self.rng.random() < 0.5)

    def reset(self):
        rig = self.pick()
        if rig:
            self.op(bpy.ops.insideout.reset, group=self.rng.choice(["", "Shape", "Eyes"]),
                    all_tabs=self.rng.random() < 0.3)

    def lock(self):
        rig = self.pick()
        if rig:
            p = self.rng.choice(list(rig.insideout.params))
            p.locked = not p.locked

    def pose(self):
        if self.pick():
            self.op(bpy.ops.insideout.pose_test, pose=self.rng.choice(poses.POSE_IDS))

    def refit(self):
        if self.pick():
            self.op(bpy.ops.insideout.refit_rig)

    def preset(self):
        if self.pick() is None:
            return
        path = os.path.join(self.tmp, f"p{self.rng.randint(0, 3)}.json")
        if self.rng.random() < 0.5 or not os.path.exists(path):
            self.op(bpy.ops.insideout.preset_save, 'EXEC_DEFAULT', filepath=path)
        else:
            if self.rng.random() < 0.2:
                with open(path, "w") as f:
                    f.write(self.rng.choice(["{", "[]", '{"format": "x"}', ""]))
            try:
                self.op(bpy.ops.insideout.preset_load, 'EXEC_DEFAULT', filepath=path)
            except RuntimeError as e:
                assert "Error" in str(e)  # reported to the user, not a crash

    def delete_body(self):
        rig = self.pick()
        if rig and rig.insideout.body and self.rng.random() < 0.3:
            bpy.data.objects.remove(rig.insideout.body)

    def delete_rig(self):
        c = self.chars()
        if c and self.rng.random() < 0.3:
            rig = self.rng.choice(c)
            body = rig.insideout.body
            bpy.data.objects.remove(rig)
            if body:
                bpy.data.objects.remove(body)

    def rename(self):
        rig = self.pick()
        if rig:
            rig.name = self.rng.choice(["Renamed", "A" * 70, "名前", "x.001"])

    def publish(self):
        if self.pick() is None:
            return
        try:
            self.op(bpy.ops.insideout.package_publish, directory=os.path.join(self.tmp, "usd"),
                    allow_breaking=self.rng.random() < 0.5)
        except RuntimeError as e:
            assert "Publish failed" in str(e)  # e.g. strict mode after a rename: reported, not a crash

    def save_reload(self):
        if self.rng.random() < 0.3:
            p = os.path.join(self.tmp, "s.blend")
            bpy.ops.wm.save_as_mainfile(filepath=p)
            bpy.ops.wm.open_mainfile(filepath=p)

    ACTIONS = [("add", 3), ("slider", 12), ("burst", 4), ("symmetry", 2), ("tab", 3), ("randomise", 4),
               ("reset", 2), ("lock", 2), ("pose", 4), ("refit", 2), ("preset", 2), ("delete_body", 1),
               ("delete_rig", 1), ("rename", 1), ("save_reload", 1), ("publish", 1)]

    def check(self):
        for rig in self.chars():
            c = rig.insideout
            assert len(c.params) == 265
            body = c.body
            if body is None:
                continue
            me = body.data
            assert len(me.vertices) == 13718
            co = np.empty(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            assert np.isfinite(co).all()
            assert abs(co[:, 2].min()) < 1e-3, "rest body left the floor"
            assert abs((co[:, 2].max() - co[:, 2].min()) * 100 - c.height_cm) < 0.2, "height readout stale"
            for p in c.params:
                v = p.uni if p.kind == 'PHENOTYPE' else p.bi
                assert (0 <= v <= 1) if p.kind == 'PHENOTYPE' else (-1 <= v <= 1)
            if c.symmetric:
                for p in c.params:
                    if p.name.startswith("l-"):
                        r = c.params.get("r-" + p.name[2:])
                        assert r is None or abs(r.bi - p.bi) < 1e-6, f"symmetry broken on {p.name}"

    def run(self, steps):
        names = [a for a, _ in self.ACTIONS]
        weights = [w for _, w in self.ACTIONS]
        self.add()
        for i in range(steps):
            a = self.rng.choices(names, weights)[0]
            self.log.append(a)
            try:
                getattr(self, a)()
                self.check()
            except Exception as e:
                raise AssertionError(f"seed {self.seed} step {i} action {a}: {e!r}\n"
                                     f"last actions: {self.log[-12:]}") from e


@pytest.mark.parametrize("seed", _seeds([1, 2, 3]))
def test_monkey_session(seed):
    with tempfile.TemporaryDirectory() as tmp:
        Monkey(seed, tmp).run(STEPS)


@pytest.mark.nightly
def test_soak():
    """Back-to-back sessions for INSIDEOUT_SOAK_MINUTES (default 10)."""
    minutes = float(os.environ.get("INSIDEOUT_SOAK_MINUTES", 10))
    end = time.monotonic() + minutes * 60
    seed = 1000
    with tempfile.TemporaryDirectory() as tmp:
        while time.monotonic() < end:
            Monkey(seed, tmp).run(200)
            for o in list(bpy.data.objects):
                bpy.data.objects.remove(o)
            seed += 1
    assert seed > 1000
