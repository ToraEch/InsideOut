# SPDX-License-Identifier: GPL-3.0-or-later
"""Pose-test library for checking deformation while shaping a body.

Rotations are given in armature (world-at-rest) space: Z up, -Y front,
the character's left side on +X. The rest pose of the base is an A-pose. They are converted to each bone's local
space when applied, so they do not depend on bone roll.
"""
from __future__ import annotations

# id, label, icon, [(bone, axis, degrees)]
POSES = [
    ("REST", "Rest", "ARMATURE_DATA", []),
    ("T_POSE", "T-pose", "POSE_HLT", [
        ("upperarm01.L", "Y", -42), ("upperarm01.R", "Y", 42),
    ]),
    ("ARMS_UP", "Arms up", "TRIA_UP", [
        ("clavicle.L", "Y", -15), ("clavicle.R", "Y", 15),
        ("upperarm01.L", "Y", -70), ("upperarm01.R", "Y", 70),
    ]),
    ("ELBOWS", "Elbows", "MOD_ARMATURE", [
        ("upperarm01.L", "Y", 60), ("upperarm01.R", "Y", -60),
        ("lowerarm01.L", "Z", -120), ("lowerarm01.R", "Z", 120),
    ]),
    ("SQUAT", "Squat", "TRIA_DOWN", [
        ("upperleg01.L", "X", -100), ("upperleg01.R", "X", -100),
        ("lowerleg01.L", "X", 120), ("lowerleg01.R", "X", 120),
        ("foot.L", "X", -20), ("foot.R", "X", -20),
        ("spine03", "X", 25), ("spine02", "X", 15),
    ]),
    ("TWIST", "Twist", "FORCE_VORTEX", [
        ("spine01", "Z", 12), ("spine02", "Z", 12), ("spine03", "Z", 12), ("spine04", "Z", 8),
        ("upperarm01.L", "Y", 45), ("upperarm01.R", "Y", -45),
        ("lowerarm02.L", "X", 70), ("lowerarm02.R", "X", 70),
    ]),
]
POSE_IDS = [p[0] for p in POSES]


def pose(pose_id: str):
    for p in POSES:
        if p[0] == pose_id:
            return p
    raise KeyError(pose_id)
