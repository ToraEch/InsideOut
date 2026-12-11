# SPDX-License-Identifier: GPL-3.0-or-later
"""Planned slider sets shown (disabled) in tabs that are not built yet,
so the workspace already shows where each control will live."""

PLANNED = {
    "HEALTH": (4, [  # needs our own body base (plan phase 4); phase 2 is the USD package
        ("Lifestyle", ["Fitness", "Training type (endurance / strength)", "Body fat distribution",
                       "Posture", "Biological age offset"]),
        ("Health", ["Malnourished", "Dehydration", "Illness", "Long immobility wasting",
                    "Per-limb atrophy", "Injury recovery"]),
    ]),
    "ANATOMY": (4, [
        ("Skeleton", ["Bone length (per bone)", "Joint width", "Skull shape", "Rib cage depth"]),
        ("Muscles", ["Muscle definition", "Tendon visibility", "Fascia tightness"]),
        ("Soft tissue", ["Fat thickness map", "Skin slide", "Breast tissue (detailed)"]),
        ("Non-human", ["Skeleton template", "Plates and shells", "Extra limbs"]),
    ]),
}
