# SPDX-License-Identifier: GPL-3.0-or-later
"""InsideOut: a film character creator for Blender.

Body and face shaping on the Anny base (MakeHuman topology), a dedicated
Character workspace, and the film lookdev, groom, texture and AI painting
tools wrapped as panels. See docs/ for the plan and architecture.
"""

bl_info = {  # legacy add-on installs (Blender < 4.2 style); extensions use blender_manifest.toml
    "name": "InsideOut",
    "author": "ToraEch",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "Character workspace, or View3D > Sidebar > InsideOut",
    "description": "Film character creator: body, face, lookdev and hair",
    "category": "Rigging",
}

_MODULES = None


def _modules():
    global _MODULES
    if _MODULES is None:
        from . import prefs, props
        from .ui import ops, panels, workspace
        from .wrap import body_fit, correctives, face, microdetail, film, package, pigments, textures, viewpaint
        _MODULES = [prefs, props, ops, film, package, textures, viewpaint, pigments, face, body_fit, correctives,
                    microdetail, workspace, panels]
    return _MODULES


def register():
    for m in _modules():
        m.register()


def unregister():
    for m in reversed(_modules()):
        m.unregister()
