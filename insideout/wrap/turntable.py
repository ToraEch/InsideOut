# SPDX-License-Identifier: GPL-3.0-or-later
"""Look-dev turntable: a close-up of one body region orbiting under fixed lights.

The gate for skin work: seams, painted-in light and tiling show up as the camera
goes round. Lights stay put (studio three-point, a single hard key, or backlight
for subsurface), the camera orbits, Cycles renders each frame to PNG."""
import math
import os

import bpy
import numpy as np
from mathutils import Vector

from ..core import udim
from ..core import viewpaint as vp

COLLECTION = "IO_Turntable"
LIGHTS = {
    # name: [(azimuth deg, elevation deg, power W, size m, colour)]
    "studio": [(-40, 25, 120, 0.6, (1.0, 0.97, 0.93)), (60, 10, 35, 1.2, (0.92, 0.96, 1.0)),
               (170, 35, 90, 0.4, (1.0, 1.0, 1.0))],
    "key": [(-50, 30, 160, 0.15, (1.0, 0.96, 0.9))],
    "back": [(180, 15, 220, 0.3, (1.0, 0.98, 0.95)), (0, 0, 8, 1.5, (1.0, 1.0, 1.0))],
}


def _region_points(rig, region):
    from .viewpaint import mesh_arrays
    pts, tris, corner, uv = mesh_arrays(rig.insideout.body)
    if region == "body":
        return pts
    on = vp.tile_faces(corner, uv, udim.TILES[region])
    return pts[np.unique(tris[on])]


def _clear():
    coll = bpy.data.collections.get(COLLECTION)
    if coll is None:
        coll = bpy.data.collections.new(COLLECTION)
        bpy.context.scene.collection.children.link(coll)
    for ob in list(coll.objects):
        data = ob.data
        bpy.data.objects.remove(ob)
        if data is not None and data.users == 0:
            if isinstance(data, bpy.types.Camera):
                bpy.data.cameras.remove(data)
            elif isinstance(data, bpy.types.Light):
                bpy.data.lights.remove(data)
    return coll


GPU_BACKENDS = ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI")


def use_gpu(scene) -> str:
    """Render Cycles on the GPU when there is one (OptiX first, then CUDA, ...); returns the
    backend used, or "CPU". A CPU render took the whole processor on the 4090 machine while
    the card sat idle."""
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except (KeyError, AttributeError):
        scene.cycles.device = 'CPU'
        return "CPU"
    for backend in GPU_BACKENDS:
        try:
            prefs.compute_device_type = backend
        except (TypeError, ValueError):
            continue
        try:
            prefs.refresh_devices()
        except (AttributeError, RuntimeError):
            prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == backend]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == backend          # the GPUs only: a CPU in the mix slows OptiX
            scene.cycles.device = 'GPU'
            return backend
    prefs.compute_device_type = 'NONE'
    scene.cycles.device = 'CPU'
    return "CPU"


def setup(rig, region="head", lights="studio", focal_mm=85.0, size=1080, samples=128):
    """Camera, lights and render settings for the region; returns (camera, centre, distance)."""
    pts = _region_points(rig, region)
    lo, hi = pts.min(0), pts.max(0)
    center = Vector(((lo + hi) / 2).tolist())
    extent = float(np.max(hi - lo))
    sensor = 36.0
    fov = 2 * math.atan(sensor / (2 * focal_mm))
    dist = extent * 0.62 / math.tan(fov / 2) + extent / 2
    coll = _clear()
    cam_data = bpy.data.cameras.new("IO_TT_Camera")
    cam_data.lens, cam_data.sensor_width = focal_mm, sensor
    cam_data.clip_start = 0.01
    cam = bpy.data.objects.new("IO_TT_Camera", cam_data)
    coll.objects.link(cam)
    for i, (az, el, power, sz, col) in enumerate(LIGHTS[lights]):
        ld = bpy.data.lights.new(f"IO_TT_Light{i}", 'AREA')
        ld.energy, ld.size, ld.color = power * (dist / 1.0) ** 2, sz, col
        lo_ = bpy.data.objects.new(f"IO_TT_Light{i}", ld)
        coll.objects.link(lo_)
        a, e = math.radians(az), math.radians(el)
        r = max(dist * 1.5, 1.0)
        lo_.location = center + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * r
        lo_.rotation_euler = (center - lo_.location).to_track_quat('-Z', 'Y').to_euler()
    sc = bpy.context.scene
    sc.camera = cam
    sc.render.engine = 'CYCLES'
    use_gpu(sc)
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    # about 2/3 stop under: the studio key put foreheads near the top of AgX, where it
    # flattens and desaturates exactly the skin detail a turntable is meant to judge
    sc.view_settings.exposure = -0.7
    sc.render.resolution_x = sc.render.resolution_y = size
    sc.render.image_settings.file_format = 'PNG'
    world = sc.world or bpy.data.worlds.new("IO_TT_World")
    sc.world = world
    world.color = (0.02, 0.02, 0.022)
    if world.node_tree:  # neutral dark grey, no HDRI so nothing tints the skin
        bg = next((n for n in world.node_tree.nodes if n.type == 'BACKGROUND'), None)
        if bg:
            bg.inputs["Color"].default_value = (0.02, 0.02, 0.022, 1)
            bg.inputs["Strength"].default_value = 1.0
    return cam, center, dist


def place_camera(cam, center, dist, angle_deg, elevation_deg=5.0):
    a, e = math.radians(angle_deg), math.radians(elevation_deg)
    cam.location = center + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * dist
    cam.rotation_euler = (center - cam.location).to_track_quat('-Z', 'Y').to_euler()


def render(rig, folder, frames=12, size=1080, samples=128, region="head", lights="studio"):
    """Render ``frames`` evenly spaced views; returns the PNG paths."""
    if frames < 1:
        raise ValueError("frames must be at least 1")
    os.makedirs(folder, exist_ok=True)
    cam, center, dist = setup(rig, region, lights, size=size, samples=samples)
    paths = []
    for i in range(frames):
        place_camera(cam, center, dist, 360.0 * i / frames)
        p = os.path.join(folder, f"{rig.name}_{region}_{lights}_{i:03d}.png")
        bpy.context.scene.render.filepath = p
        bpy.ops.render.render(write_still=True)
        paths.append(p)
    return paths
