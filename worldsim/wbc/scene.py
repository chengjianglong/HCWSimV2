"""MuJoCo scene of a room/world spec: floor, every collider as a static box at its real height, robots attached at
spawn points, people and cars as mocap bodies (moved by the kinematic world env, felt by the robots).

The same colliders drive the torch env and the Blender build, so the three stay consistent.
"""
import math

import mujoco
import numpy as np

from .. import room_spec, world_spec
from ..robots.model import load_spec
from ..robots.registry import load_registry

HUMAN_RADIUS, HUMAN_HEIGHT = 0.22, 1.7


def spec_layout(spec_path):
    return world_spec.layout(world_spec.load_world(spec_path)) if world_spec.is_world(spec_path) \
        else room_spec.layout(room_spec.load_spec(spec_path))


def add_static(spec, L, rgba=(0.75, 0.74, 0.72, 1)):
    """Floor (covering the bounds) and the colliders of layout dict L as boxes."""
    x0, y0, x1, y1 = L["bounds"]
    wb = spec.worldbody
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[(x0 + x1) / 2, (y0 + y1) / 2, 0],
                size=[(x1 - x0) / 2 + 1, (y1 - y0) / 2 + 1, 0.05], rgba=[0.55, 0.55, 0.52, 1], friction=[1.0, 0.02, 0.01],
                contype=1, conaffinity=1)
    for c in L["colliders"]:
        h = float(c.get("height", 1.0))
        wb.add_geom(name=f"col/{c['name']}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[c["cx"], c["cy"], h / 2],
                    size=[c["hx"], c["hy"], h / 2], euler=[0, 0, c["theta"]], rgba=list(rgba), contype=1, conaffinity=1)
    light = wb.add_light(pos=[(x0 + x1) / 2, (y0 + y1) / 2, 12], dir=[0, 0, -1])
    light.castshadow = False


def add_mocap_people(spec, n):
    for i in range(n):
        b = spec.worldbody.add_body(name=f"human{i}", mocap=True, pos=[0, 0, -10])
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[HUMAN_RADIUS, HUMAN_HEIGHT / 2 - HUMAN_RADIUS, 0],
                   pos=[0, 0, HUMAN_HEIGHT / 2], rgba=[0.8, 0.55, 0.4, 1])


def add_mocap_cars(spec, n, size):
    L, W, H = size
    for i in range(n):
        b = spec.worldbody.add_body(name=f"car{i}", mocap=True, pos=[0, 0, -10])
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[L / 2, W / 2, H / 2], pos=[0, 0, H / 2], rgba=[0.3, 0.3, 0.6, 1])


def attach_robot(spec, rid, prefix, which="physics"):
    child = load_spec(rid, which)
    frame = spec.worldbody.add_frame()
    frame.attach_body(child.worldbody.first_body(), prefix, "")


def build_scene(spec_path, robots=(), n_people=0, n_cars=0, car_size=(4.5, 1.85, 1.45), timestep=0.002):
    """robots: list of robot ids (attached with prefixes r0/, r1/, ...). Returns (MjModel, layout dict)."""
    L = spec_layout(spec_path)
    s = mujoco.MjSpec()
    s.option.timestep = timestep
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 720
    add_static(s, L)
    reg = load_registry()
    for i, rid in enumerate(robots):
        if rid not in reg:
            raise KeyError(rid)
        attach_robot(s, rid, f"r{i}/")
    add_mocap_people(s, n_people)
    add_mocap_cars(s, n_cars, car_size)
    return s, L


def set_mocap(m, d, name, xy, yaw, z=0.0):
    mid = m.body(name).mocapid[0]
    d.mocap_pos[mid] = [xy[0], xy[1], z]
    d.mocap_quat[mid] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]


def hide_mocap(m, d, name):
    d.mocap_pos[m.body(name).mocapid[0]] = [0, 0, -10]


def count_static_geoms(m):
    return sum(1 for g in range(m.ngeom) if m.geom(g).name.startswith("col/"))


def yaw_from_quat(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
