"""Humanoid robots in Blender (bpy + numpy): build a robot from its export (assets/robots/<id>/blender/tree.json and
per-link .glb, made by worldsim.robots.to_blender) and animate it.

Hierarchy per robot: <name>_root (the base body; keyed from the rollout) -> per body: <name>/<body>/rest (fixed
transform from the parent) -> <name>/<body>/joint (keyed rotation about the joint axis, or slide) -> the link mesh.

Two ways to animate:
  * kinematic rollouts (world env): pos [T,2] + yaw [T]; the legs play the robot's gait library (gait.npz), the
    cycle chosen by speed and the phase advanced by distance / stride, like blender/rocketbox.py does for humans.
  * physics rollouts (evaluate.py --physics): base pose [T,7] and joint angles [T,J] straight from MuJoCo.
"""
import json
import math
import os

import bpy
import numpy as np
from mathutils import Quaternion

import common as C
from build_human import _fcurve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROBOT_DIR = os.path.join(ROOT, "assets", "robots")
LIB = "robot_library"


def available():
    return sorted(r for r in os.listdir(ROBOT_DIR) if os.path.exists(os.path.join(ROBOT_DIR, r, "blender", "tree.json"))) \
        if os.path.isdir(ROBOT_DIR) else []


def load_tree(rid):
    with open(os.path.join(ROBOT_DIR, rid, "blender", "tree.json")) as f:
        return json.load(f)


def _library_mesh(rid, fn):
    """Import a link .glb once into a hidden library collection; return its mesh objects (to be linked-duplicated)."""
    key = f"{rid}/{fn}"
    lib = C.get_collection(LIB)
    lib.hide_render = True
    lib.hide_viewport = True
    found = [o for o in lib.objects if o.get("robot_link") == key]
    if found:
        return found
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(ROBOT_DIR, rid, "blender", fn))
    new = [o for o in set(bpy.data.objects) - before]
    meshes = []
    for o in new:
        if o.type == "MESH":
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
            o["robot_link"] = key
            C._move_to(o, lib)
            meshes.append(o)
    for o in new:
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    return meshes


def import_robot(rid, name, collection=None):
    """Build robot `rid` as `name`; returns dict(root, joints={joint name: (empty, type, axis)}, tree)."""
    tree = load_tree(rid)
    col = collection or C.get_collection("robots")
    root = C.empty(f"{name}_root", collection=col)
    frames, joints = [], {}
    for b in tree["bodies"]:
        if b["parent"] < 0:  # the base: its frame is the root empty
            frame = root
        else:
            rest = C.empty(f"{name}/{b['name']}/rest", collection=col)
            rest.parent = frames[b["parent"]]
            rest.location = b["pos"]
            rest.rotation_mode = "QUATERNION"
            rest.rotation_quaternion = b["quat"]
            frame = rest
            j = b["joint"]
            if j and j["type"] in ("hinge", "slide"):
                je = C.empty(f"{name}/{b['name']}/joint", collection=col)
                je.parent = rest
                je.location = j["pos"]
                je.rotation_mode = "QUATERNION"
                joints[j["name"]] = (je, j["type"], np.array(j["axis"], dtype=float), np.array(j["pos"], dtype=float))
                frame = je
                if np.linalg.norm(j["pos"]) > 1e-6:
                    off = C.empty(f"{name}/{b['name']}/frame", collection=col)
                    off.parent = je
                    off.location = [-v for v in j["pos"]]
                    frame = off
        frames.append(frame)
        if b["mesh"]:
            for src in _library_mesh(rid, b["mesh"]):
                o = src.copy()  # linked duplicate: shares the mesh data
                o.name = f"{name}/{b['name']}"
                col.objects.link(o)
                o.parent = frame
                o.matrix_parent_inverse.identity()
                o.matrix_basis = src.matrix_world.copy()
    root["robot"] = rid
    return dict(root=root, joints=joints, tree=tree, name=name,
                frames={b["name"]: f for b, f in zip(tree["bodies"], frames)})


def pose_joints(robot, names, q):
    """Set a static joint pose (no keyframes)."""
    for n, v in zip(names, q):
        if n in robot["joints"]:
            je, kind, axis, jpos = robot["joints"][n]
            if kind == "hinge":
                je.rotation_quaternion = Quaternion(axis, float(v))
            else:
                je.location = list(jpos + axis * float(v))


def key_joints(robot, names, Q, frames):
    """Q [T, J] joint angles -> quaternion/location fcurves on the joint empties."""
    for k, n in enumerate(names):
        if n not in robot["joints"]:
            continue
        je, kind, axis, jpos = robot["joints"][n]
        je.animation_data_create()
        act = bpy.data.actions.new(f"{je.name}_act")
        je.animation_data.action = act
        a = Q[:, k]
        if kind == "hinge":
            w, s = np.cos(a / 2), np.sin(a / 2)
            for i, comp in enumerate((w, s * axis[0], s * axis[1], s * axis[2])):
                _fcurve(act, "rotation_quaternion", i, frames, comp)
        else:
            for i in range(3):
                _fcurve(act, "location", i, frames, jpos[i] + axis[i] * a)


def _key_root(root, frames, xyz, rpy):
    root.rotation_mode = "XYZ"  # applied X (roll), then Y (pitch), then Z (yaw)
    root.animation_data_create()
    act = bpy.data.actions.new(f"{root.name}_act")
    root.animation_data.action = act
    for i in range(3):
        _fcurve(act, "location", i, frames, xyz[:, i])
        _fcurve(act, "rotation_euler", i, frames, rpy[:, i])


def _smooth(x, k):
    if k <= 1:
        return x
    pad = np.pad(x, (k, k), mode="edge")
    return np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), mode="same")[k:-k]


def gait_motion(rid, pos, yaw, dt):
    """Kinematic rollout -> (joint_names, Q [T, J], root xyz [T, 3], root rpy [T, 3]) from the gait library."""
    g = np.load(os.path.join(ROBOT_DIR, rid, "gait.npz"))
    speeds, q, stride = g["speeds"], g["q"], g["stride"]
    P = q.shape[1]
    T = len(pos)
    step = np.r_[0.0, np.linalg.norm(np.diff(pos, axis=0), axis=1)]
    v = _smooth(step / dt, 3)
    w = np.r_[0.0, np.abs(np.diff(np.unwrap(yaw))) / dt]
    v_anim = np.maximum(v, 0.15 * _smooth(w, 3))  # turning on the spot still steps
    d = np.diff(pos, axis=0, prepend=pos[:1])
    fwd = d[:, 0] * np.cos(yaw) + d[:, 1] * np.sin(yaw)
    sign = np.where(_smooth(fwd, 3) < -1e-4, -1.0, 1.0)
    # blend between the two nearest recorded speeds
    vk = np.clip(v_anim, speeds[0], speeds[-1])
    hi = np.clip(np.searchsorted(speeds, vk), 1, len(speeds) - 1)
    lo = hi - 1
    a = (vk - speeds[lo]) / np.maximum(speeds[hi] - speeds[lo], 1e-6)
    st = stride[lo] + (stride[hi] - stride[lo]) * a
    phase = np.cumsum(sign * v_anim * dt / np.maximum(st, 0.05))
    walk = np.clip((v_anim - 0.04) / 0.2, 0, 1)
    walk = walk * walk * (3 - 2 * walk)

    def sample(arr):  # arr [K, P, ...] at (speed blend, phase) per frame
        x = np.mod(phase, 1.0) * P - 0.5
        i0 = np.floor(x).astype(int) % P
        i1 = (i0 + 1) % P
        f = (x - np.floor(x)).reshape(-1, *([1] * (arr.ndim - 2)))
        aa = a.reshape(-1, *([1] * (arr.ndim - 2)))
        at = lambda k: arr[k, i0] * (1 - f) + arr[k, i1] * f  # noqa: E731
        return at(lo) * (1 - aa) + at(hi) * aa

    stand = q[0].mean(0)
    wv = walk.reshape(-1, 1)
    Q = stand * (1 - wv) + sample(q) * wv
    dz = g["root_dz"][0].mean() * (1 - walk) + sample(g["root_dz"]) * walk
    pitch = sample(g["root_pitch"]) * walk + g["root_pitch"][0].mean() * (1 - walk)
    roll = sample(g["root_roll"]) * walk
    xyz = np.c_[pos[:, 0], pos[:, 1], float(g["root_height"]) + dz]
    rpy = np.c_[roll, pitch, np.unwrap(yaw)]
    del T
    return [str(n) for n in g["joint_names"]], Q, xyz, rpy


def animate_robot(robot, pos=None, yaw=None, dt=None, base=None, qpos=None, joint_names=None, frame_start=1):
    """Kinematic (pos, yaw, dt) or physics (base [T,7] xyz+quat wxyz, qpos [T,J] with joint_names) animation."""
    if base is not None:
        T = len(base)
        q = base[:, 3:7]
        w, x, y, z = q.T
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
        yw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        names, Q, xyz, rpy = joint_names, qpos, base[:, :3], np.c_[roll, pitch, yw]
    else:
        T = len(pos)
        names, Q, xyz, rpy = gait_motion(robot["tree"]["robot"], np.asarray(pos), np.asarray(yaw), float(dt))
    frames = np.arange(T, dtype=np.float32) + frame_start
    _key_root(robot["root"], frames, xyz, rpy)
    key_joints(robot, names, Q, frames)


def head_body(rid):
    """Body the follow camera tracks (the head camera's body)."""
    tree = load_tree(rid)
    names = [b["name"] for b in tree["bodies"]]
    for n in ("head", "head_link", "torso_link", "link_lumbar_pitch"):
        if n in names:
            return n
    return names[0]


def lineup(ids, spacing=1.2):
    """All robots side by side in their home pose, facing -y (towards a camera at -y); for checks and README art."""
    out = []
    for i, rid in enumerate(ids):
        r = import_robot(rid, f"{rid}_lineup")
        t = r["tree"]
        r["root"].location = ((i - (len(ids) - 1) / 2) * spacing, 0.0, t["root_height"])
        r["root"].rotation_mode = "XYZ"
        r["root"].rotation_euler = (0, 0, -math.pi / 2)
        pose_joints(r, t["joint_names"], t["home"])
        out.append(r)
    return out
