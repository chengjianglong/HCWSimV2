"""Export a robot for Blender: one .glb per body (its visual geoms, in the body frame, with their colours) and a
tree.json with the kinematic tree, so blender/robots.py needs neither a URDF/MJCF parser nor MuJoCo.

    python -m worldsim.robots.to_blender                  # every available robot -> assets/robots/<id>/blender/
    python -m worldsim.robots.to_blender unitree_g1

tree.json:
  bodies: [{name, parent (index, -1 = root), pos, quat (wxyz, rest pose relative to the parent),
            joint: {name, type: hinge|slide|free|null, axis, pos} , mesh: "<file>.glb" or null}]
  joint_names: actuated joints in qpos order (what `qpos` arrays in rollouts refer to), home: their standing angles,
  root_height: pelvis height of the standing pose.
"""
import json
import os
import sys

import mujoco
import numpy as np
import trimesh

from .model import RobotModel
from .registry import ROBOT_DIR, available

_JT = {int(mujoco.mjtJoint.mjJNT_HINGE): "hinge", int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
       int(mujoco.mjtJoint.mjJNT_FREE): "free", int(mujoco.mjtJoint.mjJNT_BALL): "ball"}


def visual_geoms(m):
    """Geoms to render: the visual-only meshes when the model has them (contype = conaffinity = 0), else all."""
    robot = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0]
    vis = [g for g in robot if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0
           and int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH)]
    if vis:  # visual meshes, plus small visual-only primitives (joint covers)
        return [g for g in robot if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0]
    return robot


def geom_mesh(m, g, override=None):
    t, s = int(m.geom_type[g]), m.geom_size[g]
    G = mujoco.mjtGeom
    if t == int(G.mjGEOM_MESH):
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        mesh = trimesh.Trimesh(v.copy(), f.copy(), process=False)
    elif t == int(G.mjGEOM_BOX):
        mesh = trimesh.creation.box(extents=2 * s)
    elif t == int(G.mjGEOM_SPHERE):
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=s[0])
    elif t == int(G.mjGEOM_CAPSULE):
        mesh = trimesh.creation.capsule(height=2 * s[1], radius=s[0], count=[16, 8])
    elif t == int(G.mjGEOM_CYLINDER):
        mesh = trimesh.creation.cylinder(radius=s[0], height=2 * s[1], sections=24)
    elif t == int(G.mjGEOM_ELLIPSOID):
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        mesh.apply_scale(s)
    else:
        return None
    T = np.eye(4)
    T[:3, :3] = _rot(m.geom_quat[g])
    T[:3, 3] = m.geom_pos[g]
    mesh.apply_transform(T)
    rgba = m.geom_rgba[g]
    if m.geom_matid[g] >= 0:
        rgba = m.mat_rgba[m.geom_matid[g]]
    if override is not None and 0.3 * rgba[0] + 0.59 * rgba[1] + 0.11 * rgba[2] > 0.25:
        rgba = np.asarray(override, dtype=float)
    mesh.apply_transform(Z_UP_TO_GLTF)
    mesh.visual = trimesh.visual.TextureVisuals(material=_material(rgba))
    return mesh


# glTF is y-up; Blender's importer turns (x, y, z) into (x, -z, y), so writing (x, z, -y) round-trips our z-up frame
Z_UP_TO_GLTF = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float)
_mats = {}


def _material(rgba):
    """One glTF PBR material per colour; dark parts slightly metallic, light shells satin plastic."""
    key = tuple(np.round(np.clip(rgba, 0, 1), 3))
    if key not in _mats:
        lum = 0.3 * key[0] + 0.59 * key[1] + 0.11 * key[2]
        _mats[key] = trimesh.visual.material.PBRMaterial(
            name=f"robot_{len(_mats)}", baseColorFactor=[*key[:3], 1.0],
            metallicFactor=0.35 if lum < 0.3 else 0.05, roughnessFactor=0.45 if lum < 0.3 else 0.35)
    return _mats[key]


def _rot(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=float))
    return R.reshape(3, 3)


def export(rid, out=None):
    rm = RobotModel(rid, "visual")
    m = rm.m
    out = out or os.path.join(ROBOT_DIR, rid, "blender")
    os.makedirs(out, exist_ok=True)
    geoms = visual_geoms(m)
    override = rm.entry.get("render", {}).get("rgba")
    bodies = []
    for b in range(1, m.nbody):
        parts = [geom_mesh(m, g, override) for g in geoms if m.geom_bodyid[g] == b]
        parts = [p for p in parts if p is not None]
        fn = None
        if parts:
            fn = f"{m.body(b).name}.glb"
            trimesh.Scene(parts).export(os.path.join(out, fn))
        jnt = None
        if m.body_jntnum[b] > 1:
            raise ValueError(f"{rid}: body {m.body(b).name} has {m.body_jntnum[b]} joints (one supported)")
        if m.body_jntnum[b] == 1:
            j = m.body_jntadr[b]
            jnt = {"name": m.joint(j).name, "type": _JT[int(m.jnt_type[j])], "axis": m.jnt_axis[j].tolist(),
                   "pos": m.jnt_pos[j].tolist()}
        bodies.append({"name": m.body(b).name, "parent": int(m.body_parentid[b]) - 1, "pos": m.body_pos[b].tolist(),
                       "quat": m.body_quat[b].tolist(), "joint": jnt, "mesh": fn})
    home = rm.home()
    tree = {"robot": rid, "approximation": rm.entry["approximation"], "bodies": bodies,
            "joint_names": rm.joint_names, "home": home[rm.qadr].tolist(),
            "root_height": float(home[2]) if rm.free else 0.0, "height": rm.height()}
    with open(os.path.join(out, "tree.json"), "w") as f:
        json.dump(tree, f, indent=1)
    return out, len(bodies), sum(b["mesh"] is not None for b in bodies)


def main(argv):
    for rid in argv or available():
        out, nb, nm = export(rid)
        print(f"[to_blender] {rid}: {nb} bodies, {nm} meshes -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
