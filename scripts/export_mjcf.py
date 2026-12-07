#!/usr/bin/env python3
"""Export a room / kitchen / world spec (and optionally robots and a rollout) as a self-contained MuJoCo scene.

    python scripts/export_mjcf.py --spec configs/world.json --out export/world_mjcf
    python scripts/export_mjcf.py --spec configs/world.json --robots unitree_g1 figure02_approx --out export/world_g1
    python scripts/export_mjcf.py --rollout renders/phys.npz --out export/phys_mjcf   # spec, robots, people, cars from it

The scene holds the floor, every collider as a box at its real height (the colliders the torch env and Blender
use), the robots (MuJoCo models with their meshes copied next to scene.xml), people and cars as mocap bodies.
With --rollout, every --every-th frame becomes a keyframe (robots' joint angles from a physics rollout
(evaluate.py --physics), people and cars as mocap poses), so `python -m mujoco.viewer --mjcf out/scene.xml`
can step through it. Robots of a kinematic rollout stand at their recorded positions.
"""
import argparse
import json
import math
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    import mujoco

    from worldsim.wbc.scene import build_scene, count_static_geoms
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=os.path.join(ROOT, "configs", "world.json"))
    ap.add_argument("--robots", nargs="*", default=[], help="robot ids to place (configs/robots.json)")
    ap.add_argument("--rollout", help="evaluate.py .npz: take the robots, people and cars (and keyframes) from it")
    ap.add_argument("--every", type=int, default=10, help="keyframe every N rollout frames")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    data, robots, n_people, n_cars, car_size = None, list(a.robots), 0, 0, (4.5, 1.85, 1.45)
    if a.rollout:
        data = dict(np.load(a.rollout, allow_pickle=True))
        body = [str(b) for b in data.get("body", ["human"] * data["pos"].shape[1])]
        robots = [b for b in body if b != "human"]
        n_people = body.count("human")
        if "car_pos" in data:
            n_cars, car_size = data["car_pos"].shape[1], tuple(float(x) for x in data["car_size"])
        if str(data["kind"]) == "world" and a.spec.endswith("room.json"):
            a.spec = os.path.join(ROOT, "configs", "world.json")
    s, L = build_scene(a.spec, robots, n_people=n_people, n_cars=n_cars, car_size=car_size)
    s.modelname = os.path.splitext(os.path.basename(a.spec))[0]
    m = s.compile()
    if data is not None:
        add_keyframes(s, m, data, robots, a.every)
    # copy every mesh/texture next to the scene and point the XML at the copies (to_xml compiles, so the spec keeps
    # its absolute paths and the text is rewritten)
    os.makedirs(os.path.join(a.out, "assets"), exist_ok=True)
    xml = s.to_xml()
    for kind in (s.meshes, s.textures):
        for it in kind:
            if it.file and os.path.isabs(it.file):
                rel = os.path.join("assets", f"{it.name.replace('/', '_')}{os.path.splitext(it.file)[1]}")
                shutil.copy(it.file, os.path.join(a.out, rel))
                xml = xml.replace(f'file="{it.file}"', f'file="{rel}"')
    path = os.path.join(a.out, "scene.xml")
    with open(path, "w") as f:
        f.write(xml)
    check = mujoco.MjModel.from_xml_path(path)
    info = dict(spec=os.path.relpath(a.spec, ROOT), robots=robots, people=n_people, cars=n_cars,
                colliders=len(L["colliders"]), static_geoms=count_static_geoms(check), keyframes=check.nkey,
                bodies=check.nbody, meshes=check.nmesh)
    with open(os.path.join(a.out, "info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"[mjcf] {path}: {json.dumps(info)}")


def add_keyframes(s, m, data, robots, every):
    """Keyframes from a rollout: robot base + joints (physics rollouts) or base only, mocap people/cars."""
    import mujoco
    from worldsim.robots.model import RobotModel
    body = [str(b) for b in data["body"]]
    people = [i for i, b in enumerate(body) if b == "human"]
    bots = [i for i, b in enumerate(body) if b != "human"]
    d = mujoco.MjData(m)
    T = data["pos"].shape[0]
    homes = {}
    for k, i in enumerate(bots):
        homes[i] = RobotModel(body[i], "physics")
    for t in range(0, T, every):
        mujoco.mj_resetData(m, d)
        for k, i in enumerate(bots):
            pre = f"r{k}/"
            rm = homes[i]
            jroot = next(j for j in range(m.njnt) if m.joint(j).name.startswith(pre)
                         and int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE))
            q0 = m.jnt_qposadr[jroot]
            home = rm.home()
            if "robot_base" in data and not np.isnan(data["robot_base"][t, i, 0]):
                d.qpos[q0:q0 + 7] = data["robot_base"][t, i]
                names = [str(n) for n in data["robot_joints"][i][:int(data["robot_nq"][i])]]
                for n, v in zip(names, data["robot_qpos"][t, i]):
                    try:
                        d.qpos[m.joint(pre + n).qposadr[0]] = v
                    except KeyError:  # visual-only joint (hands) not in the physics model
                        pass
            else:
                yaw = float(data["yaw"][t, i])
                d.qpos[q0:q0 + 7] = [*data["pos"][t, i], home[2], math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
                for n, adr in zip(rm.joint_names, rm.qadr):
                    d.qpos[m.joint(pre + n).qposadr[0]] = home[adr]
        for j, i in enumerate(people):
            mid = m.body(f"human{j}").mocapid[0]
            yaw = float(data["yaw"][t, i])
            d.mocap_pos[mid] = [*data["pos"][t, i], 0]
            d.mocap_quat[mid] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        for c in range(data["car_pos"].shape[1] if "car_pos" in data else 0):
            mid = m.body(f"car{c}").mocapid[0]
            yaw = float(data["car_yaw"][t, c])
            d.mocap_pos[mid] = [*data["car_pos"][t, c], 0]
            d.mocap_quat[mid] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        s.add_key(name=f"t{t:05d}", time=float(t * data["dt"]), qpos=d.qpos.copy(), mpos=d.mocap_pos.flatten().copy(),
                  mquat=d.mocap_quat.flatten().copy())


if __name__ == "__main__":
    main()
