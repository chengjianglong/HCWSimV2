"""Arm trajectories for a robot cook: per-frame hand targets -> joint angles, by MuJoCo IK (numpy, no Blender).

    python -m worldsim.robots.ik_traj request.json result.json

Called by blender/chop_robot.py (Blender's Python has no MuJoCo). The request holds the robot id, its base pose and,
per frame, the task targets of both hands (world coordinates), how far each hand is engaged in the task (0 = rest
pose, 1 = on the target) and the grip closure. Each frame starts from the previous solution, so the arms move
smoothly. The result holds the visual model's joint names, joint angles per frame, the reached hand points and the
remaining error.
"""
import json
import math
import sys

import numpy as np

from .model import RobotModel
from .registry import load_registry

ARM_KEYS = ("shoulder", "elbow", "wrist")
HAND_KEYS = ("hand", "finger", "gripper", "thumb", "index", "middle")


def arm_joints(rm, side):
    return [n for n in rm.joint_names if n.startswith(side) or f"_{side}_" in n or n.startswith(f"link_{side}")
            if any(k in n for k in ARM_KEYS) and not any(k in n for k in HAND_KEYS)]


def hand_joints(rm, side):
    return [n for n in rm.joint_names if (side in n) and any(k in n for k in HAND_KEYS)]


def solve(req):
    rid = req["robot"]
    r = load_registry()[rid]
    rm = RobotModel(rid, "visual")
    q = rm.home()
    x, y = req["base"]["pos"][:2]
    yaw = req["base"]["yaw"]
    q[0:2] = [x, y]
    q[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    ee = {"right": r["ee"]["right"], "left": r["ee"]["left"]}
    off = {side: rm.tool_offset(b) for side, b in ee.items()}
    rm.fk(q)
    rest = {side: rm.point(b, off[side]) for side, b in ee.items()}
    joints = arm_joints(rm, "right") + arm_joints(rm, "left")
    hands = {side: hand_joints(rm, side) for side in ee}
    home = q.copy()
    out_q, out_pts, out_err = [], [], []
    for fr in req["frames"]:
        tg, offs = {}, {}
        for side, b in ee.items():
            w = float(fr.get(f"w_{side}", 0.0))
            p = rest[side] if fr.get(side) is None else rest[side] + w * (np.asarray(fr[side]) - rest[side])
            tg[b] = (p, None)
            offs[b] = off[side]
        q, err = rm.ik(tg, q, joints=joints, iters=60, offsets=offs)
        for side in ee:  # hands: open at rest, closed by the grip value
            g = float(fr.get(f"grip_{side}", 0.0))
            for n in hands[side]:
                k = rm.joint_names.index(n)
                a = rm.qadr[k]
                if "gripper" in n:  # parallel gripper (stand-ins): range [closed, open]
                    q[a] = rm.hi[k] - g * (rm.hi[k] - rm.lo[k]) * 0.8
                else:
                    mid = 0.5 * (rm.lo[k] + rm.hi[k]) if np.isfinite(rm.lo[k]) else home[a]
                    q[a] = home[a] + g * (mid - home[a])
        rm.fk(q)
        out_q.append(q[rm.qadr].tolist())
        out_pts.append({side: rm.point(b, off[side]).tolist() for side, b in ee.items()})
        out_err.append({side: float(np.linalg.norm(rm.point(b, off[side]) - tg[b][0])) for side, b in ee.items()})
    return dict(robot=rid, joint_names=rm.joint_names, qpos=out_q, hand_points=out_pts, ik_err=out_err,
                arm_joints=joints, hand_joints=hands, tool_offset={k: v.tolist() for k, v in off.items()},
                base=dict(pos=q[:3].tolist(), quat_wxyz=q[3:7].tolist()))


def main(argv):
    with open(argv[0]) as f:
        req = json.load(f)
    res = solve(req)
    with open(argv[1], "w") as f:
        json.dump(res, f)
    e = max(max(x.values()) for x in res["ik_err"])
    print(f"[ik_traj] {req['robot']}: {len(res['qpos'])} frames, {len(res['arm_joints'])} arm joints, max error {e * 100:.1f} cm")


if __name__ == "__main__":
    main(sys.argv[1:])
