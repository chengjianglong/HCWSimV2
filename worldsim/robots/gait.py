"""Gait library of a robot: one walking cycle per speed, for rendering kinematic (world-env) rollouts.

    python -m worldsim.robots.gait                # every available robot -> assets/robots/<id>/gait.npz
    python -m worldsim.robots.gait unitree_g1 --procedural

Recorded from the robot's physics walker (worldsim.wbc.controllers) when it has one: the robot walks at each speed in
MuJoCo and its joint angles and base height/tilt are averaged per phase bin over several cycles. Otherwise
(and for joints the walker does not drive, e.g. the arms of a legs-only policy) a procedural cycle from
worldsim.gait is mapped onto the robot's pitch joints, with signs taken from each joint's axis so it works for any
joint convention.

gait.npz: speeds [K] (measured), q [K, P, J] joint angles (visual-model joint order, `joint_names`),
root_dz / root_pitch / root_roll [K, P] base offsets, stride [K] metres per cycle, period [K] seconds, source.
Blender (blender/robots.py) picks the cycle by speed and advances the phase by distance / stride.
"""
import argparse
import os
import sys

import mujoco
import numpy as np

from .. import gait as human_gait
from .model import RobotModel
from .registry import ROBOT_DIR, agent_params, available

P = 32  # phase bins


def pitch_joints(rm, q):
    """Leg/arm pitch joints of the visual model and the sign that maps a world-pitch angle (about +y, robot facing +x)
    to the joint angle. {(role, side): (index into joint_names, sign)}."""
    m, d = rm.m, rm.d
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    roles = {"hip": ("hip_pitch",), "knee": ("knee",), "ankle": ("ankle_pitch", "ankle_joint", "ankle_link"),
             "shoulder": ("shoulder_pitch",), "elbow": ("elbow",)}
    out = {}
    for i, (j, name) in enumerate(zip(rm.joints, rm.joint_names)):
        side = "L" if "left" in name else "R" if "right" in name else None
        if side is None:
            continue
        axis = d.xaxis[j]
        if abs(axis[1]) < 0.7:  # not a pitch joint (e.g. elbow_yaw)
            continue
        for role, keys in roles.items():
            if any(k in name for k in keys) and (role, side) not in out:
                out[(role, side)] = (i, float(np.sign(axis[1])))
    return out


def procedural(rm, speeds, home, stride_at):
    """Human-like cycle mapped onto the robot's pitch joints (angles scaled by the robot's leg length)."""
    pj = pitch_joints(rm, home)
    phi = 2 * np.pi * (np.arange(P) + 0.5) / P
    K, J = len(speeds), len(rm.joints)
    q = np.tile(home[rm.qadr], (K, P, 1))
    dz = np.zeros((K, P))
    for k, v in enumerate(speeds):
        h = human_gait.joint_angles(phi, np.full(P, v * 1.3 / max(speeds.max(), 1e-3)))  # robot's max ~ human 1.3
        cols = dict(zip(human_gait.JOINTS, h.T))
        for side in "LR":
            theta = {"hip": -cols[f"hip_{side}"], "knee": cols[f"knee_{side}"],
                     "shoulder": -cols[f"shoulder_{side}"], "elbow": -(cols[f"elbow_{side}"] - 0.15)}
            theta["ankle"] = -(theta["hip"] + theta["knee"]) - cols[f"ankle_{side}"] * 0.5
            for role, th in theta.items():
                if (role, side) in pj:
                    i, s = pj[(role, side)]
                    q[k, :, i] += s * th * (0.7 if role in ("hip", "knee", "ankle") else 0.6)
        dz[k] = -0.5 * cols["pelvis_bob"]
    stride = np.array([stride_at(v) for v in speeds])
    period = np.where(speeds > 1e-3, stride / np.maximum(speeds, 1e-3), 0.8)
    return dict(q=q, root_dz=dz, root_pitch=np.zeros((K, P)), root_roll=np.zeros((K, P)), stride=stride,
                period=period, joints_driven=np.zeros(J, dtype=bool))


def record(rid, speeds, seconds=6.0, settle=2.0):
    """Walk the physics robot at each speed; average joint angles and base motion per phase bin."""
    from ..wbc.controllers import make_controller, yaw_of
    from .model import load_spec
    spec = load_spec(rid, "physics")
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=1, conaffinity=1)
    m = spec.compile()
    d = mujoco.MjData(m)
    ctl = make_controller(rid, m)
    if ctl is None:
        return None
    if hasattr(ctl, "scales"):
        m.opt.timestep = ctl.scales["simulation_dt"]
    names = ctl.joint_names if hasattr(ctl, "joint_names") else ctl.spec.joint_names
    out = []
    for v in speeds:
        mujoco.mj_resetData(m, d)
        ctl.reset()
        ctl.home_qpos(d)
        mujoco.mj_forward(m, d)
        steps, rows = int(seconds / m.opt.timestep), []
        x0 = None
        for i in range(steps):
            ctl.control(m, d, (v, 0.0, 0.0), m.opt.timestep)
            mujoco.mj_step(m, d)
            t = (i + 1) * m.opt.timestep
            if t >= settle and i % 5 == 0:
                s = ctl.slot
                pos, quat = d.qpos[s.q0:s.q0 + 3].copy(), d.qpos[s.q0 + 3:s.q0 + 7].copy()
                if x0 is None:
                    x0 = (t, pos[:2].copy())
                # tilt in the heading frame
                yaw = yaw_of(quat)
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, quat)
                R = R.reshape(3, 3)
                c, sn = np.cos(-yaw), np.sin(-yaw)
                Rh = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]]) @ R
                pitch = float(np.arcsin(np.clip(-Rh[2, 0], -1, 1)))
                roll = float(np.arctan2(Rh[2, 1], Rh[2, 2]))
                rows.append((ctl.phase, pos[2], pitch, roll, d.qpos[s.qadr].copy()))
        if min(r[1] for r in rows) < 0.5 * rows[0][1]:
            raise RuntimeError(f"{rid} fell while recording the gait at {v} m/s")
        speed = float(np.linalg.norm(pos[:2] - x0[1]) / max(t - x0[0], 1e-6))
        ph = np.array([r[0] for r in rows])
        b = np.minimum((ph * P).astype(int), P - 1)
        qs = np.stack([r[4] for r in rows])
        zs, ps, rs = (np.array([r[k] for r in rows]) for k in (1, 2, 3))
        mean = lambda a: np.stack([a[b == i].mean(0) for i in range(P)])  # noqa: E731
        period = getattr(ctl, "period", None) or ctl.spec.period
        out.append(dict(speed=speed, q=mean(qs), z=mean(zs), pitch=mean(ps), roll=mean(rs), period=period))
    return names, out


def build(rid, procedural_only=False):
    rm = RobotModel(rid, "visual")
    home = rm.home()
    ag = agent_params(rid)
    speeds = np.linspace(0.0, ag["max_speed"], 5)
    stride_at = lambda v: max(ag["stride"] * min(1.0, 0.4 + 0.6 * v / ag["max_speed"]), 0.2)  # noqa: E731
    g = procedural(rm, speeds, home, stride_at)
    source = "procedural"
    rec = None if procedural_only else record(rid, speeds)
    if rec is not None:
        names, cycles = rec
        idx = [rm.joint_names.index(n) for n in names if n in rm.joint_names]
        src = [i for i, n in enumerate(names) if n in rm.joint_names]
        speeds = np.array([c["speed"] for c in cycles])
        speeds[0] = 0.0
        for k, c in enumerate(cycles):
            g["q"][k][:, idx] = c["q"][:, src]
            g["root_dz"][k] = c["z"] - home[2]
            g["root_pitch"][k], g["root_roll"][k] = c["pitch"], c["roll"]
        g["period"] = np.array([c["period"] for c in cycles])
        g["stride"] = np.maximum(speeds * g["period"], 0.05)
        g["joints_driven"][idx] = True
        source = "physics"
        # a walker that saturates below the commanded speed: keep only cycles faster than the previous one
        # (Blender looks the cycle up by speed, so speeds must increase)
        keep = [0]
        for k in range(1, len(speeds)):
            if speeds[k] > speeds[keep[-1]] + 0.02:
                keep.append(k)
        speeds = speeds[keep]
        for key in ("q", "root_dz", "root_pitch", "root_roll", "stride", "period"):
            g[key] = g[key][keep]
    path = os.path.join(ROBOT_DIR, rid, "gait.npz")
    np.savez(path, speeds=speeds, joint_names=np.array(rm.joint_names), home=home[rm.qadr], root_height=home[2],
             source=source, **g)
    return path, source, speeds


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("robots", nargs="*")
    ap.add_argument("--procedural", action="store_true", help="skip the physics recording")
    a = ap.parse_args(argv)
    for rid in a.robots or available():
        path, source, speeds = build(rid, a.procedural)
        print(f"[gait] {rid}: {source}, speeds {np.round(speeds, 2).tolist()} -> {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
