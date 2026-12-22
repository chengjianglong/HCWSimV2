"""Human walking retargeted to a robot's joints: the reference for train_loco.py --reward human.

The reference is the Rocketbox motion capture (assets/human_gait.npz, made by blender/extract_gait.py): hip flexion
and abduction, knee flexion, ankle dorsiflexion, shoulder and elbow flexion over one cycle, phase 0 at left heel
strike, for walks of 0.8-1.5 m/s. For a robot:

  * joint mapping: on the robot's physics model, finite differences of forward kinematics give, per leg joint, which
    anatomical angle it moves and in which direction (hip pitch -> thigh forward, knee -> bend, ankle pitch -> toes
    up, hip roll -> leg out), and the angle at q = 0; q_ref = (angle - angle_at_0) / slope. Shoulder and elbow
    directions come from worldsim.robots.upper_body.ArmSwing.
  * size: speeds and times scale with leg length L the way they do between people (Froude similarity: the same
    v / sqrt(g L) walks alike). The gait period of a robot is the human period at its top world speed, scaled by
    sqrt(L_robot / L_human) and kept within [0.8, 1.05] s; at lower speeds the swing of hips, ankles and arms shrinks
    with the stride (people shorten their steps when they slow down), the knee still lifts the foot.
"""
import functools
import os

import mujoco
import numpy as np

from .model import robot_model
from .registry import agent_params
from .upper_body import arm_swing, norm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = os.path.join(ROOT, "assets", "human_gait.npz")
G = 9.81
SWING = (0.6, 1.0)      # swing part of each leg's cycle (phase 0: that leg's heel strike)
CLEAR_KNEE, CLEAR_HIP, CLEAR_ANKLE = np.radians(25.0), np.radians(10.0), np.radians(8.0)   # extra swing knee / hip
                                                         # flexion and ankle dorsiflexion at mid-swing (toe clearance)
PERIOD_RANGE = (0.8, 1.05)   # up to ~115 steps a minute: a normal human cadence, and steadier than slower ones


@functools.lru_cache(maxsize=1)
def reference():
    """Male and female clips averaged per speed: dict(speed, period, stride, leg [S]; angles [S, P, 2, K])."""
    g = np.load(REF)
    clips = [str(c) for c in g["clips"]]
    groups = {}
    for i, c in enumerate(clips):
        groups.setdefault(c.split("_")[2], []).append(i)          # slow / neutral / fast
    keys = sorted(groups, key=lambda k: g["speed"][groups[k]].mean())
    pick = lambda a: np.stack([a[groups[k]].mean(0) for k in keys])  # noqa: E731
    return dict(speed=pick(g["speed"]), period=pick(g["period"]), stride=pick(g["stride"]), leg=float(g["leg"].mean()),
                angles=pick(g["angles"]), names=[str(n) for n in g["names"]])


def _anchor(m, d, j):
    return d.xanchor[j].copy()


class HumanGait:
    def __init__(self, rid, joint_names):
        """joint_names: the walker's joints (worldsim.wbc.loco_env.LocoSpec.joint_names, physics model)."""
        rm = robot_model(rid, "physics")
        m, d = rm.m, mujoco.MjData(rm.m)
        names = [norm(n) for n in rm.joint_names]
        jid = {n: rm.joints[i] for i, n in enumerate(names)}
        q0 = rm.home().copy()
        q0[rm.qadr] = 0.0                                      # all joints at zero
        self.ref = R = reference()
        K = {n: i for i, n in enumerate(R["names"])}

        def find(side, key, avoid=()):
            return next((n for n in names if side in n and key in n and not any(a in n for a in avoid)), None)

        def pose(q):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            Rb = d.xmat[1].reshape(3, 3)
            return Rb, d.xpos[1].copy()

        def measure(side, kind, q):
            """Anatomical angle `kind` of leg `side` at full pose q (radians)."""
            hip, knee, ank = find(side, "hip_pitch"), find(side, "knee"), find(side, "ankle_pitch") or find(side, "ankle")
            Rb, pb = pose(q)
            loc = lambda p: Rb.T @ (p - pb)  # noqa: E731   pelvis frame: x forward, y left, z up
            h, k, a = (loc(_anchor(m, d, jid[n])) for n in (hip, knee, ank))
            th, sh = k - h, a - k
            sgn = 1.0 if side == "left" else -1.0
            if kind == "hip_flex":
                return np.arctan2(th[0], -th[2])
            if kind == "hip_abd":
                return np.arctan2(sgn * th[1], -th[2])
            if kind == "knee_flex":
                return np.arctan2(th[0], -th[2]) - np.arctan2(sh[0], -sh[2])
            if kind == "ankle_dors":
                foot = int(m.jnt_bodyid[jid[ank]])
                Rf = d.xmat[foot].reshape(3, 3)
                fwd = Rb.T @ Rf @ self._toe[side]                  # a forward-pointing vector fixed to the foot
                return np.arctan2(fwd[2], fwd[0]) + np.arctan2(sh[0], -sh[2])  # foot pitch relative to the shank
            raise KeyError(kind)

        # the foot's forward direction, in the foot frame, at the zero pose (feet flat when the legs are straight)
        self._toe = {}
        Rb, _ = pose(q0)
        for side in ("left", "right"):
            ank = find(side, "ankle_pitch") or find(side, "ankle")
            Rf = d.xmat[int(m.jnt_bodyid[jid[ank]])].reshape(3, 3)
            self._toe[side] = Rf.T @ Rb[:, 0]

        self.map = []                                          # (walker joint index, side, kind, zero, slope)
        kinds = (("hip_pitch", "hip_flex"), ("hip_roll", "hip_abd"), ("knee", "knee_flex"), ("ankle_pitch", "ankle_dors"))
        wj = [norm(n) for n in joint_names]
        for side in ("left", "right"):
            for key, kind in kinds:
                n = find(side, key)
                if key == "ankle_pitch" and n is None:
                    n = find(side, "ankle", avoid=("roll",))
                if n is None or n not in wj:
                    continue
                qa = m.jnt_qposadr[jid[n]]
                a0 = measure(side, kind, q0)
                qp, qm = q0.copy(), q0.copy()
                qp[qa] += 0.05
                qm[qa] -= 0.05
                slope = (measure(side, kind, qp) - measure(side, kind, qm)) / 0.1
                if abs(slope) < 0.5:
                    continue                                   # this joint does not move that angle
                self.map.append((wj.index(n), 0 if side == "left" else 1, K[kind], float(a0), float(slope)))
        # arms (robots whose walker simulates them): shoulder / elbow from the human reference
        sw = arm_swing(rid)
        for s_i, sd in enumerate(sw.sides):
            side = 0 if "left" in sd["sh"] else 1
            if sd["sh"] in wj:
                self.map.append((wj.index(sd["sh"]), side, K["sh_flex"], -sw.default[sd["sh"]] * sd["fwd"], float(sd["fwd"])))
            if sd["el"] and sd["el"] in wj:
                self.map.append((wj.index(sd["el"]), side, K["el_flex"], -sw.default[sd["el"]] * sd["el_dir"], float(sd["el_dir"])))
        lo, hi = rm.lo, rm.hi
        self.lim = {i: (lo[names.index(wj[i])], hi[names.index(wj[i])]) for i, *_ in self.map}
        # size: leg length = hip height when standing straight
        rm.d.qpos[:] = q0
        mujoco.mj_forward(rm.m, rm.d)
        self.leg = float(rm.d.xanchor[jid[find("left", "hip_pitch")]][2] - rm.lowest_point())
        vmax = agent_params(rid)["max_speed"]
        vh = vmax * np.sqrt(R["leg"] / self.leg)
        self.period = float(np.clip(np.interp(vh, R["speed"], R["period"]) * np.sqrt(self.leg / R["leg"]), *PERIOD_RANGE))

    def _cycle(self, v):
        """Reference angles [B, P, 2, K] and amplitude scale [B] for robot speeds v [B]."""
        R = self.ref
        vh = np.abs(v) * np.sqrt(R["leg"] / self.leg)
        s = np.clip(np.interp(vh, R["speed"], np.arange(len(R["speed"]))), 0, len(R["speed"]) - 1)
        i0 = np.floor(s).astype(int)
        i1 = np.minimum(i0 + 1, len(R["speed"]) - 1)
        w = (s - i0)[:, None, None, None]
        ang = R["angles"][i0] * (1 - w) + R["angles"][i1] * w
        # stride per leg length the robot makes at speed v with its period, against the matched human walk
        h_ratio = np.interp(vh, R["speed"], R["stride"] / R["leg"])
        amp = np.clip((np.abs(v) * self.period / self.leg) / h_ratio, 0.25, 1.1)
        return ang, amp

    def angles(self, phase, v):
        """Anatomical reference angles [B, 2, K] at gait phase [B] (0..1) and forward speed v [B]."""
        phase, v = np.atleast_1d(phase).astype(float), np.atleast_1d(v).astype(float)
        ang, amp = self._cycle(v)
        P = ang.shape[1]
        x = (phase % 1.0) * P
        j0 = np.floor(x).astype(int) % P
        j1 = (j0 + 1) % P
        f = (x - np.floor(x))[:, None, None]
        b = np.arange(len(phase))
        a = ang[b, j0] * (1 - f) + ang[b, j1] * f            # [B, 2, K]
        mean = ang.mean(1)
        a2 = a.copy()
        K = {n: i for i, n in enumerate(self.ref["names"])}
        for k in ("hip_flex", "ankle_dors", "sh_flex", "hip_abd"):
            i = K[k]
            a2[..., i] = mean[..., i] + (a[..., i] - mean[..., i]) * amp[:, None]
        i = K["knee_flex"]
        kmin = ang[..., i].min(1)
        a2[..., i] = kmin + (a[..., i] - kmin) * np.maximum(amp, 0.8)[:, None]   # people keep lifting the foot
        # toe clearance: scaled to a robot's shorter stride, the swing foot would brush the floor in mid-swing (people
        # clear it by 1-2 cm), so bend the swing knee and hip a little more and lift the toes, most at mid-swing
        for sd in range(2):
            sw = ((phase - 0.5 * sd) % 1.0 - SWING[0]) / (SWING[1] - SWING[0])
            bump = np.where((sw > 0) & (sw < 1), np.sin(np.pi * np.clip(sw, 0, 1)), 0.0)
            a2[:, sd, K["knee_flex"]] += CLEAR_KNEE * bump
            a2[:, sd, K["hip_flex"]] += CLEAR_HIP * bump
            a2[:, sd, K["ankle_dors"]] += CLEAR_ANKLE * bump
        return a2

    def targets(self, default, phase, v):
        """Joint targets [B, J]: `default` [J] with the mapped joints set to the human reference."""
        a = self.angles(phase, v)
        t = np.broadcast_to(default, (len(a),) + default.shape).copy()
        for j, side, k, zero, slope in self.map:
            t[:, j] = np.clip((a[:, side, k] - zero) / slope, *self.lim[j])
        return t


@functools.lru_cache(maxsize=None)
def human_gait(rid, joint_names):
    return HumanGait(rid, list(joint_names))
