"""Human-like upper body for walking robots: each arm swings opposite its own leg, the elbows stay slightly bent.

People swing the left arm forward as the left leg goes back (and the right arm with the left leg), by about 0.6 of
the hip's swing, elbows bent ~20 degrees and bending more as the arm comes forward. Walkers trained here hold the
arms at the standing pose (they flop with the body's sway), and the Unitree walkers do not simulate the arms at all,
so the arms of a walking robot look rigid. ArmSwing maps the legs' hip pitch angles to shoulder pitch and elbow
targets: used as PD targets by worldsim.wbc.controllers.TrainedWalker (robots whose arms are simulated) and written
into the recorded visual joints by worldsim.wbc.runner for robots whose physics model has legs only.

Joint axes differ between robots, so the directions are measured on the robot's visual model: which way (forward or
back) a positive hip pitch moves the foot, a positive shoulder pitch the hand, and a positive elbow angle the hand.
Joint names are compared without a trailing "_joint" (the H1's physics and visual models differ in that only).
"""
import functools

import mujoco
import numpy as np

from .model import robot_model
from .registry import load_registry

SWING_GAIN = 0.6     # shoulder swing per radian of hip swing
ELBOW_BEND = 0.35    # rad, elbow flexion at the neutral arm
ELBOW_SWING = 0.5    # extra flexion per radian of forward shoulder swing


def norm(name):
    return name[:-6] if name.endswith("_joint") else name


def _find(names, side, *keys, avoid=()):
    for n in names:
        if side in n and all(k in n for k in keys) and not any(a in n for a in avoid):
            return n
    return None


class ArmSwing:
    def __init__(self, rid):
        rm = robot_model(rid, "visual")
        m, d = rm.m, mujoco.MjData(rm.m)
        names = [norm(n) for n in rm.joint_names]
        home = rm.home()
        self.default = {n: float(home[a]) for n, a in zip(names, rm.qadr)}
        ee = load_registry()[rid]["ee"]
        self.sides = []
        for side in ("left", "right"):
            hip = _find(names, side, "hip_pitch")
            sh = _find(names, side, "shoulder_pitch")
            el = _find(names, side, "elbow", avoid=("yaw", "roll")) or _find(names, side, "elbow")
            ankle = _find(names, side, "ankle") or _find(names, side, "knee")
            if not (hip and sh and ankle):
                continue
            jid = {n: rm.joints[names.index(n)] for n in (hip, sh, ankle) + ((el,) if el else ())}
            foot = int(m.jnt_bodyid[jid[ankle]])
            hand = m.body(ee[side]).id if ee.get(side) else int(m.jnt_bodyid[jid[el or sh]])

            def dx(joint, body, eps=0.05):
                """Forward (base x) displacement of `body` per radian of `joint`, at the standing pose."""
                out = []
                for s in (eps, -eps):
                    q = home.copy()
                    q[m.jnt_qposadr[jid[joint]]] += s
                    d.qpos[:] = q
                    mujoco.mj_kinematics(m, d)
                    R = d.xmat[1].reshape(3, 3)      # base body frame: x is the robot's forward
                    out.append((R.T @ (d.xipos[body] - d.xpos[1]))[0])  # centre of mass: on the H1 the "hand" is the forearm link
                return (out[0] - out[1]) / (2 * eps)

            foot_dir = np.sign(dx(hip, foot)) or 1.0
            hand_dir = np.sign(dx(sh, hand)) or 1.0
            elbow_dir = (np.sign(dx(el, hand)) or 1.0) if el else 1.0
            self.sides.append(dict(hip=hip, sh=sh, el=el, k=-foot_dir * hand_dir, fwd=hand_dir, el_dir=elbow_dir))

    def joints(self):
        """Normalised names of the joints this class drives."""
        return [s[k] for s in self.sides for k in ("sh", "el") if s[k]]

    def targets(self, hip_angles):
        """{normalised hip pitch name: angle} -> {normalised shoulder / elbow name: target angle}."""
        out = {}
        for s in self.sides:
            dh = hip_angles.get(s["hip"], self.default[s["hip"]]) - self.default[s["hip"]]
            dsh = s["k"] * SWING_GAIN * dh
            out[s["sh"]] = self.default[s["sh"]] + dsh
            if s["el"]:
                forward = max(0.0, s["fwd"] * dsh)   # how far the hand swings forward
                out[s["el"]] = self.default[s["el"]] + s["el_dir"] * (ELBOW_BEND + ELBOW_SWING * forward)
        return out


@functools.lru_cache(maxsize=None)
def arm_swing(rid):
    return ArmSwing(rid)


def _smooth(x, k):
    """Centred moving average over 2k+1 samples along axis 0 (edges padded)."""
    if k < 1:
        return x
    pad = np.pad(x, [(k, k)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    return np.apply_along_axis(lambda v: np.convolve(v, ker, mode="valid"), 0, pad)


def _euler(quat):
    """Roll, pitch, yaw (unwrapped along axis 0) of quaternions [..., 4] (w, x, y, z)."""
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)), axis=0)
    return roll, pitch, yaw


@functools.lru_cache(maxsize=None)
def torso_gains(rid, which="visual"):
    """{normalised waist joint: (yaw, pitch, roll) of the body it moves, per radian, in the pelvis frame} at the
    standing pose, for the waist / lumbar / torso joints of the robot's `which` model."""
    rm = robot_model(rid, which)
    m, d = rm.m, mujoco.MjData(rm.m)
    home = rm.home()
    out = {}
    for j, n in zip(rm.joints, rm.joint_names):
        nn = norm(n)
        if not any(k in nn for k in ("waist", "lumbar", "torso")):
            continue
        b = int(m.jnt_bodyid[j])
        Rs = []
        for s in (0.05, -0.05):
            q = home.copy()
            q[m.jnt_qposadr[j]] += s
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            Rs.append(d.xmat[1].reshape(3, 3).T @ d.xmat[b].reshape(3, 3))   # the body relative to the pelvis
        dR = Rs[0] @ Rs[1].T            # rotation between the two poses, in the pelvis frame (any link frame works)
        out[nn] = ((dR[1, 0] - dR[0, 1]) / 0.2, (dR[0, 2] - dR[2, 0]) / 0.2, (dR[2, 1] - dR[1, 2]) / 0.2)
    return out


def upright_waist(rid, which="visual"):
    """[(normalised joint, axis 'pitch' / 'roll', gain)]: one waist joint per axis that tilts the chest."""
    out, used = [], set()
    for n, (gy, gp, gr) in torso_gains(rid, which).items():
        for axis, g in (("pitch", gp), ("roll", gr)):
            if abs(g) > 0.5 and axis not in used:
                out.append((n, axis, g))
                used.add(axis)
    return out


def naturalize(rid, names, Q, base, dt, window=1.0):
    """Rendered pose of a walking robot: the simulated joint angles Q [T, J] (visual joint `names`) and base pose
    [T, 7] (xyz + quat wxyz) -> joint angles [T, J] with a human-like upper body. The legs and the base are kept as
    simulated. The arms swing opposite the legs (ArmSwing). The upper body is kept vertical: the waist's pitch and
    roll joints cancel the pelvis's tilt (within their limits), and its yaw counter-rotates the pelvis's step-by-step
    twist (people's shoulders face where they walk while the hips twist), smoothed over `window` s. The head is held
    at its standing pose."""
    Q = np.array(Q, dtype=np.float64)
    vn = [norm(n) for n in names]
    idx = {n: k for k, n in enumerate(vn)}
    sw = arm_swing(rid)
    hips = [sd["hip"] for sd in sw.sides if sd["hip"] in idx]
    for t in range(len(Q)):
        for n, v in sw.targets({h: Q[t, idx[h]] for h in hips}).items():
            if n in idx:
                Q[t, idx[n]] = v
    k = max(int(round(window / dt / 2)), 1)
    roll, pitch, yaw = _euler(np.asarray(base)[:, 3:7])
    tilt = dict(pitch=pitch, roll=roll)
    rm = robot_model(rid, "visual")
    lim = {norm(n): (lo, hi) for n, lo, hi in zip(rm.joint_names, rm.lo, rm.hi)}
    upright = {n: (axis, g) for n, axis, g in upright_waist(rid)}
    yaw_done = False
    for n, (gy, gp, gr) in torso_gains(rid).items():
        if n not in idx:
            continue
        if n in upright:                                # chest vertical: cancel the pelvis's tilt on this axis
            axis, g = upright[n]
            col = sw.default.get(n, 0.0) - tilt[axis] / g
        else:
            col = _smooth(Q[:, idx[n]], k)
            if abs(gy) > 0.5 and not yaw_done:          # shoulders steady: cancel the pelvis's per-step twist
                col = col - (yaw - _smooth(yaw, k)) / gy
                yaw_done = True
        Q[:, idx[n]] = np.clip(col, *lim[n])
    for n in vn:
        if any(h in n for h in ("neck", "head")):
            Q[:, idx[n]] = sw.default.get(n, 0.0)
    return Q
