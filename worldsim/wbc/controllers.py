"""Low-level walking controllers: (forward speed v, turn rate w) command -> joint torques, for one robot in a MuJoCo
model that may hold many robots (each robot is addressed by its joint/actuator index slices).

  UnitreeRLGym   the maker's pretrained policy from unitree_rl_gym (G1, H1): 50 Hz policy, PD at the sim rate.
  TrainedWalker  a policy trained by train_loco.py (any robot), same interface.

Both read the robot's state through `RobotSlot` (qpos/qvel addresses of its free joint and actuated joints) so the
same controller works in a single-robot test scene and in the shared world scene.
"""
import os

import mujoco
import numpy as np
import torch
import yaml

from ..robots.registry import load_registry, robot_path


class RobotSlot:
    """Where one robot lives inside a (possibly multi-robot) MjModel. `prefix` is the attach prefix ('' if alone)."""

    def __init__(self, m, prefix, joint_names):
        self.root = m.joint(prefix + "root").id if _has(m, "joint", prefix + "root") else _first_free(m, prefix)
        self.q0 = m.jnt_qposadr[self.root]
        self.v0 = m.jnt_dofadr[self.root]
        ids = [m.joint(prefix + j).id for j in joint_names]
        self.qadr = np.array([m.jnt_qposadr[j] for j in ids])
        self.dadr = np.array([m.jnt_dofadr[j] for j in ids])
        act = {m.actuator(a).trnid[0]: a for a in range(m.nu)}
        self.act = np.array([act[j] for j in ids])

    def base(self, d):
        return d.qpos[self.q0:self.q0 + 3], d.qpos[self.q0 + 3:self.q0 + 7], d.qvel[self.v0:self.v0 + 3], \
            d.qvel[self.v0 + 3:self.v0 + 6]


def _has(m, kind, name):
    try:
        getattr(m, kind)(name)
        return True
    except KeyError:
        return False


def _first_free(m, prefix):
    for j in range(m.njnt):
        if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE) and m.joint(j).name.startswith(prefix):
            return j
    raise KeyError(f"no free joint with prefix {prefix!r}")


def gravity_in_body(q):
    w, x, y, z = q
    return np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)])


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


BACK_GAIN = 1.0  # m/s of extra forward command per m/s of backward drift
BACK_TAU = 0.4                                             # s, smoothing of the measured forward speed


class ForwardGuard:
    """Keeps a walker from walking backwards (the world never commands it: robots' agent.min_speed is 0).

    Walkers drift backwards when asked to stand or turn in place, and rebound backwards when they stop. Three
    corrections to the forward command, from configs/robots.json locomotion: vx_offset is added to every command (a
    walker that drifts back at rest); while turning (|wz| > 0.1 rad/s) the command is at least turn_vx_min (a walker
    that backs up turning in place); and BACK_GAIN times the smoothed backward speed of the base is added back."""

    def __init__(self, rid, slot, calibrated=True):
        """calibrated: apply the robot's vx_offset / turn_vx_min (measured on its maker's or its earlier walker;
        False for a human-gait walker, which gets only the feedback term)."""
        loco = load_registry()[rid]["locomotion"]
        self.offset, self.turn_min = float(loco.get("vx_offset", 0.0)), float(loco.get("turn_vx_min", 0.0))
        if not calibrated:
            self.offset = self.turn_min = 0.0
        self.slot = slot
        self.reset()

    def reset(self):
        self.fwd = 0.0

    def __call__(self, d, cmd, dt):
        """cmd (vx, vy, wz) -> the corrected command; call once per walker step, dt = time since the last call."""
        q, v = d.qpos[self.slot.q0 + 3:self.slot.q0 + 7], d.qvel[self.slot.v0:self.slot.v0 + 2]
        yw = yaw_of(q)
        self.fwd += min(dt / BACK_TAU, 1.0) * (v[0] * np.cos(yw) + v[1] * np.sin(yw) - self.fwd)
        vx, vy, wz = cmd
        vx += self.offset + BACK_GAIN * max(-self.fwd, 0.0)
        if abs(wz) > 0.1:
            vx = max(vx, self.turn_min)
        return (vx, vy, wz)


class UnitreeRLGym:
    """unitree_rl_gym deploy_mujoco, step for step (observation layout, scales, PD gains, 0.8 s phase clock)."""
    period = 0.8

    def __init__(self, rid, m, prefix=""):
        r = load_registry()[rid]
        self.rid = rid
        with open(robot_path(rid, r["locomotion"]["config"])) as f:
            c = yaml.safe_load(f)
        self.policy = torch.jit.load(robot_path(rid, r["locomotion"]["policy"]))
        self.default = np.array(c["default_angles"], dtype=np.float64)
        self.kp, self.kd = np.array(c["kps"], dtype=np.float64), np.array(c["kds"], dtype=np.float64)
        self.n = c["num_actions"]
        self.scales = c
        self.decimation = int(round(c["simulation_dt"] * c["control_decimation"] / m.opt.timestep))
        if abs(m.opt.timestep - c["simulation_dt"]) > 1e-9:
            raise ValueError(f"{rid}: the pretrained policy expects timestep {c['simulation_dt']}")
        from ..robots.model import RobotModel
        self.joint_names = RobotModel(rid, "physics").joint_names
        self.slot = RobotSlot(m, prefix, self.joint_names)
        self.guard = ForwardGuard(rid, self.slot)
        self.reset()

    def reset(self):
        self.guard.reset()
        self.action = np.zeros(self.n, dtype=np.float32)
        self.target = self.default.copy()
        self.obs = np.zeros(self.scales["num_obs"], dtype=np.float32)
        self.k = 0
        self.t = 0.0

    def home_qpos(self, d, xy=(0.0, 0.0), yaw=0.0):
        place(d, self.slot, self.rid, self.default, self.joint_names, xy, yaw)

    def control(self, m, d, cmd, dt):
        """Call once per physics step; writes torques into d.ctrl. cmd = (vx, vy, wz) in the body frame."""
        s, c = self.slot, self.scales
        if self.k % self.decimation == 0:
            _, quat, _, omega = s.base(d)
            n = self.n
            ph = (self.t % self.period) / self.period
            o = self.obs
            o[:3] = omega * c["ang_vel_scale"]
            o[3:6] = gravity_in_body(quat)
            o[6:9] = np.asarray(self.guard(d, cmd, self.decimation * m.opt.timestep), dtype=np.float32) * np.asarray(c["cmd_scale"], dtype=np.float32)
            o[9:9 + n] = (d.qpos[s.qadr] - self.default) * c["dof_pos_scale"]
            o[9 + n:9 + 2 * n] = d.qvel[s.dadr] * c["dof_vel_scale"]
            o[9 + 2 * n:9 + 3 * n] = self.action
            o[9 + 3 * n:9 + 3 * n + 2] = (np.sin(2 * np.pi * ph), np.cos(2 * np.pi * ph))
            with torch.no_grad():
                self.action = self.policy(torch.from_numpy(o)[None]).numpy()[0]
            self.target = self.action * c["action_scale"] + self.default
        d.ctrl[s.act] = (self.target - d.qpos[s.qadr]) * self.kp - d.qvel[s.dadr] * self.kd
        self.k += 1
        self.t += dt

    @property
    def phase(self):
        return (self.t % self.period) / self.period


def place(d, slot, rid, joints, names, xy=(0.0, 0.0), yaw=0.0):
    """Stand robot `rid` at (x, y) facing yaw with the given joint angles (for joints `names`, the slot's joints;
    may be a subset of the robot's, e.g. hinges only), feet on the floor."""
    from ..robots.model import robot_model
    rm = robot_model(rid, "physics")
    q = rm.home()
    q[rm.qadr[[rm.joint_names.index(n) for n in names]]] = joints
    rm.d.qpos[:] = q
    mujoco.mj_forward(rm.m, rm.d)
    z = q[2] - rm.lowest_point() + 0.005
    d.qpos[slot.q0:slot.q0 + 3] = [xy[0], xy[1], z]
    d.qpos[slot.q0 + 3:slot.q0 + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    d.qpos[slot.qadr] = joints
    d.qvel[slot.v0:slot.v0 + 6] = 0
    d.qvel[slot.dadr] = 0


class TrainedWalker:
    """A walking policy from train_loco.py: same observation design as worldsim.wbc.loco_env.LocoEnv."""

    def __init__(self, rid, m, prefix="", path=None):
        from .loco_env import LocoSpec
        path = path or os.path.join("runs", f"loco_{rid}", "walker.pt")
        from ..policy import ActorCritic
        ck = torch.load(path, weights_only=False, map_location="cpu")
        self.human = ck.get("reward") == "human"
        self.spec = LocoSpec(rid, human=self.human)
        if self.human:
            self.spec.set_blend(ck.get("blend", 1.0))
        self.net = ActorCritic.from_checkpoint(path).eval()
        self.rid = rid
        self.slot = RobotSlot(m, prefix, self.spec.joint_names)
        self.guard = ForwardGuard(rid, self.slot, calibrated=not self.human)
        self.decimation = int(round(self.spec.control_dt / m.opt.timestep))
        self.reset()

    def home_qpos(self, d, xy=(0.0, 0.0), yaw=0.0):
        place(d, self.slot, self.rid, self.spec.default, self.spec.joint_names, xy, yaw)

    def reset(self):
        self.guard.reset()
        self.action = np.zeros(self.spec.act_dim, dtype=np.float32)
        self.target = self.spec.default.copy()
        self.k, self.t = 0, 0.0

    def control(self, m, d, cmd, dt):
        s, sp = self.slot, self.spec
        if self.k % self.decimation == 0:
            _, quat, _, omega = s.base(d)
            c = self.guard(d, cmd, self.decimation * m.opt.timestep)
            o = sp.observation(omega, quat, c, d.qpos[s.qadr], d.qvel[s.dadr], self.action, self.t)
            a, _, _ = self.net.act(torch.as_tensor(o, dtype=torch.float32)[None], deterministic=True)
            self.action = a.numpy()[0]
            self.target = sp.targets(self.action, (self.t % sp.period) / sp.period, c[0], quat=quat)
        d.ctrl[s.act] = np.clip((self.target - d.qpos[s.qadr]) * sp.kp - d.qvel[s.dadr] * sp.kd, sp.tau_lo, sp.tau_hi)
        self.k += 1
        self.t += dt

    @property
    def phase(self):
        return (self.t % self.spec.period) / self.spec.period


def make_controller(rid, m, prefix=""):
    """The best available walker for `rid`, or None (the robot is then driven kinematically)."""
    loco = load_registry()[rid]["locomotion"]
    if loco.get("walker") == "human":   # human-gait walker from train_loco.py --reward human
        path = os.path.join("runs", f"loco_{rid}_human", "walker.pt")
        if os.path.exists(path):
            return TrainedWalker(rid, m, prefix, path)
    if loco.get("type") == "unitree_rl_gym":
        return UnitreeRLGym(rid, m, prefix)
    path = os.path.join("runs", f"loco_{rid}", "walker.pt")
    if os.path.exists(path):
        return TrainedWalker(rid, m, prefix, path)
    return None
