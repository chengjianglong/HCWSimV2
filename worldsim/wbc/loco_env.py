"""Velocity-tracking locomotion for any robot of configs/robots.json, batched on CPU with mujoco.rollout threads.

The task follows unitree_rl_gym / legged_gym humanoid walking (and the walkers it ships), so the trained walkers
plug into worldsim.wbc.controllers.TrainedWalker exactly like the pretrained Unitree ones:
  * observation: base angular velocity, gravity in the body frame, command (vx, vy, wz), leg joint angles and
    velocities, last action, sin/cos of a 0.8 s gait clock;
  * action: leg joint targets around the standing pose (scale 0.25 rad), PD to torque at 500 Hz; all other joints
    (waist, arms, head, grippers) are held at the standing pose by the same PD;
  * reward: velocity tracking + upright/height/smoothness terms + a stance/swing pattern locked to the gait clock.

The env presents the interface worldsim.ppo.PPOTrainer expects (B worlds x N = 1 agent, torch tensors).
"""
import os

import mujoco
import numpy as np
import torch
from mujoco import rollout

from ..robots.model import RobotModel, load_spec
from ..robots.registry import agent_params

LEG_KEYS = ("hip", "knee", "ankle")


class LocoSpec:
    """Joint sets, gains and the observation of a robot's walker (shared by training and TrainedWalker)."""
    period, control_dt, sim_dt, action_scale = 0.8, 0.02, 0.002, 0.25
    cmd_scale = np.array([2.0, 2.0, 0.25])

    def __init__(self, rid, human=False):
        self.rid = rid
        rm = RobotModel(rid, "physics")
        m = rm.m
        hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
        self.joint_names = [n for j, n in zip(rm.joints, rm.joint_names) if int(m.jnt_type[j]) == hinge]
        idx = [rm.joint_names.index(n) for n in self.joint_names]
        self.default = rm.home()[rm.qadr[idx]].astype(np.float64)
        self.home_z = float(rm.home()[2])
        self.lo, self.hi = rm.lo[idx], rm.hi[idx]
        # torque limits from the maker's actuators (motor ctrlrange or forcerange)
        tau = np.full(len(idx), 50.0)
        for a in range(m.nu):
            j = m.actuator_trnid[a, 0]
            name = m.joint(j).name
            if name in self.joint_names:
                rng = m.actuator_forcerange[a] if m.actuator_forcelimited[a] else m.actuator_ctrlrange[a]
                tau[self.joint_names.index(name)] = max(abs(rng[0]), abs(rng[1]), 1.0)
        self.tau_hi, self.tau_lo = tau, -tau
        # PD gains per joint type, scaled by body mass (Unitree's G1/H1 gains are ~these ratios)
        mass = rm.mass()
        kpm = [(("knee",), 4.5), (("hip_pitch", "hip_roll"), 3.0), (("hip_yaw",), 2.5), (("ankle",), 1.2),
               (("waist", "lumbar", "torso"), 6.0), (("shoulder", "elbow"), 1.5), (("wrist", "neck", "head"), 0.5)]
        self.kp = np.array([next((g for keys, g in kpm if any(k in n for k in keys)), 1.0) * mass for n in self.joint_names])
        self.kp = np.minimum(self.kp, 4.0 * tau)
        self.kd = self.kp / 40.0 + 0.5
        self.act_idx = np.array([i for i, n in enumerate(self.joint_names) if any(k in n for k in LEG_KEYS)])
        self.act_names = [self.joint_names[i] for i in self.act_idx]
        self.hip_side_idx = np.array([i for i, n in enumerate(self.act_names) if "hip_roll" in n or "hip_yaw" in n])
        nA = len(self.act_idx)
        self.act_dim = nA
        self.obs_dim = 9 + 3 * nA + 2
        self.max_speed = float(agent_params(rid)["max_speed"])
        # human gait (train_loco.py --reward human): joint targets are the retargeted human walk at the gait phase and
        # commanded speed (worldsim.robots.human_gait) plus the action; the gait period is the robot's own
        self.gait = None
        self.stand_z = self.home_z
        self.blend = 0.0
        if human:
            from ..robots.human_gait import human_gait
            self.gait = human_gait(rid, tuple(self.joint_names))
            q = rm.home().copy()
            idx = [rm.joint_names.index(n) for n in self.joint_names]
            q[rm.qadr[idx]] = self.gait.targets(self.default, [0.3], [0.6 * self.max_speed])[0]
            rm.d.qpos[:] = q
            mujoco.mj_forward(rm.m, rm.d)
            self.stand_z_human = float(q[2] - rm.lowest_point())   # pelvis height at mid-stance of the reference
            # upper body vertical, as people hold it: the waist's pitch / roll joints cancel the pelvis's tilt
            from ..robots.upper_body import norm, upright_waist
            jn = [norm(n) for n in self.joint_names]
            self.upright = [(jn.index(n), 1 if axis == "pitch" else 0, g) for n, axis, g in upright_waist(rid, "physics")
                            if n in jn]
            self.set_blend(1.0)

    def set_blend(self, b):
        """Human gait blend 0..1: the targets' base goes from the standing pose (0, an ordinary walker) to the human
        reference (1), and with it the gait period (0.8 s to the robot's human period) and the standing height.
        train_loco.py --reward human raises it during training, starting from a walker that already walks."""
        self.blend = b = float(np.clip(b, 0.0, 1.0))
        self.period = LocoSpec.period + b * (self.gait.period - LocoSpec.period)
        self.stand_z = self.home_z + b * (self.stand_z_human - self.home_z)

    def base(self, shape, phase=None, v=None):
        """Joint targets before the action: the standing pose, or the human reference at (phase, v)."""
        if self.gait is None or phase is None:
            return np.broadcast_to(self.default, shape + self.default.shape).copy()
        ph, vv = np.broadcast_to(phase, shape).reshape(-1), np.broadcast_to(v, shape).reshape(-1)
        ref = self.gait.targets(self.default, ph, vv).reshape(shape + self.default.shape)
        return self.default + self.blend * (ref - self.default)

    def targets(self, action, phase=None, v=None, quat=None):
        """action [..., nA] in [-1, 1] -> joint targets [..., J] (phase 0..1 and forward speed v: human gait; with
        the pelvis orientation quat [..., 4], the waist keeps the upper body vertical)."""
        t = self.base(action.shape[:-1], phase, v)
        t[..., self.act_idx] += self.action_scale * np.clip(action, -1, 1)
        if self.gait is not None and quat is not None and self.upright:
            w, x, y, z = (np.asarray(quat)[..., i] for i in range(4))
            tilt = (np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
            for j, axis, g in self.upright:
                t[..., j] = np.clip(self.default[j] - self.blend * tilt[axis] / g, self.lo[j], self.hi[j])
        return t

    def observation(self, omega, quat, cmd, q, dq, last_action, t):
        """One robot (1-D arrays) or a batch ([B, ...]); q, dq over joint_names."""
        omega, quat, q, dq = (np.asarray(x, dtype=np.float64) for x in (omega, quat, q, dq))
        cmd = np.broadcast_to(np.asarray(cmd, dtype=np.float64), omega.shape)
        ph = 2 * np.pi * (np.asarray(t) % self.period) / self.period
        ph = np.broadcast_to(ph, omega.shape[:-1])
        g = gravity(quat)
        a = self.act_idx
        return np.concatenate([omega * 0.25, g, cmd * self.cmd_scale, q[..., a] - self.default[a], dq[..., a] * 0.05,
                               np.asarray(last_action, dtype=np.float64), np.sin(ph)[..., None], np.cos(ph)[..., None]],
                              -1).astype(np.float32)


def gravity(quat):
    w, x, y, z = (quat[..., i] for i in range(4))
    return np.stack([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)], -1)


def quat_yaw(quat):
    w, x, y, z = (quat[..., i] for i in range(4))
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


REWARD = dict(track_lin=1.0, track_ang=0.5, lin_vel_z=-2.0, ang_vel_xy=-0.05, orientation=-1.0, base_height=-10.0,
              dof_acc=-2.5e-7, action_rate=-0.01, dof_pos_limits=-5.0, alive=0.15, hip_pos=-1.0, contact=0.18,
              feet_swing_height=-20.0, contact_no_vel=-0.2, torques=-1e-5, fall=1.0)
TRACK_SIGMA = 0.25
# reward presets (train_loco.py --reward). "speed": for walkers that settle at a fraction of the commanded speed (the
# exp kernel pays 0.70 at 0.2 of a 0.5 m/s command vs 0.37 standing): a narrower kernel and a linear forward-progress
# term (share of the commanded forward speed reached, 0..1), so every extra 0.1 m/s pays the same
# "turn": also for walkers that turn at a fraction of the commanded rate. The torso yaws back and forth with every step,
# so turning is scored on the yaw rate smoothed over ~half a gait cycle (track_ang, weight doubled, and a linear
# turn-progress term), and the hip roll/yaw penalty, which fights the hip yaw a humanoid turns with, is lighter.
REWARD_PRESETS = dict(default=(dict(), TRACK_SIGMA),
                      speed=(dict(forward=1.0), 0.1),
                      turn=(dict(forward=1.0, turn=1.0, track_ang=1.0, hip_pos=-0.3, smooth_yaw=1.0), 0.1),
                      # "turn_soft": fine-tuning a "turn" walker that falls more / over-turns: half the turn-progress
                      # pay, more hip penalty, twice the fall penalty
                      turn_soft=(dict(forward=1.0, turn=0.5, track_ang=1.0, hip_pos=-0.5, fall=2.0, smooth_yaw=1.0), 0.1),
                      # "human": walk like a person. Targets are the retargeted human walk plus the action (LocoSpec
                      # human), imitate pays for staying on it, yaw_wobble charges the per-step twist of the pelvis;
                      # gentler foot-clearance and hip-roll terms (people lift the foot ~5 cm and sway the hips);
                      # forward progress counts double, so walking beats marching on the spot; a tilted pelvis costs
                      # 5x more (the upper body stays vertical, as people hold it; the waist cancels what is left)
                      human=(dict(forward=2.0, turn=0.5, track_ang=1.0, hip_pos=-0.2, fall=2.0, smooth_yaw=1.0, orientation=-5.0,
                                  imitate=2.0, yaw_wobble=-0.3, feet_swing_height=-5.0), 0.1))
IMITATE_SIGMA = 0.05  # rad^2: mean squared joint error that pays exp(-1) of imitate
YAW_TAU = 0.4  # s, smoothing of the yaw rate for the "turn" preset and the turn stats


class LocoEnv:
    """B robots on flat ground, each tracking its own random (vx, 0, wz) command."""

    def __init__(self, rid, num_envs=512, threads=None, seed=0, episode_s=20.0, cmd_resample_s=10.0, device="cpu",
                 cmd_max=None, reward="default"):
        self.spec = sp = LocoSpec(rid, human=(reward == "human"))
        extra, self.track_sigma = REWARD_PRESETS[reward]
        self.reward_w = {**REWARD, **extra}
        self.smooth_yaw = bool(self.reward_w.pop("smooth_yaw", 0.0))
        self.fall_penalty = self.reward_w.pop("fall")
        self.B, self.N, self.device = num_envs, 1, torch.device(device)
        self.obs_dim, self.act_dim = sp.obs_dim, sp.act_dim
        self.rng = np.random.default_rng(seed)
        s = load_spec(rid, "physics")
        s.option.timestep = sp.sim_dt
        s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], friction=[1.0, 0.02, 0.01],
                             contype=1, conaffinity=1)  # explicit: the robot file's defaults may disable it
        rm = RobotModel(rid, "physics")
        self.home = rm.home()
        for k, b in enumerate(self._find_feet(rm)):  # foot position/velocity sensors, read from the threaded rollout
            site = s.body(b).add_site(name=f"foot{k}", size=[0.01, 0.01, 0.01])
            s.add_sensor(name=f"foot{k}_pos", type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_SITE,
                         objname=site.name)
            s.add_sensor(name=f"foot{k}_vel", type=mujoco.mjtSensor.mjSENS_FRAMELINVEL,
                         objtype=mujoco.mjtObj.mjOBJ_SITE, objname=site.name)
        self.m = m = s.compile()
        self.feet_sens = [m.sensor(f"foot{k}_{w}").adr[0] for k in range(2) for w in ("pos", "vel")]
        self.qadr = np.array([m.joint(n).qposadr[0] for n in sp.joint_names])
        self.dadr = np.array([m.joint(n).dofadr[0] for n in sp.joint_names])
        # PD inside MuJoCo (position servos with the walker's gains and torque limits), so a whole control
        # interval runs in one threaded rollout call with constant controls
        self.act_of_joint = np.full(len(sp.joint_names), -1)
        for a in range(m.nu):
            name = m.joint(m.actuator_trnid[a, 0]).name
            if name in sp.joint_names:
                i = sp.joint_names.index(name)
                self.act_of_joint[i] = a
                m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
                m.actuator_gainprm[a, :3] = [sp.kp[i], 0, 0]
                m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_AFFINE
                m.actuator_biasprm[a, :3] = [0, -sp.kp[i], -sp.kd[i]]
                m.actuator_ctrllimited[a] = 0
                m.actuator_forcelimited[a] = 1
                m.actuator_forcerange[a] = [sp.tau_lo[i], sp.tau_hi[i]]
        if (self.act_of_joint < 0).any():
            raise ValueError(f"{rid}: joints without actuator: {np.array(sp.joint_names)[self.act_of_joint < 0]}")
        self.nstep = int(round(sp.control_dt / sp.sim_dt))
        self.nthread = threads or max(1, (os.cpu_count() or 4) - 4)
        self.datas = [mujoco.MjData(m) for _ in range(self.nthread)]
        self.d = mujoco.MjData(m)
        self.home_qpos = self.d.qpos.copy()
        self.home_qpos[:] = self._model_qpos(rm)
        self.nstate = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.state = np.zeros((self.B, self.nstate))
        self.ep_len = int(episode_s / sp.control_dt)
        self.cmd_every = int(cmd_resample_s / sp.control_dt)
        # forward-speed command range; train_loco.py raises it as tracking improves (a curriculum: with the full range
        # from the start, a robot that is slow to learn to step finds standing still the safest policy)
        self.cmd_max = sp.max_speed if cmd_max is None else min(float(cmd_max), sp.max_speed)
        z = lambda *sh: np.zeros(sh)  # noqa: E731
        self.cmd, self.t, self.steps = z(self.B, 3), z(self.B), np.zeros(self.B, dtype=int)
        self.action, self.last_action = z(self.B, sp.act_dim), z(self.B, sp.act_dim)
        self.dq_prev = z(self.B, len(sp.joint_names))
        self.wz_s = z(self.B)
        d = self.d
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.home_qpos
        mujoco.mj_forward(m, d)
        self.home_state = np.zeros(self.nstate)
        mujoco.mj_getState(m, d, self.home_state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.reset_stats()
        self.reset(np.ones(self.B, dtype=bool))
        self.foot_h0 = np.array([d.sensordata[m.sensor(f"foot{k}_pos").adr[0] + 2] for k in range(2)])

    # ------------------------------------------------------------------ model helpers
    def _model_qpos(self, rm):
        q = self.d.qpos.copy()
        q[:7] = self.home[:7]
        for n, adr in zip(rm.joint_names, rm.qadr):
            q[self.m.joint(n).qposadr[0]] = self.home[adr]
        return q

    def _find_feet(self, rm):
        """Per side, the name of the lowest body of the leg (foot / ankle-roll link) in the standing pose."""
        m, d = rm.m, rm.d
        d.qpos[:] = self.home
        mujoco.mj_forward(m, d)
        feet = []
        for side in ("left", "right"):
            cands = [b for b in range(1, m.nbody) if side in m.body(b).name and "ankle" in m.body(b).name]
            if not cands:
                cands = [b for b in range(1, m.nbody) if side in m.body(b).name]
            feet.append(m.body(min(cands, key=lambda b: (d.xpos[b][2], -b))).name)
        return feet

    # ------------------------------------------------------------------ episode
    def _sample_cmd(self, idx):
        n = len(idx)
        sp = self.spec
        c = np.zeros((n, 3))
        c[:, 0] = self.rng.uniform(-0.3 * self.cmd_max / sp.max_speed, self.cmd_max, n)
        c[:, 2] = self.rng.uniform(-1.0, 1.0, n)
        still = self.rng.random(n) < 0.1
        c[still] = 0
        self.cmd[idx] = c

    def reset(self, mask):
        idx = np.nonzero(mask)[0]
        if len(idx) == 0:
            return
        n, nq = len(idx), self.m.nq
        st = np.tile(self.home_state, (n, 1))
        st[:, 1 + self.qadr] += self.rng.uniform(-0.05, 0.05, (n, len(self.qadr)))
        yaw = self.rng.uniform(-np.pi, np.pi, n)
        st[:, 4:8] = np.stack([np.cos(yaw / 2), np.zeros(n), np.zeros(n), np.sin(yaw / 2)], -1)
        st[:, 1 + nq:] = 0.0  # qvel (and any act)
        self.state[idx] = st
        self._sample_cmd(idx)
        self.t[idx] = 0
        self.steps[idx] = 0
        self.action[idx] = 0
        self.last_action[idx] = 0
        self.dq_prev[idx] = 0
        self.wz_s[idx] = 0

    def _split(self, st):
        nq, nv = self.m.nq, self.m.nv
        return st[:, 1:1 + nq], st[:, 1 + nq:1 + nq + nv]

    def observe(self):
        qpos, qvel = self._split(self.state)
        o = self.spec.observation(qvel[:, 3:6], qpos[:, 3:7], self.cmd, qpos[:, self.qadr], qvel[:, self.dadr],
                                  self.action, self.t)
        return torch.from_numpy(o).unsqueeze(1)

    # ------------------------------------------------------------------ stats (PPOTrainer / evaluate_policy)
    def reset_stats(self):
        self.stats = dict(falls=0, steps=0, err_v=0.0, err_w=0.0, episodes=0, track_moving=0.0, n_moving=0.0,
                          err_w_s=0.0, turn_moving=0.0, n_turning=0.0)

    def summary(self):
        s = self.stats
        n = max(s["steps"], 1)
        mins = s["steps"] * self.spec.control_dt / 60
        return dict(falls_per_min=s["falls"] / max(mins, 1e-9), track_err_v=s["err_v"] / n, track_err_w=s["err_w"] / n,
                    success=1.0 - min(1.0, s["falls"] / max(s["episodes"] + s["falls"], 1)),
                    track_moving=s["track_moving"] / max(s["n_moving"], 1e-6), cmd_max=self.cmd_max,
                    track_err_w_smooth=s["err_w_s"] / n, turn_moving=s["turn_moving"] / max(s["n_turning"], 1e-6),
                    goals_per_min=0.0, collision_rate=0.0)

    # ------------------------------------------------------------------ step
    def step(self, action):
        sp = self.spec
        a = action.reshape(self.B, -1).cpu().numpy().astype(np.float64)
        self.last_action, self.action = self.action, np.clip(a, -1, 1)
        ctrl = np.zeros((self.B, 1, self.m.nu))
        phase = (self.t % sp.period) / sp.period
        tgt = sp.targets(self.action, phase, self.cmd[:, 0], quat=self._split(self.state)[0][:, 3:7])
        ctrl[:, 0, self.act_of_joint] = tgt
        out, sens = rollout.rollout(self.m, self.datas, self.state, ctrl, nstep=self.nstep, persistent_pool=True)
        self.state = out[:, -1].copy()
        sd = sens[:, -1]
        p0, v0, p1, v1 = self.feet_sens
        fpos = np.stack([sd[:, p0:p0 + 3], sd[:, p1:p1 + 3]], 1)
        fvel = np.stack([sd[:, v0:v0 + 3], sd[:, v1:v1 + 3]], 1)
        self.t += sp.control_dt
        self.steps += 1
        qpos, qvel = self._split(self.state)
        quat = qpos[:, 3:7]
        g = gravity(quat)
        yaw = quat_yaw(quat)
        c, s = np.cos(yaw), np.sin(yaw)
        v_world = qvel[:, 0:3]
        vx = c * v_world[:, 0] + s * v_world[:, 1]
        vy = -s * v_world[:, 0] + c * v_world[:, 1]
        omega = qvel[:, 3:6]           # body frame
        wz = omega[:, 2]
        k = sp.control_dt / YAW_TAU
        self.wz_s = (1 - k) * self.wz_s + k * wz  # yaw rate without the per-step torso sway
        wz_r = self.wz_s if self.smooth_yaw else wz
        cw = self.cmd[:, 2]
        q, dq = qpos[:, self.qadr], qvel[:, self.dadr]
        fh = fpos[..., 2] - self.foot_h0
        contact = fh < 0.02
        ph = (self.t % sp.period) / sp.period
        stance = np.stack([ph < 0.55, ((ph + 0.5) % 1.0) < 0.55], -1)
        R = self.reward_w
        cx = self.cmd[:, 0]
        terms = dict(
            track_lin=np.exp(-((cx - vx) ** 2 + (self.cmd[:, 1] - vy) ** 2) / self.track_sigma),
            forward=np.where(np.abs(cx) > 0.05, np.clip(vx * np.sign(cx), 0, np.abs(cx)) / np.maximum(np.abs(cx), 0.05), 0.0),
            track_ang=np.exp(-(cw - wz_r) ** 2 / 0.25),
            turn=np.where(np.abs(cw) > 0.1, np.clip(wz_r * np.sign(cw), 0, np.abs(cw)) / np.maximum(np.abs(cw), 0.1), 0.0),
            lin_vel_z=v_world[:, 2] ** 2, ang_vel_xy=(omega[:, :2] ** 2).sum(-1), orientation=(g[:, :2] ** 2).sum(-1),
            base_height=(qpos[:, 2] - sp.stand_z) ** 2,
            dof_acc=(((dq - self.dq_prev) / sp.control_dt) ** 2).sum(-1),
            action_rate=((self.action - self.last_action) ** 2).sum(-1),
            dof_pos_limits=((sp.lo - q).clip(min=0) + (q - sp.hi).clip(min=0)).sum(-1),
            alive=np.ones(self.B),
            hip_pos=(q[:, sp.act_idx][:, sp.hip_side_idx] - sp.default[sp.act_idx][sp.hip_side_idx]) ** 2 @ np.ones(len(sp.hip_side_idx)),
            contact=(contact == stance).sum(-1).astype(float),
            feet_swing_height=(((fh - 0.08) ** 2) * (~contact)).sum(-1),
            contact_no_vel=((fvel[..., :3] ** 2).sum(-1) * contact).sum(-1),
            torques=(((sp.kp * (tgt - q) - sp.kd * dq).clip(sp.tau_lo, sp.tau_hi)) ** 2).sum(-1),
            yaw_wobble=(wz - self.wz_s) ** 2,
        )
        if sp.gait is not None:
            ref = sp.base((self.B,), ph, self.cmd[:, 0])[:, sp.act_idx]
            # joint angles alone are matched just as well by marching on the spot: imitation pays only as much as the
            # robot also moves at the commanded speed
            terms["imitate"] = np.exp(-((q[:, sp.act_idx] - ref) ** 2).mean(-1) / IMITATE_SIGMA) * terms["track_lin"]
        rew = sum(R.get(k, 0.0) * v for k, v in terms.items()) * sp.control_dt
        self.dq_prev = dq
        fell = (qpos[:, 2] < 0.6 * sp.home_z) | (g[:, 2] > -0.5) | ~np.isfinite(qpos).all(-1)  # g_z = -1 upright
        timeout = self.steps >= self.ep_len
        done = fell | timeout
        rew = np.where(fell, rew - self.fall_penalty, rew)
        st = self.stats
        st["falls"] += int(fell.sum())
        st["episodes"] += int(timeout.sum())
        st["steps"] += self.B
        st["err_v"] += float(np.abs(self.cmd[:, 0] - vx).sum())
        st["err_w"] += float(np.abs(self.cmd[:, 2] - wz).sum())
        st["err_w_s"] += float(np.abs(cw - self.wz_s).sum())
        turning = np.abs(cw) > 0.2  # share of the commanded turn rate achieved (smoothed), like track_moving
        st["turn_moving"] += float(np.clip(self.wz_s * np.sign(cw), 0, None)[turning].sum())
        st["n_turning"] += float(np.abs(cw)[turning].sum())
        moving = np.abs(self.cmd[:, 0]) > 0.15  # share of the commanded speed achieved while asked to walk
        st["track_moving"] += float((np.clip(vx * np.sign(self.cmd[:, 0]), 0, None))[moving].sum())  # standing: 0
        st["n_moving"] += float(np.abs(self.cmd[:, 0])[moving].sum())
        resample = (self.steps % self.cmd_every == 0) & ~done
        if resample.any():
            self._sample_cmd(np.nonzero(resample)[0])
        push = (self.steps % 400 == 200) & ~done            # a shove every 8 s
        if push.any():
            nq = self.m.nq
            self.state[push, 1 + nq:1 + nq + 2] += self.rng.uniform(-0.5, 0.5, (int(push.sum()), 2))
        self.reset(done)
        info = dict(fell=fell)
        return (self.observe(), torch.from_numpy(rew.astype(np.float32)).unsqueeze(1),
                torch.from_numpy(done), info)
