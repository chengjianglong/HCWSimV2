"""Closed loop: the learned navigation policy commands physics robots in MuJoCo, inside the kinematic world.

Every env step (dt = 0.05 s):
  1. the navigation policy acts for every agent; the torch env (one world) moves the people and the cars and
     integrates each robot's commanded unicycle state (v, w) within the robot's own limits;
  2. each physics robot's walker tracks (v, w) for dt in MuJoCo (500 Hz physics, 50 Hz walker), among the
     world's colliders, with the people and cars as mocap bodies it can bump into;
  3. the robots' measured pose and speed are written back into the env, so the next observation (and the
     goals, routes and collisions) see where the robot really is.

Robots without a walker (none published and none trained yet; see train_loco.py) stay kinematic.
A robot that falls (base below 55 % of its standing height, or tilted > 60 deg) is counted and stood up again
where it fell.
"""
import math

import mujoco
import numpy as np
import torch

from ..env import VecRoomEnv
from ..export import package
from ..robots.model import RobotModel
from ..robots.upper_body import naturalize, norm
from .controllers import make_controller, yaw_of
from .scene import build_scene, hide_mocap, set_mocap


TURN_TAU = 0.3  # s, low-pass of the turn rate sent to the walkers


@torch.no_grad()
def physics_rollout(net, layout, spec_path, n_agents, steps=600, seed=0, device="cpu", env_cfg=None,
                    deterministic=True, log=print):
    env = VecRoomEnv(layout, 1, n_agents, device, env_cfg, seed=seed)
    net.eval()
    bodies = [env.body_names[b] for b in env.body[0].tolist()]
    robots = [i for i, b in enumerate(bodies) if b != "human"]
    # which robots have a walker: build a probe scene per robot type once
    walkable = {}
    for rid in sorted({bodies[i] for i in robots}):
        s, _ = build_scene(spec_path, [rid])
        walkable[rid] = make_controller(rid, s.compile(), "r0/") is not None
    phys = [i for i in robots if walkable[bodies[i]]]
    kin_robots = [i for i in robots if not walkable[bodies[i]]]
    if kin_robots:
        log(f"[physics] no walker for {sorted({bodies[i] for i in kin_robots})}: kinematic (train_loco.py trains one)")
    people = [i for i in range(n_agents) if i not in phys]
    n_cars = env.traffic.C if env.traffic is not None else 0
    car_size = tuple(layout.traffic["car_size"]) if n_cars else (4.5, 1.85, 1.45)
    spec, _ = build_scene(spec_path, [bodies[i] for i in phys], n_people=len(people), n_cars=n_cars, car_size=car_size)
    m = spec.compile()
    d = mujoco.MjData(m)
    ctls = [make_controller(bodies[i], m, f"r{k}/") for k, i in enumerate(phys)]
    dt = env.c["dt"]
    nsub = int(round(dt / m.opt.timestep))
    home_z = {i: RobotModel(bodies[i], "physics").home()[2] for i in phys}

    def place(k, i):
        ctls[k].reset()
        ctls[k].home_qpos(d, env.pos[0, i].tolist(), float(env.yaw[0, i]))

    for k, i in enumerate(phys):
        place(k, i)
    mujoco.mj_forward(m, d)

    # visual joint order per robot (the physics model may drive only the legs)
    vis = {i: RobotModel(bodies[i], "visual") for i in robots}
    J = max([len(vis[i].joints) for i in robots], default=0)
    base_rec = np.full((steps + 1, n_agents, 7), np.nan, dtype=np.float32)
    q_rec = np.zeros((steps + 1, n_agents, J), dtype=np.float32)
    jnames = np.full((n_agents, J), "", dtype=object)
    cmd_rec = np.zeros((steps + 1, n_agents, 2), dtype=np.float32)  # walker command (v, w) per step
    vis_map = {}
    for i in robots:
        names = vis[i].joint_names
        jnames[i, :len(names)] = names
        q_rec[:, i, :len(names)] = vis[i].home()[vis[i].qadr]
    for k, i in enumerate(phys):
        names = vis[i].joint_names
        sl = ctls[k].slot
        cn = ctls[k].joint_names if hasattr(ctls[k], "joint_names") else ctls[k].spec.joint_names
        # physics and visual joint names may differ by a "_joint" suffix (Unitree H1)
        vnorm = [norm(n) for n in names]
        vis_map[i] = [(vnorm.index(norm(n)), sl.qadr[j]) for j, n in enumerate(cn) if norm(n) in vnorm]

    def record(t):
        for k, i in enumerate(phys):
            sl = ctls[k].slot
            base_rec[t, i] = d.qpos[sl.q0:sl.q0 + 7]
            for vi, qa in vis_map[i]:
                q_rec[t, i, vi] = d.qpos[qa]

    # human-robot contacts: geoms of each mocap person vs the robots' geoms
    human_bodies = {m.body(f"human{j}").id for j in range(len(people))}
    stats = dict(falls=0, track_v=0.0, track_w=0.0, n=0, hr_contacts=0)
    frames, events = [env.snapshot()], []
    record(0)
    obs = env.observe()
    w_f = [0.0] * len(phys)
    for t in range(steps):
        a, _, _ = net.act(obs, deterministic=deterministic)
        obs, _, _, info = env.step(a)
        # the policy's turn rate flips sign ~1.4 times a second; people turn in smooth curves, so the walkers get it
        # low-passed (TURN_TAU); the env keeps the policy's own state and gets the measured pose back
        w_f = [wf + min(dt / TURN_TAU, 1.0) * (float(env.w[0, i]) - wf) for wf, i in zip(w_f, phys)]
        cmd = [(float(env.v[0, i]), w_f[k]) for k, i in enumerate(phys)]
        for k, i in enumerate(phys):
            cmd_rec[t + 1, i] = cmd[k]
        for j, i in enumerate(people):
            set_mocap(m, d, f"human{j}", env.pos[0, i].tolist(), float(env.yaw[0, i]))
        if n_cars:
            cp, cy = env.traffic.xy()[0].cpu().numpy(), env.traffic.yaw()[0].cpu().numpy()
            for c in range(n_cars):
                set_mocap(m, d, f"car{c}", cp[c], float(cy[c]))
        start = [(d.qpos[c.slot.q0:c.slot.q0 + 2].copy(), yaw_of(d.qpos[c.slot.q0 + 3:c.slot.q0 + 7])) for c in ctls]
        touched = False
        for _ in range(nsub):
            for k, c in enumerate(ctls):
                c.control(m, d, (cmd[k][0], 0.0, cmd[k][1]), m.opt.timestep)
            mujoco.mj_step(m, d)
            for ci in range(d.ncon):
                b1, b2 = m.geom_bodyid[d.contact[ci].geom1], m.geom_bodyid[d.contact[ci].geom2]
                if (b1 in human_bodies) != (b2 in human_bodies) and min(b1, b2) > 0:
                    touched = True
        stats["hr_contacts"] += int(touched)
        for k, (c, i) in enumerate(zip(ctls, phys)):
            sl = c.slot
            xy = d.qpos[sl.q0:sl.q0 + 2].copy()
            q = d.qpos[sl.q0 + 3:sl.q0 + 7]
            yw = yaw_of(q)
            v_meas = float(np.dot(xy - start[k][0], [math.cos(yw), math.sin(yw)]) / dt)
            w_meas = float((yw - start[k][1] + math.pi) % (2 * math.pi) - math.pi) / dt
            stats["track_v"] += abs(v_meas - cmd[k][0])
            stats["track_w"] += abs(w_meas - cmd[k][1])
            stats["n"] += 1
            up = 1 - 2 * (q[1] ** 2 + q[2] ** 2)  # cos(tilt)
            if d.qpos[sl.q0 + 2] < 0.55 * home_z[i] or up < 0.5:
                stats["falls"] += 1
                events.append((t + 1, i, "fall"))
                env.pos[0, i] = torch.as_tensor(xy, device=env.device)
                place(k, i)
                mujoco.mj_forward(m, d)
                v_meas = 0.0
            env.pos[0, i] = torch.as_tensor(xy, dtype=env.pos.dtype, device=env.device)
            env.yaw[0, i] = yw
            env.v[0, i] = float(np.clip(v_meas, float(env.p["min_speed"][0, i]), float(env.p["max_speed"][0, i])))
        obs = env.observe()
        frames.append(env.snapshot())
        record(t + 1)
        for n in info["reached"][0].nonzero().flatten().tolist():
            events.append((t + 1, n, "reached"))
        for n in info["car_hit"][0].nonzero().flatten().tolist():
            events.append((t + 1, n, "car_hit"))
    for j in range(len(people)):
        hide_mocap(m, d, f"human{j}")
    # rendered pose: legs and base as simulated, a human-like upper body on top (worldsim.robots.upper_body);
    # the simulated joint angles are kept as robot_qpos_sim
    q_sim = q_rec.copy()
    for i in phys:
        nj = len(vis[i].joint_names)
        q_rec[:, i, :nj] = naturalize(bodies[i], vis[i].joint_names, q_sim[:, i, :nj], base_rec[:, i], dt)
    data = package(env, layout, frames, events)
    n = max(stats["n"], 1)
    phys_summary = dict(robots_physics=[bodies[i] for i in phys], robots_kinematic=[bodies[i] for i in kin_robots],
                        falls=stats["falls"], falls_per_robot_min=stats["falls"] / max(len(phys) * steps * dt / 60, 1e-9),
                        track_err_v=stats["track_v"] / n, track_err_w=stats["track_w"] / n,
                        human_robot_contact_steps=stats["hr_contacts"])
    data.update(robot_base=base_rec, robot_qpos=q_rec, robot_joints=jnames.astype(str),
                robot_cmd=cmd_rec, robot_qpos_sim=q_sim,
                robot_nq=np.array([len(vis[i].joints) if i in vis else 0 for i in range(n_agents)]),
                physics=np.array(phys_summary, dtype=object),
                falls=np.array([e for e in events if e[2] == "fall"], dtype=object))
    return data, phys_summary
