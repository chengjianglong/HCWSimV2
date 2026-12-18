"""Benchmark trained walkers on fixed commands in MuJoCo: straight-line speed, turn rate reached, falls.

    .venv/bin/python scripts/walker_bench.py figure02_approx runs/loco_figure02_approx/walker.pt --tag final \
        --out docs/media/walker_bench.json

Each command (turning in place and while walking at 0.4 m/s, at +-0.5 and +-1.0 rad/s; straight lines at 1/4..4/4
of the robot's max speed) runs on `--reps` robots for 8 s; the yaw rate and speed are measured over the last 6 s
(heading change and distance, so the per-step torso sway averages out). Results are merged into --out by robot/tag.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from worldsim.policy import ActorCritic  # noqa: E402
from worldsim.robots.registry import agent_params  # noqa: E402
from worldsim.wbc.loco_env import LocoEnv, quat_yaw  # noqa: E402


def bench(rid, ckpt, reps=8, threads=4, vmax=None, settle=100, measure=300):
    vmax = vmax or agent_params(rid)["max_speed"]
    turns = [(vx, w) for vx in (0.0, 0.4) for w in (-1.0, -0.5, 0.5, 1.0)]
    straight = [(round(float(v), 3), 0.0) for v in np.linspace(vmax / 4, vmax, 4)]
    cmds = turns + straight
    B = len(cmds) * reps
    ck = torch.load(ckpt, weights_only=False, map_location="cpu")
    reward = ck.get("reward", "default")  # the walker's own mode: "human" walkers run on the human gait reference
    env = LocoEnv(rid, B, threads, seed=1, episode_s=1e6, cmd_resample_s=1e6, cmd_max=vmax,
                  reward=reward if reward == "human" else "default")
    if env.spec.gait is not None:
        env.spec.set_blend(ck.get("blend", 1.0))
    net = ActorCritic.from_checkpoint(ck)
    cmd = np.array([(vx, 0.0, w) for vx, w in cmds for _ in range(reps)])
    env.cmd[:] = cmd
    alive = np.ones(B, bool)
    turn = np.zeros(B)
    prev = p0 = None
    for t in range(settle + measure):
        with torch.no_grad():
            a, _, _ = net.act(env.observe(), deterministic=True)
        _, _, _, info = env.step(a)
        alive &= ~info["fell"]
        env.cmd[:] = cmd  # no resampling, no reset of the command after a fall
        yaw, xy = quat_yaw(env.state[:, 4:8]), env.state[:, 1:3].copy()
        if t == settle:
            prev, p0 = yaw, xy
        elif t > settle:
            turn += (yaw - prev + np.pi) % (2 * np.pi) - np.pi
            prev = yaw
    T = (measure - 1) * env.spec.control_dt
    rate, speed = turn / T, np.linalg.norm(xy - p0, axis=1) / T
    out = dict(turn=[], straight=[], falls=int((~alive).sum()), robot_minutes=B * (settle + measure) * env.spec.control_dt / 60)
    for i, (vx, w) in enumerate(cmds):
        s = slice(i * reps, (i + 1) * reps)
        ok = alive[s]
        if w:
            out["turn"].append(dict(vx=vx, cmd=w, rate=float(rate[s][ok].mean()) if ok.any() else None))
        else:
            out["straight"].append(dict(cmd=vx, speed=float(speed[s][ok].mean()) if ok.any() else None))
    ratios = [r["rate"] / r["cmd"] for r in out["turn"] if r["rate"] is not None]
    out["turn_ratio"] = float(np.mean(ratios))                         # 1 = turns at the commanded rate
    out["turn_err"] = float(np.mean([abs(x - 1) for x in ratios]))      # mean relative error
    out["top_speed"] = max(r["speed"] for r in out["straight"] if r["speed"] is not None)
    out["falls_per_min"] = out["falls"] / out["robot_minutes"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("robot")
    ap.add_argument("ckpt")
    ap.add_argument("--tag", required=True, help="label of this walker version, e.g. default / speed / turn")
    ap.add_argument("--out", default="docs/media/walker_bench.json")
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--vmax", type=float, help="fastest straight command (default: the robot's world max_speed)")
    a = ap.parse_args()
    r = bench(a.robot, a.ckpt, a.reps, a.threads, a.vmax)
    data = json.load(open(a.out)) if os.path.exists(a.out) else {}
    data.setdefault(a.robot, {})[a.tag] = r
    with open(a.out, "w") as f:
        json.dump(data, f, indent=1)
    print(f"[walker] {a.robot} {a.tag}: top speed {r['top_speed']:.2f} m/s, turn ratio {r['turn_ratio']:.2f} "
          f"(err {r['turn_err']:.0%}), falls {r['falls']} ({r['falls_per_min']:.2f}/min)")


if __name__ == "__main__":
    main()
