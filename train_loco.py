"""Train a robot's low-level walker (velocity tracking in MuJoCo, CPU) with PPO, for robots that have no published
walking policy (AgiBot X1's needs AgiBot's runtime; the Figure 02 / Optimus stand-ins have none).

    python train_loco.py agibot_x1                       # full run (~3-5 h on 16 CPU threads)
    python train_loco.py figure02_approx --updates 20    # quick check
    python train_loco.py unitree_g1 --updates 3000       # works for any robot, also the ones with a pretrained walker

Writes runs/loco_<robot>/walker.pt (picked up by worldsim.wbc.controllers.make_controller, so evaluate.py --physics
then walks the robot in MuJoCo), history.jsonl and TensorBoard logs. When done it re-records the robot's gait
library (assets/robots/<id>/gait.npz) from the new walker, for rendering kinematic rollouts.
"""
import argparse
import json
import os
import time

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))

HP = dict(lr=5e-4, gamma=0.99, lam=0.95, clip=0.2, ent_coef=0.005, vf_coef=1.0, epochs=5, minibatches=4,
          rollout_len=24, max_grad_norm=1.0, target_kl=0.02, selfplay_frac=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("robot")
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--updates", type=int, default=4000)
    ap.add_argument("--threads", type=int, help="MuJoCo threads (default: CPU count - 4)")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from runs/loco_<robot>/walker.pt")
    ap.add_argument("--out", help="default runs/loco_<robot>")
    ap.add_argument("--init", help="start from this walker checkpoint (e.g. one that balances but does not walk)")
    ap.add_argument("--cmd-start", type=float, default=0.4,
                    help="initial max forward command (m/s), raised by 0.1 whenever tracking is good; <= 0: full range")
    ap.add_argument("--cmd-gate", type=float, default=0.7,
                    help="widen the command range when the robot reaches this share of the commanded speed")
    ap.add_argument("--reward", default="default", choices=["default", "speed", "turn", "turn_soft", "human"],
                    help="reward preset (worldsim.wbc.loco_env.REWARD_PRESETS); speed: push walkers that stay slow; turn: speed + turning; turn_soft: gentler turn, harsher falls; human: walk like a person (residual on the retargeted human walk)")
    ap.add_argument("--no-gait", action="store_true", help="do not re-record the gait library at the end")
    ap.add_argument("--blend", type=int, nargs=2, default=[0, 600], metavar=("START", "END"),
                    help="--reward human: raise the human gait blend from 0 at update START to 1 at END (start from a "
                         "walker that already walks: --init, or a few hundred updates of ordinary walking first)")
    a = ap.parse_args()

    from torch.utils.tensorboard import SummaryWriter

    from worldsim.policy import ActorCritic
    from worldsim.ppo import PPOTrainer
    from worldsim.wbc.loco_env import LocoEnv

    torch.manual_seed(a.seed)
    torch.set_num_threads(8)
    out = a.out or os.path.join(ROOT, "runs", f"loco_{a.robot}")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "walker.pt")
    ck0 = torch.load(path, weights_only=False) if a.resume and os.path.exists(path) else None
    cmd0 = (ck0 or {}).get("cmd_max", a.cmd_start if a.cmd_start > 0 else None)
    env = LocoEnv(a.robot, a.envs, a.threads, a.seed, cmd_max=cmd0, reward=a.reward)
    if ck0 is not None:
        net = ActorCritic.from_checkpoint(path)
    elif a.init:
        net = ActorCritic.from_checkpoint(a.init)
    else:
        net = ActorCritic(env.obs_dim, env.act_dim, a.hidden, a.layers, init_log_std=-1.0)
    tr = PPOTrainer(net, env, HP)
    tb = SummaryWriter(os.path.join(out, "tb"))
    print(f"[loco] {a.robot}: obs {env.obs_dim} act {env.act_dim} envs {a.envs} threads {env.nthread} -> {out}", flush=True)
    t0 = time.time()
    best = None
    blend = lambda u: min(1.0, max(0.0, (u - a.blend[0]) / max(a.blend[1] - a.blend[0], 1)))  # noqa: E731
    for u in range(1, a.updates + 1):
        if env.spec.gait is not None:
            env.spec.set_blend(blend(u))
        env.reset_stats()
        logs = tr.train(1)
        s = env.summary()
        logs.update(s)
        for k, v in logs.items():
            tb.add_scalar(f"loco/{k}", v, u)
        if u % 10 == 0 or u == a.updates:
            line = dict(update=u, minutes=round((time.time() - t0) / 60, 1), steps=u * HP["rollout_len"] * a.envs,
                        **{k: round(v, 4) for k, v in logs.items()})
            with open(os.path.join(out, "history.jsonl"), "a") as f:
                f.write(json.dumps(line) + "\n")
            print(f"[loco {u:5d}] {line['minutes']:6.1f} min  blend {env.spec.blend:.2f}  reward {logs['mean_reward']:.4f}  falls/min "
                  f"{s['falls_per_min']:.2f}  err v {s['track_err_v']:.3f} w {s['track_err_w']:.3f}  "
                  f"speed ratio {s['track_moving']:.2f}  turn ratio {s['turn_moving']:.2f}  cmd<={env.cmd_max:.1f}  sps {logs['sps']:.0f}", flush=True)
        # command curriculum: faster commands once the robot tracks the current range and rarely falls
        if (u % 10 == 0 and s["track_moving"] > a.cmd_gate and s["falls_per_min"] < 5
                and env.cmd_max < env.spec.max_speed - 1e-6):
            env.cmd_max = min(env.spec.max_speed, env.cmd_max + 0.1)
            print(f"[loco {u:5d}] command range -> {env.cmd_max:.1f} m/s", flush=True)
        if u % 50 == 0 or u == a.updates:
            ck = net.checkpoint(robot=a.robot, update=u, metrics=s, hp=HP, cmd_max=env.cmd_max, reward=a.reward,
                                blend=env.spec.blend)
            torch.save(ck, path + ".tmp")
            os.replace(path + ".tmp", path)
            # keep the best walker on the full command range (tracking first: standing still never falls)
            key = s["track_err_v"] + 0.5 * s["track_err_w"] + 0.02 * s["falls_per_min"]
            if (env.cmd_max >= env.spec.max_speed - 1e-6 and env.spec.blend >= (1.0 if env.spec.gait is not None else 0.0)
                    and (best is None or key < best)):
                best = key
                torch.save(ck, os.path.join(out, "walker_best.pt"))
    tb.close()
    print(f"[loco] done in {(time.time() - t0) / 3600:.2f} h -> {path}")
    if not a.no_gait:
        from worldsim.robots import gait
        gait.main([a.robot])


if __name__ == "__main__":
    main()
