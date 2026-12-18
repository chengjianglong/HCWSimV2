"""Humanoid robots: registry, models, kinematics, gait library and the robot-aware world env.

Tests that need the robot models skip unless scripts/fetch_robots.py has been run (they need no network or Blender).
"""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from worldsim.robots import registry  # noqa: E402

mujoco = pytest.importorskip("mujoco")
HAVE = registry.available()
need_models = pytest.mark.skipif(not HAVE, reason="run scripts/fetch_robots.py")


# ------------------------------------------------------------------ registry
def test_registry_is_consistent():
    reg = registry.load_registry()
    assert {"unitree_g1", "unitree_h1", "agibot_x1", "figure02_approx", "optimus_approx"} <= set(reg)
    for rid, r in reg.items():
        assert r["specs"]["height"] > 1.0 and r["specs"]["mass"] > 20, rid
        a = r["agent"]
        assert 0.15 <= a["radius"] <= 0.4 and 0 < a["max_speed"] <= r["specs"]["max_speed"], rid
        assert a["min_speed"] == 0 < a["accel"] and a["max_turn"] > 0, rid  # robots never walk backwards
        assert r["cameras"] and all({"name", "body", "pos", "pitch", "hfov"} <= set(c) for c in r["cameras"]), rid
        assert set(r["ee"]) == {"left", "right"}, rid
        if r["approximation"]:
            assert "approx" in rid and "generator" in r["source"], rid
        else:
            assert r["source"]["license"] and r["source"]["repo"], rid
    assert registry.body_names()[0] == registry.BODY_HUMAN
    assert registry.agent_params("human")["radius"] == 0.25


@need_models
@pytest.mark.parametrize("rid", HAVE)
def test_model_loads_with_plausible_size(rid):
    from worldsim.robots.model import RobotModel
    r = registry.load_registry()[rid]
    for which in ("physics", "visual"):
        rm = RobotModel(rid, which)
        assert rm.free, f"{rid} {which}: floating base expected"
        assert abs(rm.height() - r["specs"]["height"]) < 0.08, (rid, which, rm.height())
        assert abs(rm.mass() - r["specs"]["mass"]) / r["specs"]["mass"] < 0.2, (rid, which, rm.mass())
        assert rm.m.nu > 0
    names = [RobotModel(rid).m.body(i).name for i in range(RobotModel(rid).m.nbody)]
    for c in r["cameras"]:
        assert c["body"] in names, (rid, c["body"])
    for b in r["ee"].values():
        assert b in names, (rid, b)


@need_models
@pytest.mark.parametrize("rid", HAVE)
def test_home_pose_stands_on_floor(rid):
    from worldsim.robots.model import RobotModel
    rm = RobotModel(rid, "visual")
    rm.d.qpos[:] = rm.home()
    mujoco.mj_forward(rm.m, rm.d)
    assert abs(rm.lowest_point()) < 1e-3


@need_models
def test_ik_reaches_a_worktop_target():
    from worldsim.robots.model import RobotModel
    rid = "figure02_approx" if "figure02_approx" in HAVE else HAVE[0]
    rm = RobotModel(rid)
    q0 = rm.home()
    ee = registry.load_registry()[rid]["ee"]["right"]
    p0, _ = rm.body_pose(ee, q0)
    target = p0 + np.array([0.15, 0.05, 0.10])
    arm = [n for n in rm.joint_names if n.startswith("right_") and any(k in n for k in ("shoulder", "elbow", "wrist"))]
    q, err = rm.ik({ee: (target, None)}, q0, joints=arm)
    assert err < 5e-3
    k = [rm.joint_names.index(n) for n in arm]
    assert np.all(q[rm.qadr[k]] >= rm.lo[k] - 1e-9) and np.all(q[rm.qadr[k]] <= rm.hi[k] + 1e-9)


@need_models
@pytest.mark.parametrize("rid", HAVE)
def test_blender_export_and_gait(rid):
    tree_p = os.path.join(registry.ROBOT_DIR, rid, "blender", "tree.json")
    gait_p = os.path.join(registry.ROBOT_DIR, rid, "gait.npz")
    if not (os.path.exists(tree_p) and os.path.exists(gait_p)):
        pytest.skip("run scripts/fetch_robots.py and python -m worldsim.robots.gait")
    tree = json.load(open(tree_p))
    assert sum(b["parent"] < 0 for b in tree["bodies"]) == 1
    assert all(b["parent"] < i for i, b in enumerate(tree["bodies"]))
    assert all(os.path.exists(os.path.join(os.path.dirname(tree_p), b["mesh"])) for b in tree["bodies"] if b["mesh"])
    g = np.load(gait_p)
    assert list(g["joint_names"]) == tree["joint_names"]
    K, P, J = g["q"].shape
    assert K == len(g["speeds"]) and J == len(tree["joint_names"]) and np.all(np.diff(g["speeds"]) > 0)
    assert np.all(g["stride"] > 0) and np.isfinite(g["q"]).all()


# ------------------------------------------------------------------ world env with robots (CPU, no models needed)
import torch  # noqa: E402

from worldsim.env import VecRoomEnv, obs_dim  # noqa: E402
from worldsim.layout import load_layout  # noqa: E402
from worldsim.policy import ActorCritic, widen_inputs  # noqa: E402

WORLD = os.path.join(ROOT, "configs", "world.json")
ROOM = os.path.join(ROOT, "configs", "room.json")


@pytest.fixture(scope="module")
def WL():
    return load_layout(WORLD, device="cpu")


def test_robot_slots_and_params(WL):
    cfg = dict(n_robots=2, robot_pool=["unitree_h1", "figure02_approx"], n_cars=2)
    env = VecRoomEnv(WL, 6, 5, "cpu", cfg, seed=3)
    names = env.body_names
    assert (env.body[:, :3] == 0).all()
    assert set(env.body[:, 3:].unique().tolist()) <= {names.index("unitree_h1"), names.index("figure02_approx")}
    h1 = registry.agent_params("unitree_h1")
    k = env.body == names.index("unitree_h1")
    assert torch.allclose(env.p["radius"][k], torch.tensor(h1["radius"]))
    assert torch.allclose(env.p["max_speed"][~env.is_robot], torch.tensor(1.5))
    assert env.r_max == pytest.approx(max(0.25, h1["radius"], registry.agent_params("figure02_approx")["radius"]))
    # full-throttle for a while: nobody exceeds their own speed limit; discs never overlap much
    for _ in range(60):
        env.step(torch.ones(6, 5, 2) * torch.tensor([1.0, 0.1]))
        assert (env.v <= env.p["max_speed"] + 1e-6).all()
    d = (env.pos.unsqueeze(2) - env.pos.unsqueeze(1)).norm(dim=-1) + torch.eye(5) * 9
    rsum = env.p["radius"].unsqueeze(2) + env.p["radius"].unsqueeze(1)
    assert (d > 0.8 * rsum).all()
    s = env.summary()
    assert {"robot_success", "robot_goals_per_min", "human_robot_contact_rate"} <= set(s)


def test_robot_pays_for_crowding_people():
    L = load_layout(ROOM, device="cpu")
    env = VecRoomEnv(L, 1, 2, "cpu", dict(n_robots=1, robot_pool=["unitree_g1"], r_social=0.0,
                                          r_robot_social=1.0, robot_social_dist=1.5), seed=0)
    env.pos[0] = torch.tensor([[2.0, 2.0], [2.6, 2.0]])   # human, robot 0.6 m apart
    env.goal[0] = env.pos[0]
    env.prev_dist = env._dist_to_goal(env.pos, env.goal, env.goal_slot)
    _, r, _, info = env.step(torch.zeros(1, 2, 2))
    assert r[0, 1] < r[0, 0] - 0.5        # the robot (slot 1) pays ~0.9, the human does not
    assert not info["hr_contact"].any()


def test_body_obs_and_warm_start(WL):
    base = dict(n_cars=2)
    rob = dict(base, n_robots=1, body_obs=True)
    assert obs_dim(rob, "world") == obs_dim(base, "world") + 5 + 3 * 2
    env = VecRoomEnv(WL, 4, 4, "cpu", rob, seed=1)
    o = env.observe()
    assert o.shape[-1] == env.obs_dim and torch.isfinite(o).all()
    tail = o[..., -(5 + 6):]
    assert (tail[..., 0] == env.is_robot.float()).all()
    # widened checkpoint acts exactly like the original on the shared inputs
    net = ActorCritic(obs_dim(base, "world"))
    with torch.no_grad():
        for prm in net.parameters():
            prm.normal_(0, 0.3)
        net.norm.update(torch.randn(256, net.cfg["obs_dim"]) * 2 + 1)
    wide = ActorCritic.from_checkpoint(widen_inputs(net.checkpoint(), env.obs_dim))
    x = o[..., :net.cfg["obs_dim"]]
    with torch.no_grad():
        assert torch.allclose(net.dist(x).mean, wide.dist(o).mean, atol=1e-5)
        assert torch.allclose(net.value(x), wide.value(o), atol=1e-4)


def test_ppo_runs_with_robots(WL):
    from worldsim.ppo import PPOTrainer, evaluate_policy
    cfg = dict(n_robots=2, body_obs=True, n_cars=2)
    env = VecRoomEnv(WL, 16, 4, "cpu", cfg, seed=2)
    net = ActorCritic(env.obs_dim, hidden=64, layers=2)
    PPOTrainer(net, env, dict(rollout_len=16, epochs=1, minibatches=2), opponent=ActorCritic(env.obs_dim, 2, 64, 2)).train(2)
    m = evaluate_policy(net, lambda: VecRoomEnv(WL, 4, 4, "cpu", cfg, seed=5), 50)
    assert "human_robot_contact_rate" in m and np.isfinite(m["score"])


# ------------------------------------------------------------------ physics (MuJoCo): scene, walkers, export
@need_models
def test_world_scene_has_every_collider():
    from worldsim.wbc.scene import build_scene, count_static_geoms
    s, L = build_scene(WORLD, HAVE[:2], n_people=3, n_cars=2)
    m = s.compile()
    assert count_static_geoms(m) == len(L["colliders"])
    assert sum(1 for b in range(m.nbody) if m.body(b).name.startswith("human")) == 3


@need_models
def test_loco_env_runs_without_nans():
    from worldsim.wbc.loco_env import LocoEnv
    rid = "figure02_approx" if "figure02_approx" in HAVE else HAVE[0]
    env = LocoEnv(rid, num_envs=8, threads=2, seed=0)
    for _ in range(50):  # 1 s
        o, r, d, _ = env.step(torch.zeros(8, 1, env.act_dim))
    assert o.shape == (8, 1, env.obs_dim) and torch.isfinite(o).all() and torch.isfinite(r).all()
    # PD alone holds the standing pose for a second (feet on the floor, not sinking through it)
    z = env._split(env.state)[0][:, 2]
    assert (z > 0.8 * env.spec.home_z).mean() > 0.5


@need_models
@pytest.mark.skipif("unitree_g1" not in HAVE, reason="needs the Unitree G1 model")
def test_pretrained_g1_walks_on_command():
    from worldsim.wbc.controllers import make_controller
    from worldsim.robots.model import load_spec
    s = load_spec("unitree_g1", "physics")
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=1, conaffinity=1)
    m = s.compile()
    m.opt.timestep = 0.002
    d = mujoco.MjData(m)
    c = make_controller("unitree_g1", m)
    c.home_qpos(d)
    for _ in range(int(5 / m.opt.timestep)):
        c.control(m, d, (0.6, 0.0, 0.0), m.opt.timestep)
        mujoco.mj_step(m, d)
    assert d.qpos[2] > 0.6 and np.linalg.norm(d.qpos[:2]) > 1.5   # upright, and walked > 1.5 m in 5 s


@need_models
def test_export_mjcf_roundtrip(tmp_path):
    import subprocess
    out = tmp_path / "mj"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "export_mjcf.py"), "--spec",
                        os.path.join(ROOT, "configs", "kitchen.json"), "--robots", HAVE[0], "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    info = json.load(open(out / "info.json"))
    assert info["static_geoms"] == info["colliders"] > 0
    assert 'file="/' not in (out / "scene.xml").read_text()       # self-contained: relative asset paths
    mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
