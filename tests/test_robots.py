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
        assert a["min_speed"] < 0 < a["accel"] and a["max_turn"] > 0, rid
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
