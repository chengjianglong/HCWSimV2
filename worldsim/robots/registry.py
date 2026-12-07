"""configs/robots.json: which robots exist, where their models live, and their per-body agent parameters.

A *body* is "human" or a robot id. The world env takes a list of bodies, one per agent slot.
"""
import functools
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPEC = os.path.join(ROOT, "configs", "robots.json")
ROBOT_DIR = os.path.join(ROOT, "assets", "robots")
BODY_HUMAN = "human"
AGENT_KEYS = ("radius", "max_speed", "min_speed", "accel", "max_turn", "turn_accel", "social_dist", "stride")
REQUIRED = ("maker", "model", "approximation", "source", "mjcf", "specs", "agent", "cameras", "ee", "locomotion")


@functools.lru_cache(maxsize=None)
def _spec(path=SPEC):
    with open(path) as f:
        return json.load(f)


def load_registry(path=SPEC):
    """Robot id -> entry, validated."""
    reg = _spec(path)["robots"]
    for rid, r in reg.items():
        missing = [k for k in REQUIRED if k not in r]
        if missing:
            raise ValueError(f"robots.json: {rid} lacks {missing}")
        if set(AGENT_KEYS) - set(r["agent"]):
            raise ValueError(f"robots.json: {rid}.agent lacks {sorted(set(AGENT_KEYS) - set(r['agent']))}")
        if r["approximation"] != ("generator" in r["source"]):
            raise ValueError(f"robots.json: {rid}: approximations (only) are generated")
        if not {"physics", "visual"} <= set(r["mjcf"]):
            raise ValueError(f"robots.json: {rid}.mjcf needs physics and visual")
    return reg


def body_names(path=SPEC):
    """All body types, human first; the index is the body id used in observations and exports."""
    return [BODY_HUMAN] + sorted(load_registry(path))


def agent_params(body, path=SPEC):
    if body == BODY_HUMAN:
        return dict(_spec(path)["human"]["agent"])
    return {k: load_registry(path)[body]["agent"][k] for k in AGENT_KEYS}


def robot_path(rid, which="visual", root=ROBOT_DIR):
    """Absolute path of a robot's MJCF ('visual' or 'physics'), or of any file inside its folder."""
    r = load_registry()[rid]
    rel = r["mjcf"].get(which, which)
    return os.path.join(root, rid, rel)


def available(root=ROBOT_DIR):
    """Robot ids whose models are present on disk (run scripts/fetch_robots.py for the rest)."""
    return [rid for rid in sorted(load_registry())
            if os.path.exists(robot_path(rid, "physics", root)) and os.path.exists(robot_path(rid, "visual", root))]
