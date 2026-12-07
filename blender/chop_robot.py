"""The chopping task (blender/chop.py) performed by a humanoid robot instead of the Rocketbox cook.

The task timeline is the human one (chop.Episode.schedule: knife strokes, claw grip, phases), so robot and human
episodes are directly comparable. The robot stands at the counter where the cook stood, facing the worktop; its
arms are solved by MuJoCo IK in the repository's Python (worldsim/robots/ik_traj.py, run as a subprocess because
Blender's Python has no MuJoCo): the right hand's tool point follows the knife handle, the left hand's the claw
point on the apple, each blended from the rest pose by the same engagement weights the human arms use. The
hands close with the same grip signal. The knife and apple slices move exactly as in the human episodes.
"""
import json
import math
import os
import subprocess
import tempfile

import bpy
import numpy as np
from mathutils import Matrix, Vector

import chop
import common as C
import robots as RB

VENV_PY = os.path.join(C.ROOT, ".venv", "bin", "python")


class RobotEpisode(chop.Episode):
    def __init__(self, spec, rng, robot, **kw):
        super().__init__(spec, rng, avatar=robot, **kw)
        self.robot_id = robot
        self.arm = None

    def build_cook(self):
        """The robot at the cook's spot (work frame origin), facing the counter (+y of the work frame)."""
        self.robot = RB.import_robot(self.robot_id, "robot", self.col)
        tree = self.robot["tree"]
        W = self.work.matrix_world
        base = W @ Vector((0, -self.stand_back(), tree["root_height"]))
        self.base_yaw = math.atan2(W[1][1], W[0][1])  # work +y in the world
        root = self.robot["root"]
        root.location = base
        root.rotation_mode = "XYZ"
        root.rotation_euler = (0, 0, self.base_yaw)
        RB.pose_joints(self.robot, tree["joint_names"], tree["home"])
        self.look = C.empty("look_target", collection=self.col)
        bpy.context.view_layer.update()

    def stand_back(self):
        """Extra distance from the cook's spot: tall robots step back a little to keep the elbows free."""
        h = self.robot["tree"]["height"] if hasattr(self, "robot") else 1.6
        return float(np.clip(0.12 * (h - 1.3), 0.0, 0.08))

    def animate(self):
        S = self.schedule()
        Wm, n_frames, d, period = S.Wm, S.n_frames, S.d, S.period
        req = dict(robot=self.robot_id, base=dict(pos=list(self.robot["root"].location), yaw=self.base_yaw), frames=[])
        for f in range(1, n_frames + 1):
            t = (f - 1) / chop.FPS
            kp, phase = S.knife_pose(t)
            self.timeline.append(phase)
            chop.key_matrix(self.knife, f, Wm @ kp)
            w_r = S.ramp(t, S.t_reach0, d["reach"]) * (1 - S.ramp(t, S.t_retr0, d["retract"]))
            w_l = S.ramp(t, S.t_lift0, d["lift"] * 0.9) * (1 - S.ramp(t, S.t_ret0 + 0.2, d["ret"] + 0.3))
            g_r = S.ramp(t, S.t_grasp0 - 0.1, d["grasp"]) * (1 - S.ramp(t, S.t_rel0, d["release"]))
            handle = (Wm @ kp @ Matrix.Translation((0, -0.01, 0.0))).translation  # knife frame origin = handle centre
            claw = (Wm @ S.claw_pose(t)).translation
            req["frames"].append(dict(right=list(handle), left=list(claw), w_right=w_r, w_left=w_l,
                                      grip_right=g_r, grip_left=0.6 * w_l))
            self.gripper.append((g_r, w_l))
        self._animate_pieces(S.t_chop0, period)
        for fc in self.knife.animation_data.action.fcurves:
            for k in fc.keyframe_points:
                k.interpolation = "LINEAR"
        self.ik = solve_ik(req)
        frames = np.arange(1, n_frames + 1, dtype=np.float32)
        RB.key_joints(self.robot, self.ik["joint_names"], np.array(self.ik["qpos"]), frames)
        return dict(durations=d, period=period, t_chop0=S.t_chop0, n_frames=n_frames)

    def hand_pose(self, side, f):
        """Reached tool point of a hand at scene frame f (from the IK), with the hand link's orientation."""
        q = self.robot["frames"][self.entry["ee"][side]].matrix_world.to_quaternion()
        return dict(pos=self.ik["hand_points"][f - 1][side], quat_wxyz=list(q))

    def ik_error(self, side, f):
        return self.ik["ik_err"][f - 1][side]

    @property
    def entry(self):
        with open(os.path.join(C.ROOT, "configs", "robots.json")) as fh:
            return json.load(fh)["robots"][self.robot_id]


def solve_ik(req):
    with tempfile.TemporaryDirectory() as tmp:
        a, b = os.path.join(tmp, "req.json"), os.path.join(tmp, "res.json")
        with open(a, "w") as f:
            json.dump(req, f)
        r = subprocess.run([VENV_PY, "-m", "worldsim.robots.ik_traj", a, b], cwd=C.ROOT, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"robot IK failed:\n{r.stderr[-2000:]}")
        print(r.stdout.strip(), flush=True)
        with open(b) as f:
            return json.load(f)
