#!/usr/bin/env python3
"""Generate an approximate humanoid (MJCF) for a robot that has no published model (configs/robots.json entries with
"approximation": true, e.g. the Figure 02 and Tesla Optimus stand-ins).

    python scripts/gen_approx_humanoid.py figure02_approx --out assets/robots/figure02_approx

The body is built from the publicly reported height and mass, generic human-like segment proportions (Winter's
anthropometric fractions, adjusted by the entry's "proportions") and a generic actuator layout:
waist 3, neck 2, per arm 7 + a 1-DoF gripper, per leg 6 = 33 actuated joints. Capsules and boxes in neutral grey;
no logos, no trade dress. It is a stand-in for simulation and data generation, NOT a model of the real machine.
"""
import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# mass fractions (sum 1) and length fractions of height
MASS = dict(pelvis=0.14, torso=0.30, head=0.06, upper_arm=0.028, forearm=0.018, hand=0.010, finger=0.002,
            thigh=0.10, shank=0.045, foot=0.017)
# torque limits per kg of robot mass [Nm/kg]
TAU = dict(hip_pitch=3.2, hip_roll=2.2, hip_yaw=1.4, knee=3.6, ankle_pitch=1.6, ankle_roll=0.8,
           waist_yaw=1.4, waist_roll=1.4, waist_pitch=1.4, neck_yaw=0.12, neck_pitch=0.12,
           shoulder_pitch=0.9, shoulder_roll=0.9, shoulder_yaw=0.5, elbow=0.6,
           wrist_yaw=0.15, wrist_pitch=0.15, wrist_roll=0.15)
RANGE = dict(hip_pitch=(-2.4, 2.0), hip_roll=(-0.5, 0.5), hip_yaw=(-0.8, 0.8), knee=(-0.05, 2.4),
             ankle_pitch=(-0.9, 0.6), ankle_roll=(-0.3, 0.3), waist_yaw=(-1.5, 1.5), waist_roll=(-0.4, 0.4),
             waist_pitch=(-0.5, 0.9), neck_yaw=(-1.2, 1.2), neck_pitch=(-0.6, 0.8),
             shoulder_pitch=(-3.0, 1.2), shoulder_roll=(-0.3, 2.6), shoulder_yaw=(-2.6, 2.6), elbow=(-0.1, 2.5),
             wrist_yaw=(-1.6, 1.6), wrist_pitch=(-1.2, 1.2), wrist_roll=(-1.2, 1.2))
AXIS = dict(pitch="0 1 0", roll="1 0 0", yaw="0 0 1")
HOME_KNEE = 0.30   # standing knee bend [rad]; hips and ankles share it so the trunk stays upright


def f(*v):
    return " ".join(f"{x:.4f}" for x in v)


def dims(h, p):
    leg = p["leg_frac"] * h                     # hip joint height when standing straight
    ankle = 0.045 * h
    thigh = shank = (leg - ankle) / 2
    shoulder_z = 0.818 * h                      # above the floor
    waist_up = shoulder_z - leg - 0.06 * h       # pelvis -> shoulder line
    return dict(h=h, leg=leg, ankle=ankle, thigh=thigh, shank=shank, waist_up=waist_up,
                neck=0.05 * h, head=0.13 * h, upper_arm=0.186 * h, forearm=0.146 * h, hand=0.09 * h,
                foot=0.152 * h, sw=p["shoulder_width"], hw=p["hip_width"], depth=p["torso_depth"])


def joint(name, kind, side=""):
    lo, hi = RANGE[kind]
    if side == "right" and kind.split("_")[-1] in ("roll", "yaw"):
        lo, hi = -hi, -lo
    return f'<joint name="{name}_joint" axis="{AXIS.get(kind.split("_")[-1], AXIS["pitch"])}" range="{lo:.3f} {hi:.3f}"/>'


def build(rid, r):
    p, s = r["proportions"], r["specs"]
    m = s["mass"]
    d = dims(s["height"], p)
    act = []

    def J(name, kind, side=""):
        act.append((name, kind))
        return joint(name, kind, side)

    def leg(side):
        sg = 1 if side == "left" else -1
        y = sg * d["hw"] / 2
        return f"""
      <body name="{side}_hip_pitch_link" pos="0 {y:.4f} -0.06">
        {J(f"{side}_hip_pitch", "hip_pitch")}
        <geom class="joint" type="sphere" size="{0.055 * d['h'] / 1.7:.4f}" mass="{m * 0.01:.3f}"/>
        <body name="{side}_hip_roll_link">
          {J(f"{side}_hip_roll", "hip_roll", side)}
          <body name="{side}_hip_yaw_link">
            {J(f"{side}_hip_yaw", "hip_yaw", side)}
            <geom class="shell" type="capsule" fromto="0 0 0 0 0 {-d['thigh']:.4f}" size="{0.062 * d['h'] / 1.7:.4f}" mass="{m * MASS['thigh']:.3f}"/>
            <body name="{side}_knee_link" pos="0 0 {-d['thigh']:.4f}">
              {J(f"{side}_knee", "knee")}
              <geom class="shell" type="capsule" fromto="0 0 0 0 0 {-d['shank']:.4f}" size="{0.048 * d['h'] / 1.7:.4f}" mass="{m * MASS['shank']:.3f}"/>
              <body name="{side}_ankle_pitch_link" pos="0 0 {-d['shank']:.4f}">
                {J(f"{side}_ankle_pitch", "ankle_pitch")}
                <body name="{side}_ankle_roll_link">
                  {J(f"{side}_ankle_roll", "ankle_roll", side)}
                  <geom name="{side}_foot" class="foot" type="box" pos="{0.25 * d['foot']:.4f} 0 {-d['ankle'] / 2:.4f}" size="{d['foot'] / 2:.4f} {0.035 * d['h'] / 1.7:.4f} {d['ankle'] / 2:.4f}" mass="{m * MASS['foot']:.3f}"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>"""

    def arm(side):
        sg = 1 if side == "left" else -1
        y = sg * d["sw"] / 2
        r_u, r_f = 0.040 * d["h"] / 1.7, 0.033 * d["h"] / 1.7
        return f"""
        <body name="{side}_shoulder_pitch_link" pos="0 {y:.4f} {0.9 * d['waist_up']:.4f}">
          {J(f"{side}_shoulder_pitch", "shoulder_pitch")}
          <geom class="joint" type="sphere" size="{0.05 * d['h'] / 1.7:.4f}" mass="{m * 0.006:.3f}"/>
          <body name="{side}_shoulder_roll_link">
            {J(f"{side}_shoulder_roll", "shoulder_roll", side)}
            <body name="{side}_shoulder_yaw_link">
              {J(f"{side}_shoulder_yaw", "shoulder_yaw", side)}
              <geom class="shell" type="capsule" fromto="0 0 0 0 0 {-d['upper_arm']:.4f}" size="{r_u:.4f}" mass="{m * MASS['upper_arm']:.3f}"/>
              <body name="{side}_elbow_link" pos="0 0 {-d['upper_arm']:.4f}">
                {J(f"{side}_elbow", "elbow")}
                <geom class="shell" type="capsule" fromto="0 0 0 0 0 {-d['forearm']:.4f}" size="{r_f:.4f}" mass="{m * MASS['forearm']:.3f}"/>
                <body name="{side}_wrist_yaw_link" pos="0 0 {-d['forearm']:.4f}">
                  {J(f"{side}_wrist_yaw", "wrist_yaw", side)}
                  <body name="{side}_wrist_pitch_link">
                    {J(f"{side}_wrist_pitch", "wrist_pitch")}
                    <body name="{side}_wrist">
                      {J(f"{side}_wrist_roll", "wrist_roll", side)}
                      <geom class="dark" type="box" pos="0 0 {-0.35 * d['hand']:.4f}" size="{0.02 * d['h'] / 1.7:.4f} {0.04 * d['h'] / 1.7:.4f} {0.35 * d['hand']:.4f}" mass="{m * MASS['hand']:.3f}"/>
                      <site name="{side}_ee" pos="0 0 {-0.75 * d['hand']:.4f}" size="0.01"/>
                      <body name="{side}_finger" pos="0 0 {-0.7 * d['hand']:.4f}">
                        <joint name="{side}_gripper_joint" type="slide" axis="0 {sg} 0" range="0 0.04"/>
                        <geom class="dark" type="box" pos="0 0 {-0.15 * d['hand']:.4f}" size="0.012 0.008 {0.15 * d['hand']:.4f}" mass="{m * MASS['finger']:.3f}"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>"""

    # standing pose: knees bent HOME_KNEE, hips and ankles take half each so the feet stay flat
    hk = HOME_KNEE
    pelvis_z = d["ankle"] + d["thigh"] * math.cos(hk / 2) + d["shank"] * math.cos(hk / 2) + 0.06
    torso_r = d["depth"] / 2
    body = f"""<mujoco model="{rid}">
  <!-- APPROXIMATION generated by scripts/gen_approx_humanoid.py from public specs ({r['model']}):
       height {s['height']} m, mass {s['mass']} kg. Not the real machine; no logos or trade dress. -->
  <compiler angle="radian" autolimits="true"/>
  <default>
    <joint damping="0.5" armature="0.02" frictionloss="0.1"/>
    <geom contype="1" conaffinity="0" condim="3" friction="1.0 0.02 0.01"/>
    <default class="shell"><geom material="shell"/></default>
    <default class="joint"><geom material="joint" contype="0"/></default>
    <default class="dark"><geom material="dark"/></default>
    <default class="foot"><geom material="dark" condim="6" friction="1.2 0.02 0.01" priority="1"/></default>
  </default>
  <asset>
    <material name="shell" rgba="0.80 0.81 0.82 1" specular="0.3" shininess="0.4"/>
    <material name="joint" rgba="0.25 0.26 0.28 1"/>
    <material name="dark" rgba="0.12 0.12 0.13 1"/>
    <material name="visor" rgba="0.03 0.03 0.04 1" specular="0.9" shininess="0.9"/>
  </asset>
  <worldbody>
    <body name="pelvis" pos="0 0 {pelvis_z:.4f}">
      <freejoint name="root"/>
      <site name="imu" size="0.01"/>
      <geom class="shell" type="ellipsoid" size="{0.42 * d['depth']:.4f} {0.55 * d['hw'] + 0.04:.4f} 0.085" mass="{m * MASS['pelvis']:.3f}"/>
      <body name="waist_yaw_link" pos="0 0 0.06">
        {J("waist_yaw", "waist_yaw")}
        <body name="waist_roll_link">
          {J("waist_roll", "waist_roll")}
          <body name="torso_link">
            {J("waist_pitch", "waist_pitch")}
            <geom class="shell" type="ellipsoid" pos="0 0 {0.68 * d['waist_up']:.4f}" size="{torso_r:.4f} {0.40 * d['sw']:.4f} {0.36 * d['waist_up']:.4f}" mass="{m * MASS['torso'] * 0.7:.3f}"/>
            <geom class="joint" type="capsule" fromto="0 0 {0.06 * d['waist_up']:.4f} 0 0 {0.40 * d['waist_up']:.4f}" size="{0.62 * torso_r:.4f}" mass="{m * MASS['torso'] * 0.3:.3f}"/>
            <body name="neck_link" pos="0 0 {d['waist_up'] + 0.01:.4f}">
              {J("neck_yaw", "neck_yaw")}
              <geom class="joint" type="capsule" fromto="0 0 0 0 0 {d['neck']:.4f}" size="{0.035 * d['h'] / 1.7:.4f}" mass="{m * 0.01:.3f}"/>
              <body name="head" pos="0 0 {d['neck']:.4f}">
                {J("neck_pitch", "neck_pitch")}
                <geom class="shell" type="ellipsoid" pos="0 0 {0.5 * d['head']:.4f}" size="{0.42 * d['head']:.4f} {0.36 * d['head']:.4f} {0.5 * d['head']:.4f}" mass="{m * MASS['head']:.3f}"/>
                <geom class="dark" material="visor" type="box" pos="{0.36 * d['head']:.4f} 0 {0.55 * d['head']:.4f}" size="0.012 {0.25 * d['head']:.4f} {0.16 * d['head']:.4f}" contype="0" mass="0.01"/>
              </body>
            </body>{arm("left")}{arm("right")}
          </body>
        </body>
      </body>{leg("left")}{leg("right")}
    </body>
  </worldbody>
  <actuator>
"""
    for name, kind in act:
        t = TAU[kind] * m
        body += f'    <motor name="{name}" joint="{name}_joint" ctrlrange="{-t:.1f} {t:.1f}"/>\n'
    for side in ("left", "right"):
        body += f'    <position name="{side}_gripper" joint="{side}_gripper_joint" kp="200" ctrlrange="0 0.04"/>\n'
    body += "  </actuator>\n  <sensor>\n    <framequat name=\"imu_quat\" objtype=\"site\" objname=\"imu\"/>\n" \
            "    <gyro name=\"imu_gyro\" site=\"imu\"/>\n  </sensor>\n"
    # home keyframe: joint order = document order of the joints above
    names = [n for n, _ in act]
    # document order: waist(3), neck(2), left arm(6)+gripper, right arm(6)+gripper, left leg(6), right leg(6)
    seq = ["waist_yaw", "waist_roll", "waist_pitch", "neck_yaw", "neck_pitch"]
    for side in ("left", "right"):
        seq += [f"{side}_{j}" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                         "wrist_yaw", "wrist_pitch", "wrist_roll")] + [f"{side}_gripper"]
    for side in ("left", "right"):
        seq += [f"{side}_{j}" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    home = {f"{s}_hip_pitch": -hk / 2 for s in ("left", "right")}
    home |= {f"{s}_knee": hk for s in ("left", "right")}
    home |= {f"{s}_ankle_pitch": -hk / 2 for s in ("left", "right")}
    home |= {f"{s}_elbow": 0.3 for s in ("left", "right")}
    home |= {"left_shoulder_roll": 0.1, "right_shoulder_roll": -0.1}
    q = [home.get(n, 0.0) for n in seq]
    assert set(seq) == set(names) | {"left_gripper", "right_gripper"}, set(seq) ^ set(names)
    # links that carry only a joint (no geom) get a small explicit inertia, so the model compiles anywhere
    import re
    def _inertial(mt):
        return mt.group(0) + f'\n{" " * (len(mt.group(1)) + 2)}<inertial pos="0 0 0" mass="{0.004 * m:.3f}" diaginertia="2e-4 2e-4 2e-4"/>'
    body = re.sub(r'(\s*)<body name="[a-z_]*(waist_yaw|waist_roll|hip_roll|ankle_pitch|shoulder_roll|wrist_yaw|wrist_pitch)_link"[^>]*>',
                  _inertial, body)
    body += f'  <keyframe>\n    <key name="home" qpos="0 0 {pelvis_z:.4f} 1 0 0 0 {f(*q)}"/>\n  </keyframe>\n</mujoco>\n'
    return body, d, pelvis_z


def main():
    from worldsim.robots.registry import load_registry
    ap = argparse.ArgumentParser()
    ap.add_argument("robot")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = load_registry()[a.robot]
    if not r["approximation"]:
        sys.exit(f"{a.robot} has an official model; use scripts/fetch_robots.py")
    xml, d, z = build(a.robot, r)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, r["mjcf"]["physics"]), "w") as fh:
        fh.write(xml)
    with open(os.path.join(a.out, "info.json"), "w") as fh:
        json.dump({"id": a.robot, "maker": r["maker"], "model": r["model"], "approximation": True,
                   "generator": "scripts/gen_approx_humanoid.py", "specs": r["specs"], "proportions": r["proportions"],
                   "note": "Generic humanoid built to publicly reported specs; not the real machine."}, fh, indent=1)
    print(f"[approx] {a.robot}: {r['specs']['height']} m, {r['specs']['mass']} kg, pelvis at {z:.3f} m -> {a.out}")


if __name__ == "__main__":
    main()
