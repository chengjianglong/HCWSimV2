"""Human walk cycles from the Rocketbox motion capture -> assets/human_gait.npz (reference for train_loco.py --reward human).

    tools/blender/blender -b -P blender/extract_gait.py

For each walk clip (male and female; slow, neutral, fast) the joint angles are measured from the skeleton's joint
positions in world space, frame by frame, so they do not depend on the rig's bone axes:
  hip_flex   thigh angle forward of vertical, in the sagittal plane       (+ = leg forward)
  hip_abd    thigh angle out to the side, in the frontal plane            (+ = away from the body; cycle mean removed)
  knee_flex  thigh-to-shank angle                                         (+ = bent)
  ankle_dors foot-to-shank angle minus its value at mid-stance            (+ = toes up)
  sh_flex    upper-arm angle forward of vertical                          (+ = arm forward)
  el_flex    upper-arm-to-forearm angle                                   (+ = bent)
  pelvis_yaw, pelvis_roll  oscillation of the hip line about its cycle mean
for the left and right side. Each cycle is resampled to P phases with phase 0 at left heel strike (left foot furthest
ahead), the convention of the walker's gait clock (worldsim.wbc.loco_env: left foot in stance for phase < 0.55).
"""
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

RB = os.path.join(C.ASSETS, "rocketbox", "animations")
OUT = os.path.join(C.ASSETS, "human_gait.npz")
CLIP_FPS = 30.0
P = 64
CLIPS = [f"{g}_walk_{s}_01" for s in ("slow", "neutral", "fast") for g in ("m", "f")]
SIDES = ("L", "R")
NAMES = ["hip_flex", "hip_abd", "knee_flex", "ankle_dors", "sh_flex", "el_flex"]


def bone_pos(arm, name):
    return np.array(arm.matrix_world @ arm.pose.bones[name].head)


def angle(a, b):
    return math.acos(float(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1)))


def measure(clip):
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.import_scene.fbx(filepath=os.path.join(RB, f"{clip}.fbx"))
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    act = arm.animation_data.action
    f0, f1 = (int(round(v)) for v in act.frame_range)
    sc = bpy.context.scene
    up = np.array([0.0, 0.0, 1.0])
    rows, lead, hips_y, pel = [], [], [], []
    for f in range(f0, f1):
        sc.frame_set(f)
        P_ = {k: {s: bone_pos(arm, f"Bip01 {s} {k}") for s in SIDES} for k in ("Thigh", "Calf", "Foot", "Toe0", "UpperArm", "Forearm", "Hand")}
        hl, hr = P_["Thigh"]["L"], P_["Thigh"]["R"]
        lat = hl - hr
        lat[2] = 0
        lat /= np.linalg.norm(lat)                      # body left, horizontal
        fwd = np.cross(lat, up)                         # forward = left x up (x fwd, y left, z up)
        hips_y.append(math.atan2(lat[1], lat[0]))
        pel.append(math.atan2((hl - hr)[2], np.linalg.norm((hl - hr)[:2])))
        lead.append(np.dot(P_["Foot"]["L"] - P_["Foot"]["R"], fwd))
        r = []
        for s, side in zip(SIDES, (1.0, -1.0)):
            th = P_["Calf"][s] - P_["Thigh"][s]
            sh = P_["Foot"][s] - P_["Calf"][s]
            ft = P_["Toe0"][s] - P_["Foot"][s]
            ua = P_["Forearm"][s] - P_["UpperArm"][s]
            fa = P_["Hand"][s] - P_["Forearm"][s]
            hip_flex = math.atan2(np.dot(th, fwd), -np.dot(th, up))
            hip_abd = math.atan2(side * np.dot(th, lat), -np.dot(th, up))
            knee = angle(th, sh)
            ankle = math.pi / 2 - angle(-sh, ft)
            sh_flex = math.atan2(np.dot(ua, fwd), -np.dot(ua, up))
            el = angle(ua, fa)
            r.append([hip_flex, hip_abd, knee, ankle, sh_flex, el])
        rows.append(r)
    A = np.array(rows)                                  # [T, 2, K]
    lead = np.array(lead)
    T = len(lead)
    # one cycle per clip (walk clips loop): phase 0 where the left foot is furthest ahead
    ph0 = (-np.angle(np.fft.rfft(lead)[1]) / (2 * math.pi)) % 1.0  # lead ~ cos(2 pi (t/T - ph0)): max at ph0
    t = (np.arange(P) / P + ph0) % 1.0 * T
    i0 = np.floor(t).astype(int) % T
    i1 = (i0 + 1) % T
    w = (t - np.floor(t))[:, None, None]
    cyc = A[i0] * (1 - w) + A[i1] * w                    # [P, 2, K]
    cyc[:, :, 1] -= cyc[:, :, 1].mean(0)               # abduction: oscillation only
    # ankle: zero at mid-stance (phase 0.3 for the left foot, 0.8 for the right)
    for s, ms in ((0, 0.3), (1, 0.8)):
        cyc[:, s, 3] -= cyc[int(ms * P), s, 3]
    yaw = np.unwrap(np.array(hips_y))
    pel = np.array(pel)
    osc = lambda x: x - np.polyval(np.polyfit(np.arange(T), x, 1), np.arange(T))  # noqa: E731
    pel_c = np.stack([osc(yaw)[i0] * (1 - w[:, 0, 0]) + osc(yaw)[i1] * w[:, 0, 0],
                      osc(pel)[i0] * (1 - w[:, 0, 0]) + osc(pel)[i1] * w[:, 0, 0]], -1)
    # speed and leg length: the clip's forward travel per cycle (root) and hip height in the first frame
    loc = {fc.array_index: fc for fc in act.fcurves if fc.data_path == "location"}
    stride = math.hypot(*(loc[i].keyframe_points[-1].co[1] - loc[i].keyframe_points[0].co[1] for i in (0, 1)))
    sc.frame_set(f0)
    leg = float(np.mean([bone_pos(arm, f"Bip01 {s} Thigh")[2] for s in SIDES]))
    period = (f1 - f0) / CLIP_FPS
    return dict(angles=cyc, pelvis=pel_c, period=period, stride=stride, leg=leg, speed=stride / period)


def main():
    out = {}
    for c in CLIPS:
        r = measure(c)
        out[c] = r
        a = np.degrees(r["angles"])
        print(f"[gait] {c}: speed {r['speed']:.2f} m/s, period {r['period']:.2f} s, stride {r['stride']:.2f} m, leg {r['leg']:.2f} m | "
              f"L hip {a[:, 0, 0].min():.0f}..{a[:, 0, 0].max():.0f}, knee {a[:, 0, 2].min():.0f}..{a[:, 0, 2].max():.0f}, "
              f"ankle {a[:, 0, 3].min():.0f}..{a[:, 0, 3].max():.0f}, shoulder {a[:, 0, 4].min():.0f}..{a[:, 0, 4].max():.0f}, "
              f"elbow {a[:, 0, 5].min():.0f}..{a[:, 0, 5].max():.0f} deg")
    np.savez(OUT, clips=np.array(CLIPS), names=np.array(NAMES), sides=np.array(SIDES),
             angles=np.stack([out[c]["angles"] for c in CLIPS]), pelvis=np.stack([out[c]["pelvis"] for c in CLIPS]),
             period=np.array([out[c]["period"] for c in CLIPS]), stride=np.array([out[c]["stride"] for c in CLIPS]),
             leg=np.array([out[c]["leg"] for c in CLIPS]), speed=np.array([out[c]["speed"] for c in CLIPS]))
    print(f"[gait] -> {OUT}")


main()
