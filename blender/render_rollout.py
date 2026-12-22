"""Animate the learned trajectories in the Blender room and render a video.

    tools/blender/blender -b -P blender/render_rollout.py -- --rollout renders/rollout.npz \
        [--out renders/rollout.mp4] [--camera corner|top|follow|aerial|cutaway|street|garden] [--engine eevee|cycles] [--device gpu|cpu] \
        [--frames 300] [--res 1280x720] [--samples 32] [--still 120] [--room-scan scan.glb]
        [--humans rocketbox|mannequin] [--avatars Male_Adult_01 Female_Adult_04 ...]

--humans rocketbox (default when assets/rocketbox exists) uses photo-realistic Microsoft Rocketbox
avatars animated with mocap; use --engine cycles for realistic skin/hair.

World rollouts (house + garden + street, from configs/world.json) open assets/world.blend and also
animate the cars; the aerial/cutaway/street/garden cameras exist only there.

Rollouts with humanoid robots (evaluate.py --robots ...) render each robot from its model (blender/robots.py;
run scripts/fetch_robots.py first): kinematic rollouts play the robot's gait library, physics rollouts
(evaluate.py --physics) replay the MuJoCo joint angles. --follow picks the agent the follow camera tracks.

Always also saves the animated scene as a .blend next to --out (open it in Blender to explore).
"""
import argparse
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from build_human import bake_motion, make_human  # noqa: E402


def setup_gpu_cycles(scene, samples, device="gpu"):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.use_persistent_data = True  # keep the static scene (BVH, textures) between animation frames
    if device == "cpu":  # e.g. when the GPUs are busy: Cycles shares instanced geometry, so big scenes fit in RAM
        scene.cycles.device = "CPU"
        return
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for t in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = t
            prefs.get_devices()
            if any(d.type == t for d in prefs.devices):
                break
        except Exception:
            continue
    for d in prefs.devices:
        d.use = d.type != "CPU"
    scene.cycles.device = "GPU"


def goal_markers(data, col, start):
    """Small glowing floor discs showing where each human is heading (constant interpolation)."""
    from build_human import OUTFITS, _fcurve
    T, N = data["goal"].shape[:2]
    frames = np.arange(T, dtype=np.float32) + start
    for i in range(N):
        shirt = OUTFITS[i % len(OUTFITS)][0]
        m = C.material(f"goal_{i}", shirt, 0.5, emission=(*shirt, 2.0))
        o = C.cylinder(f"goal_{i}", (0, 0, 0.004), 0.12, 0.008, m, collection=col)
        o.animation_data_create()
        act = bpy.data.actions.new(f"goal_{i}_motion")
        o.animation_data.action = act
        for k in (0, 1):
            _fcurve(act, "location", k, frames, data["goal"][:, i, k], interp="CONSTANT")


def follow_camera(scene, data, start, target, subtarget="spine", back=1.6, height=1.75, agent=0):
    from build_human import _fcurve
    cam = bpy.data.cameras.new("cam_follow")
    cam.lens = 18
    co = C.link(bpy.data.objects.new("cam_follow", cam))
    pos = data["pos"][:, agent]
    k = 15  # smooth over ~0.75 s
    sm = np.stack([np.convolve(np.pad(pos[:, j], (k, k), mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid") for j in (0, 1)], -1)
    yaw = np.unwrap(data["yaw"][:, agent])
    yaw = np.convolve(np.pad(yaw, (k, k), mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")
    camxy = sm - back * np.stack([np.cos(yaw), np.sin(yaw)], -1)
    x0, y0, x1, y1 = data["bounds"]
    camxy = np.clip(camxy, [x0 + 0.15, y0 + 0.15], [x1 - 0.15, y1 - 0.15])
    frames = np.arange(len(pos), dtype=np.float32) + start
    co.animation_data_create()
    act = bpy.data.actions.new("cam_follow_motion")
    co.animation_data.action = act
    _fcurve(act, "location", 0, frames, camxy[:, 0])
    _fcurve(act, "location", 1, frames, camxy[:, 1])
    _fcurve(act, "location", 2, frames, np.full(len(pos), height))
    # a camera above the walls can pass through a tree canopy (black frames): hide those canopies from camera rays
    # only (they still cast shadows)
    cam_pts = np.c_[camxy, np.full(len(camxy), height)]
    for o in bpy.data.objects:
        if o.type != "MESH" or "canopy" not in o.name:
            continue
        bb = np.array([o.matrix_world @ Vector(c) for c in o.bound_box])
        lo, hi = bb.min(0) - 0.4, bb.max(0) + 0.4
        if np.any(np.all((cam_pts >= lo) & (cam_pts <= hi), axis=1)):
            o.visible_camera = False
    tr = co.constraints.new("TRACK_TO")
    tr.target = target
    if subtarget:
        tr.subtarget = subtarget
    tr.track_axis, tr.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
    return co


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout", required=True)
    ap.add_argument("--out")
    ap.add_argument("--room", help="scene .blend (default: assets/room.blend, or assets/world.blend for world rollouts)")
    ap.add_argument("--room-scan", help="optional .glb/.gltf/.obj scan of the real room to render instead of the procedural shell")
    ap.add_argument("--camera", choices=["corner", "top", "follow", "aerial", "cutaway", "street", "garden", "house", "kitchen"],
                    help="default: corner (room) / cutaway (world). World only: house = roof-off view from the east over "
                         "the kitchen into the living room; kitchen = high corner camera inside the kitchen, facing the door")
    ap.add_argument("--engine", choices=["eevee", "cycles"], help="default: cycles for rocketbox, eevee for mannequin")
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu", help="Cycles device (default: gpu)")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--frames", type=int, help="max frames to render")
    ap.add_argument("--still", type=int, help="render only this frame to PNG")
    ap.add_argument("--png-dir", help="render the frames as PNGs into this folder instead of a video, skipping frames "
                                      "already there (resumable; e.g. for long 4K renders)")
    ap.add_argument("--range", type=int, nargs=2, metavar=("FIRST", "LAST"),
                    help="with --png-dir: render only frames FIRST..LAST (1-based), e.g. to split a clip across GPUs")
    ap.add_argument("--tile", type=int, default=0, help="Cycles tile size in pixels (e.g. 1024 for 4K on a 6 GB GPU); "
                                                       "also denoises on the CPU to keep GPU memory down")
    ap.add_argument("--no-goals", action="store_true")
    ap.add_argument("--humans", choices=["rocketbox", "mannequin"])
    ap.add_argument("--realism", choices=["auto", "photo", "procedural"], default="auto",
                    help="scene to render: the photo-asset build (assets/photoreal) when it exists, or the procedural one")
    ap.add_argument("--avatars", nargs="*", help="Rocketbox avatar names (default: all downloaded, in order)")
    ap.add_argument("--follow", type=int, default=0, help="agent index for --camera follow (default 0)")
    a = ap.parse_args(C.script_args())
    data = {}
    with np.load(a.rollout, allow_pickle=True) as npz:
        for k in npz.files:
            try:
                data[k] = npz[k]
            except (ImportError, ValueError):  # pickled event lists from a newer numpy; not needed for rendering
                pass
    world = str(data.get("kind", "room")) == "world"
    a.camera = a.camera or ("cutaway" if world else "corner")
    if not world and a.camera in ("aerial", "cutaway", "street", "garden", "house", "kitchen"):
        raise SystemExit(f"--camera {a.camera} needs a world rollout (evaluate.py on a configs/world.json checkpoint)")
    out = a.out or os.path.splitext(a.rollout)[0] + f"_{a.camera}.mp4"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=a.room or C.scene_blend("world" if world else "room", a.realism))
    scene = bpy.context.scene
    if "bounds" not in data:
        floor = bpy.data.objects["floor"]
        data["bounds"] = (0.0, 0.0, floor.dimensions.x, floor.dimensions.y)
    T, N = data["pos"].shape[:2]
    T = min(T, a.frames) if a.frames else T

    if a.room_scan:
        for name in ("room_shell", "furniture"):
            bpy.data.collections[name].hide_render = True
        scan = C.get_collection("room_scan")
        before = set(bpy.data.objects)
        ext = os.path.splitext(a.room_scan)[1].lower()
        if ext in (".glb", ".gltf"):
            bpy.ops.import_scene.gltf(filepath=a.room_scan)
        elif ext == ".obj":
            bpy.ops.wm.obj_import(filepath=a.room_scan, up_axis="Z", forward_axis="Y")
        for o in set(bpy.data.objects) - before:
            C._move_to(o, scan)

    import rocketbox as RBX
    kind = a.humans or ("rocketbox" if RBX.available_avatars() else "mannequin")
    humans = C.get_collection("humans")
    body = [str(b) for b in data["body"]] if "body" in data else ["human"] * N
    people = [i for i in range(N) if body[i] == "human"]
    rigs, follow_bone = [None] * N, ["spine"] * N
    if kind == "rocketbox":
        cast = a.avatars or RBX.available_avatars()
        if not cast and people:
            raise SystemExit("no Rocketbox avatars: run python scripts/fetch_rocketbox.py")
        for k, i in enumerate(people):
            ao = RBX.import_avatar(cast[k % len(cast)], humans, f"human{i}")
            root = C.empty(f"human{i}_root", collection=humans)
            RBX.animate(ao, root, data["pos"][:T, i], data["yaw"][:T, i], float(data["dt"]))
            rigs[i], follow_bone[i] = ao, "Bip01 Spine2"
    else:
        for i in people:
            ao = make_human(f"human{i}", outfit=i, collection=humans)
            bake_motion(ao, data["pos"][:T, i], data["yaw"][:T, i], data["joints"][:T, i])
            rigs[i] = ao
    bots = [i for i in range(N) if body[i] != "human"]
    if bots:
        import robots as RB
        missing = sorted({body[i] for i in bots} - set(RB.available()))
        if missing:
            raise SystemExit(f"robot models missing for {missing}: run python scripts/fetch_robots.py")
        rcol = C.get_collection("robots")
        for i in bots:
            rb = RB.import_robot(body[i], f"robot{i}", rcol)
            if "robot_base" in data and data["robot_base"].shape[1] > i and not np.isnan(data["robot_base"][0, i, 0]):
                nj = int(data["robot_nq"][i])
                RB.animate_robot(rb, base=data["robot_base"][:T, i], qpos=data["robot_qpos"][:T, i, :nj],
                                 joint_names=[str(n) for n in data["robot_joints"][i][:nj]])
            else:
                RB.animate_robot(rb, pos=data["pos"][:T, i], yaw=data["yaw"][:T, i], dt=float(data["dt"]))
            rigs[i] = rb["root"]
            follow_bone[i] = None
        print(f"[render] robots: {[body[i] for i in bots]}")
    N_people = len(people)
    print(f"[render] humans: {kind} x {N_people}")
    a.engine = a.engine or ("cycles" if kind == "rocketbox" else "eevee")
    if "car_pos" in data:
        from cars import animate_car, build_car
        cars = C.get_collection("cars")
        cols = data["car_colors"]
        for i in range(data["car_pos"].shape[1]):
            root, wheels, r = build_car(f"car{i}", tuple(cols[(i * 3) % len(cols)]), tuple(data["car_size"]), cars)
            animate_car(root, wheels, r, data["car_pos"][:T, i], data["car_yaw"][:T, i])
        print(f"[render] cars: {data['car_pos'].shape[1]}")
    if not a.no_goals:
        goal_markers({k: (v[:T] if k == "goal" else v) for k, v in data.items()}, C.get_collection("goals"), 1)

    res_x, res_y = (int(v) for v in a.res.lower().split("x"))
    scene.render.resolution_x, scene.render.resolution_y = res_x, res_y
    def open_roof():
        for o in bpy.data.objects:  # the living room's, and any annex's (kitchen_ceiling, ...)
            if o.name.split(".")[0].endswith(("ceiling", "ceiling_fixture")):
                o.hide_render = True
        if "roof" in bpy.data.collections:
            bpy.data.collections["roof"].hide_render = True

    if a.camera == "corner":
        scene.camera = bpy.data.objects["cam_corner"]
    elif a.camera == "top":
        cam = bpy.data.objects["cam_world_top" if world else "cam_top"]
        x0, y0, x1, y1 = data["bounds"]
        cam.data.ortho_scale = max(x1 - x0, (y1 - y0) * res_x / res_y) * 1.04
        open_roof()
        scene.camera = cam
    elif a.camera == "follow":
        f = a.follow
        if world:  # third-person from above the walls, roof off
            open_roof()
            scene.camera = follow_camera(scene, data, 1, rigs[f], follow_bone[f], back=3.2, height=4.2, agent=f)
        else:
            scene.camera = follow_camera(scene, data, 1, rigs[f], follow_bone[f], agent=f)
    elif a.camera in ("house", "kitchen"):
        # house: elevated from the east, roof off, over the kitchen into the living room through the door.
        # kitchen: a corner camera just under the kitchen ceiling, looking at the door to the living room.
        if a.camera == "house":
            open_roof()
        loc, target, lens = (((13.0, 0.5, 10.5), (4.6, 2.5, 0.3), 20) if a.camera == "house"
                             else ((8.6, 0.75, 2.45), (5.6, 3.4, 0.7), 13))
        cd = bpy.data.cameras.new(f"cam_{a.camera}_view")
        cd.lens, cd.clip_end = lens, 200
        cam = bpy.data.objects.new(f"cam_{a.camera}_view", cd)
        scene.collection.objects.link(cam)
        cam.location = loc
        C.look_at(cam, target)
        scene.camera = cam
    else:
        if a.camera == "cutaway":
            open_roof()
        scene.camera = bpy.data.objects[f"cam_{a.camera}"]

    fps = int(round(1.0 / float(data["dt"])))
    scene.render.fps = fps
    scene.frame_start, scene.frame_end = 1, T
    scene.view_settings.view_transform = "AgX"
    if a.engine == "cycles":
        setup_gpu_cycles(scene, a.samples, a.device)
        if a.tile:
            scene.cycles.use_auto_tile = True
            scene.cycles.tile_size = a.tile
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
            scene.cycles.denoising_use_gpu = False
    else:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
        scene.eevee.taa_render_samples = a.samples
        scene.eevee.use_shadows = True
        scene.eevee.use_raytracing = True

    blend_path = os.path.splitext(out)[0] + ".blend"
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print(f"[render] scene with {N} humans x {T} frames saved -> {blend_path}")
    if a.still is not None:
        scene.frame_set(a.still)
        scene.render.filepath = os.path.splitext(out)[0] + f"_f{a.still}.png"
        bpy.ops.render.render(write_still=True)
        print(f"[render] still -> {scene.render.filepath}")
        return
    if a.png_dir:
        os.makedirs(a.png_dir, exist_ok=True)
        scene.render.image_settings.file_format = "PNG"
        first, last = a.range or (scene.frame_start, scene.frame_end)
        for f in range(max(first, scene.frame_start), min(last, scene.frame_end) + 1):
            path = os.path.join(a.png_dir, f"{f:06d}.png")
            if os.path.exists(path):
                continue
            scene.frame_set(f)
            scene.render.filepath = path + ".tmp.png"
            bpy.ops.render.render(write_still=True)
            os.replace(path + ".tmp.png", path)  # only finished frames get the final name
        print(f"[render] frames {first}..{last} -> {a.png_dir}")
        return
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.filepath = out
    bpy.ops.render.render(animation=True)
    print(f"[render] video -> {out} ({T} frames @ {fps} fps)")


if __name__ == "__main__":
    main()
