"""Export a scene to USD for Isaac Sim (or any USD tool): the photo-real visuals from Blender plus a physics layer.

    tools/blender/blender -b -P scripts/export_usd.py -- --scene world --out export/world_usd
    tools/blender/blender -b -P scripts/export_usd.py -- --blend renders/rollout_follow.blend --spec configs/world.json \
        --out export/rollout_usd --animation          # an animated scene saved by blender/render_rollout.py

Writes
    <out>/visual.usdc    every visible mesh, material (UsdPreviewSurface) and texture; with --animation, the
                         people, robots and cars as time-sampled transforms
    <out>/colliders.usda the spec's colliders as invisible boxes (UsdPhysics.CollisionAPI) and a ground plane, a
                         PhysicsScene with gravity; the same colliders the torch env and MuJoCo use
    <out>/scene.usda     the stage to open: sublayers both, z-up, metres, defaultPrim /World

Robots: Isaac Sim imports them natively from their URDF / MJCF (paths in <out>/robots.json, from configs/robots.json);
place them on the stage at the rollout's positions, or use scripts/export_mjcf.py for MuJoCo-based stacks.
"""
import argparse
import json
import math
import os
import sys

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "blender"))
import common as C  # noqa: E402


def colliders_layer(path, layout):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    UsdGeom.Scope.Define(stage, "/World/Colliders")
    x0, y0, x1, y1 = layout["bounds"]
    ground = UsdGeom.Cube.Define(stage, "/World/Colliders/ground")
    ground.CreateSizeAttr(1.0)
    xf = UsdGeom.XformCommonAPI(ground)
    xf.SetTranslate(Gf.Vec3d((x0 + x1) / 2, (y0 + y1) / 2, -0.05))
    xf.SetScale(Gf.Vec3f(x1 - x0 + 2, y1 - y0 + 2, 0.1))
    ground.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    for c in layout["colliders"]:
        name = Sdf.Path.MakeValidIdentifier(c["name"]) if hasattr(Sdf.Path, "MakeValidIdentifier") else \
            "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in c["name"])
        h = float(c.get("height", 1.0))
        cube = UsdGeom.Cube.Define(stage, f"/World/Colliders/{name}")
        cube.CreateSizeAttr(1.0)  # unit cube, scaled to the box
        xf = UsdGeom.XformCommonAPI(cube)
        xf.SetTranslate(Gf.Vec3d(c["cx"], c["cy"], h / 2))
        xf.SetRotate(Gf.Vec3f(0, 0, math.degrees(c["theta"])))
        xf.SetScale(Gf.Vec3f(2 * c["hx"], 2 * c["hy"], h))
        cube.CreatePurposeAttr(UsdGeom.Tokens.guide)  # physics only; the visuals are in visual.usdc
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    stage.GetRootLayer().Save()
    return len(layout["colliders"])


def root_layer(path, sublayers, start=None, end=None, fps=None):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.CreateNew(path)
    stage.GetRootLayer().subLayerPaths = sublayers
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    if start is not None:
        stage.SetStartTimeCode(start)
        stage.SetEndTimeCode(end)
        stage.SetTimeCodesPerSecond(fps)
    stage.GetRootLayer().Save()


def main():
    from worldsim import room_spec, world_spec
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=["room", "kitchen", "world"], default="world")
    ap.add_argument("--blend", help="a .blend to export instead of the scene build (e.g. an animated rollout scene)")
    ap.add_argument("--spec", help="spec for the colliders (default: configs/<scene>.json)")
    ap.add_argument("--realism", choices=["auto", "photo", "procedural"], default="auto")
    ap.add_argument("--animation", action="store_true", help="export the animation (people, robots, cars)")
    ap.add_argument("--no-textures", action="store_true", help="materials without image textures (smaller)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(C.script_args())
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=a.blend or C.scene_blend(a.scene, a.realism))
    for name in ("roof", "model_library", "robot_library"):  # cut-away roofs stay; hidden libraries are skipped
        col = bpy.data.collections.get(name)
        if col is not None and name != "roof":
            col.hide_render = col.hide_viewport = True
    sc = bpy.context.scene
    bpy.ops.wm.usd_export(filepath=os.path.join(out, "visual.usdc"), export_animation=a.animation,
                          export_materials=True, generate_preview_surface=True, export_textures=not a.no_textures,
                          relative_paths=True, visible_objects_only=True, root_prim_path="/World",
                          export_cameras=False, export_lights=True, evaluation_mode="RENDER", convert_world_material=True)
    spec = a.spec or os.path.join(ROOT, "configs", f"{a.scene}.json")
    L = world_spec.layout(world_spec.load_world(spec)) if world_spec.is_world(spec) else \
        room_spec.layout(room_spec.load_spec(spec))
    n = colliders_layer(os.path.join(out, "colliders.usda"), L)
    if a.animation:
        root_layer(os.path.join(out, "scene.usda"), ["./colliders.usda", "./visual.usdc"], sc.frame_start, sc.frame_end,
                   sc.render.fps)
    else:
        root_layer(os.path.join(out, "scene.usda"), ["./colliders.usda", "./visual.usdc"])
    with open(os.path.join(ROOT, "configs", "robots.json")) as f:
        reg = json.load(f)["robots"]
    robots = {rid: dict(model=r["model"], approximation=r["approximation"],
                        mjcf=os.path.join(ROOT, "assets", "robots", rid, r["mjcf"]["visual"]),
                        urdf=next((os.path.join(ROOT, "assets", "robots", rid, p) for p in
                                   ("resources/robots/g1_description/g1_29dof_with_hand.urdf",
                                    "resources/robots/h1/urdf/h1.urdf")
                                   if os.path.exists(os.path.join(ROOT, "assets", "robots", rid, p))), None))
              for rid, r in reg.items()}
    with open(os.path.join(out, "robots.json"), "w") as f:
        json.dump(robots, f, indent=1)
    print(f"[usd] {out}/scene.usda: visuals + {n} colliders" + (f", frames {sc.frame_start}-{sc.frame_end}" if a.animation else ""))


if __name__ == "__main__":
    main()
