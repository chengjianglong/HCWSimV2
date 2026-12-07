"""Studio render of every robot side by side (README art).

    tools/blender/blender -b -P blender/robot_lineup.py -- out.png [--device cpu|gpu] [--samples 64]
"""
import math
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import render_rollout as RR  # noqa: E402
import robots as R  # noqa: E402

args = C.script_args()
out = args[0]
device = args[args.index("--device") + 1] if "--device" in args else "cpu"
samples = int(args[args.index("--samples") + 1]) if "--samples" in args else 64
C.clear_scene()
ids = ["unitree_g1", "unitree_h1", "agibot_x1", "figure02_approx", "optimus_approx"]
rs = R.lineup(ids, 1.05)
for r in rs:  # a slight turn towards the camera reads better than a flat front view
    r["root"].rotation_euler = (0, 0, -math.pi / 2 + 0.35)
bpy.ops.mesh.primitive_plane_add(size=60); fl=bpy.context.object
fl.data.materials.append(C.material("fl",(0.72,0.72,0.7),0.6))
# curved studio backdrop
bpy.ops.mesh.primitive_cylinder_add(radius=8, depth=40, location=(0, 8.5, 8), rotation=(0, math.pi/2, 0), vertices=96)
bd=bpy.context.object; bd.data.materials.append(C.material("bd",(0.72,0.72,0.7),0.7))
bpy.ops.object.light_add(type="AREA", location=(-2.5,-4,4)); k=bpy.context.object; k.data.energy=900; k.data.size=4; k.rotation_euler=(math.radians(50),0,math.radians(-30))
bpy.ops.object.light_add(type="AREA", location=(3,-3,2.5)); f=bpy.context.object; f.data.energy=300; f.data.size=5; f.rotation_euler=(math.radians(60),0,math.radians(40))
bpy.ops.object.light_add(type="AREA", location=(0,2,4)); b=bpy.context.object; b.data.energy=400; b.data.size=6; b.rotation_euler=(math.radians(-40),0,0)
w=bpy.data.worlds.new("w"); bpy.context.scene.world=w; w.use_nodes=True; w.node_tree.nodes["Background"].inputs[1].default_value=0.3
cam=bpy.data.objects.new("cam",bpy.data.cameras.new("cam")); bpy.context.scene.collection.objects.link(cam)
cam.location=(0,-7.2,1.15); cam.rotation_euler=(math.radians(87),0,0); cam.data.lens=42
sc=bpy.context.scene; sc.camera=cam
RR.setup_gpu_cycles(sc, samples, device)
sc.render.resolution_x=1720; sc.render.resolution_y=760
sc.view_settings.view_transform="AgX"
sc.render.filepath = out
bpy.ops.render.render(write_still=True)
