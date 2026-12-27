# HCWSim-V2: Digital Humans Learn to Live in a Photo-Realistic 3D World

<p align="center">
  <img src="docs/media/world_cutaway.gif" width="760"
       alt="Six photo-realistic digital humans and four humanoid robots moving through a cut-away house with a kitchen, its garden and a street with traffic">
  <br>
  <sub>Six people and four humanoid robots, all steered by one learned policy, share a house with a kitchen, a garden
  and a street with eight cars. They go through the doors and the garden gate and cross at the zebra crossing, and
  the cars brake for them. The robots (white and grey) walk under MuJoCo physics, upper body upright and arms swinging
  like a person's. The view then moves in on the
  kitchen, where people come through the open door from the living room. Roof cut away; photo-real scene (scanned
  materials, real trees and grass, HDRI sky) path-traced in Blender Cycles.
  Full videos: <a href="docs/media/world_cutaway.mp4">whole lot</a> · <a href="docs/media/world_house.mp4">house and kitchen</a></sub>
</p>

<p align="center">
  <a href="docs/media/demo.mp4"><img src="docs/media/demo_thumb.jpg" width="560"
     alt="Project demo video: the top-down map of the house, garden, front yard and street"></a>
  <br><b>▶ <a href="docs/media/demo.mp4">Watch the 3-minute narrated project demo</a></b>
  (the world and its kitchen, the robots, the training loop, the results and the egocentric camera data, with captions
  and a voice-over spoken by <a href="https://huggingface.co/hexgrad/Kokoro-82M">Kokoro</a>).
  It is the 4K cut from <code>scripts/make_demo_4k.sh</code> scaled to 720p; see <a href="#demos">Demos</a>.</p>

Digital humans and humanoid robots share a 3D world built in Blender: a furnished house with a kitchen joined to
the living room by an open door, its back garden, the front yard, and a street with moving cars, a zebra crossing
and a bus stop.

- **People.** Their walking policies are trained in PyTorch with PPO across two GPUs. A *recursive
  self-improvement* loop improves them generation by generation: population-based training, self-play against
  elite past policies, distillation of the best policies into new students, and an automatic curriculum. The
  learned trajectories go back into Blender, where photo-realistic Microsoft Rocketbox avatars walk them with
  motion-captured gaits.
- **[Humanoid robots](#humanoid-robots).** Unitree G1 and H1, AgiBot X1, and stand-ins for Figure 02 and Tesla
  Optimus join the same world. One policy steers people and robots alike, and each robot walks on its own walker
  under MuJoCo physics. The scenes export to MuJoCo and Isaac Sim.
- **[Egocentric data](#egocentric-kitchen-data-for-vla-training).** The same kitchen produces first-person,
  multi-camera data of a woman, or a robot, chopping an apple, for training vision-language-action (VLA) models.

Results are rendered as videos or saved as `.blend` and `.bvh` files.

**Contents:** [Demos](#demos) · [Overview](#overview) · [Quick start](#quick-start) · [The world](#the-world-configsworldjson) ·
[How it works](#how-it-works) · [Training results](#training-results) · [Humanoid robots](#humanoid-robots) ·
[Egocentric kitchen data](#egocentric-kitchen-data-for-vla-training) · [Photo-realism and sim-to-real](#photo-realism-and-sim-to-real) ·
[Make it your place](#make-it-your-place) · [Layout](#layout) · [Notes](#notes)

## Demos
All clips are rollouts from trained checkpoints (no scripted paths): every person and robot picks its own next goal,
plans a route and walks it. The people's motion-captured gait is time-scaled to the learned speed; the robots replay
the leg and base motion their walkers produced in MuJoCo, with the upper body carried as people carry it (chest
vertical, arms swinging opposite the legs, head steady; see [Physics](#physics-robots-walking-in-mujoco)).
Click a title for the full-length MP4.
The world clips are one 25 s rollout of `runs/world_robots_fwd/best.pt` seen from six cameras: 6 people, 8 cars and
4 robots (an AgiBot X1, a Unitree H1 and the Figure 02 and Optimus stand-ins). Robots only walk forwards. No robot
fell, and a robot touched a person in 18 of 500 steps.
The [project demo](docs/media/demo.mp4) (about 3 min, captioned and narrated) strings these clips together with the top-down map,
the self-improvement loop, the training results, two multi-view egocentric chopping episodes and a robot doing the same task.

| [**Living room and kitchen**](docs/media/world_house.mp4) | [**Inside the kitchen**](docs/media/world_kitchen_inside.mp4) |
|:---:|:---:|
| <img src="docs/media/world_house.gif" width="400" alt="Roof-off view from the east: people walk from the living room through the open door into the kitchen"> | <img src="docs/media/world_kitchen_inside.gif" width="400" alt="Corner camera inside the kitchen: people come in through the door from the living room, where a robot walks past"> |
| The kitchen is built onto the house; people walk through the open door to the fridge, the stove, the counter and the island. | A corner camera under the kitchen ceiling, facing the door to the living room, where a robot passes. The same kitchen is the set for the egocentric data. |
| [**Street crossing**](docs/media/world_street.mp4) | [**Back garden**](docs/media/world_garden.mp4) |
| <img src="docs/media/world_street.gif" width="400" alt="Street view from the bus stop: people on the far sidewalk by the zebra crossing, a yellow car passing and a white humanoid robot on the near sidewalk"> | <img src="docs/media/world_garden.gif" width="400" alt="People walking between the patio and the beds in the back garden while a white humanoid robot walks past the raised beds toward the house"> |
| From the bus stop: people on the far sidewalk by the zebra crossing, cars following each other and stopping for people in their lane (IDM car-following with pedestrian yielding), and the Optimus stand-in coming in from the street side toward the front path. | Patio, vegetable and flower beds, bench and shed. The Figure 02 stand-in walks from the back of the garden past the beds toward the house, among the people. The side gate links the garden to the street. |
| [**Aerial view**](docs/media/world_aerial.mp4) | [**Room mode** (Cycles)](docs/media/room_corner.mp4) |
| <img src="docs/media/world_aerial.gif" width="400" alt="Aerial view of the whole lot and street with traffic, people and robots"> | <img src="docs/media/room.gif" width="400" alt="Three Rocketbox avatars walking between furniture in the living room"> |
| The whole lot: the house and its kitchen, fenced garden, front yard, sidewalks, two-lane street and bus stop. | The original living-room task (people only) with photo-realistic Microsoft Rocketbox avatars, path-traced in Cycles. |
| [**Robots up close**](docs/media/robots_world.mp4) | [**A robot chops the apple**](docs/media/robots_kitchen.mp4) |
| <img src="docs/media/robots_world.gif" width="400" alt="Follow camera on a white humanoid robot walking up the front path behind another robot, with a person following, then into the living room, where more robots and people are"> | <img src="docs/media/robots_kitchen.gif" width="400" alt="Unitree G1 chopping an apple, head camera and scene camera"> |
| A follow camera on the Optimus stand-in, walking in MuJoCo: up the front path behind the AgiBot X1, with a person following, and through the front door into the living room, where the Figure 02 stand-in and people are. See [Humanoid robots](#humanoid-robots). | The kitchen task done by a Unitree G1, from its head camera and a scene camera; arms by MuJoCo IK. |

<p align="center">
  <img src="docs/media/world_top.jpg" width="760" alt="Top-down orthographic map of the world">
  <br><sub>Top-down map (<code>--camera top</code>): the house is cut open (living room on the left, kitchen on the right), the garden is to the north and the street to the south.</sub>
</p>

Re-create all of these, including the demo video, from your own checkpoints with `scripts/make_demo_media.sh`
(and the robot media with `scripts/make_robot_media.sh`).
By default the world rollout has 6 people and 4 robots under physics (`ROBOTS=0` for people only), and renders that
already exist in `renders/demo` are skipped. It renders the photo-real scenes with Cycles, in about 2 h on the two
GPUs; `DEVICE=cpu scripts/make_demo_media.sh` renders on the CPU instead
(about 5 h on a 20-thread Xeon, ~8 GB RAM), e.g. while the GPUs are busy training. To re-cut only the video from existing renders, run `scripts/make_demo_video.py`.

**Narrated 4K demo.** `scripts/make_demo_4k.sh` re-renders the same rollouts at 3840×2160 and cuts a ~3 min video
with a voice-over (`renders/demo4k/demo_4k.mp4`, 400 MB: too large for git, so publish it as a release asset or on a
video site). Its 720p copy is `docs/media/demo.mp4`:
- the voice-over is spoken from `scripts/demo_narration.json` by `scripts/make_narration.py` with
  [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0, in its own venv `tools/tts_venv`; setup in the
  script's docstring). Each segment lasts as long as its line, and the frames rendered follow from that;
- only the frames the video shows are rendered, into resumable PNG folders (`render_rollout.py --png-dir --range`),
  in 1024 px tiles with CPU denoising (`--tile 1024`) so 4K fits a 6 GB GPU. A render that crashes is retried;
- `make_demo_video.py --scale 3 --narration DIR` lays out the titles, captions and charts at 4K and adds the voice.

About 55 s a frame on the two RTX A2000s, ~1.5 days in all.

## Overview
There are two modes, each with its own spec and training config:

| Mode | Spec | Training config | What the humans do |
|---|---|---|---|
| **World** | `configs/world.json` (includes `room.json`) | `configs/world.yaml` | Move between rooms, garden, yard and street: through doors and the garden gate, across the road at the crossing, around traffic |
| **Room** | `configs/room.json` | `configs/default.yaml` | Walk between furniture inside the living room only |

World mode can also include humanoid robots (`configs/world_robots.yaml`, `configs/world_robots_ft.yaml`,
`configs/world_robots_fwd.yaml`); see
[Humanoid robots](#humanoid-robots). A third pipeline, the **egocentric kitchen** (`configs/kitchen.json`), produces multi-view first-person manipulation
data for VLA training rather than walking policies; see [Egocentric kitchen data](#egocentric-kitchen-data-for-vla-training).

```
configs/room.json ──┬──────────────────► blender/build_room.py ──► assets/room.blend   (visuals, room mode)
                    │
configs/world.json ─┼──────────────────► blender/build_world.py ─► assets/world.blend  (visuals, world mode)
                    │
                    └► worldsim/room_spec.py + world_spec.py ──► worldsim/env.py  (GPU physics, same colliders;
                                                                   nav.py routes, traffic.py cars)
                                                                         │
train.py: PBT coordinator ── worker cuda:0 ──┐                           ▼
                         └── worker cuda:1 ──┴─► PPO + self-play + distillation ─► runs/<id>/best.pt
                                                                                        │
evaluate.py ─► renders/*.npz (humans + cars, + .bvh) ─► blender/render_rollout.py ─► .mp4 + animated .blend
```

## Quick start
```bash
./scripts/install_blender.sh                              # portable Blender 4.2 LTS -> tools/blender
python3 scripts/fetch_rocketbox.py                         # photo-realistic avatars + mocap (~540 MB, MIT)
python3 scripts/fetch_assets.py                            # photo-scanned textures, models, HDRI skies (~1.8 GB, CC0)
.venv/bin/python scripts/fetch_robots.py                   # humanoid robot models (~140 MB, optional)
tools/blender/blender -b -P blender/build_kitchen.py       # ego kitchen (optional)
tools/blender/blender -b -P blender/build_world.py         # house + garden + street (+ world_layout.json)
tools/blender/blender -b -P blender/build_room.py          # living room (+ room_layout.json)
tools/blender/blender -b -P blender/build_human.py         # assets/human.blend (simple mannequin rig, optional)

.venv/bin/python -m pytest -q tests                       # 61 tests (room + world + ego + realism + robots)

# World: house + garden + street with traffic
.venv/bin/python train.py --config configs/world.yaml --smoke --generations 2   # ~1 min check on both GPUs
.venv/bin/python train.py --config configs/world.yaml --name world              # full run (~5 min/generation)
.venv/bin/tensorboard --logdir runs/world/tb                                    # per member, best, curriculum
.venv/bin/python train.py --resume runs/world --generations 120                 # continue later
.venv/bin/python evaluate.py --ckpt runs/world/best.pt --agents 4 --cars 6 --out renders/world.npz
tools/blender/blender -b -P blender/render_rollout.py -- --rollout renders/world.npz --camera cutaway

# Room only
.venv/bin/python train.py --name main                                           # configs/default.yaml
.venv/bin/python evaluate.py --ckpt runs/main/best.pt --agents 4 --out renders/rollout.npz --bvh
tools/blender/blender -b -P blender/render_rollout.py -- --rollout renders/rollout.npz --camera corner
```
With the downloaded assets the builders write photo-real scenes to `assets/photoreal/` (not in git), and the
renderers use them automatically. Without them, or with `--realism procedural`, they write the procedural scenes
that ship in `assets/` (see [Photo-realism and sim-to-real](#photo-realism-and-sim-to-real)).

`evaluate.py` prints a benchmark, then writes a rollout. It uses the spec and traffic level the checkpoint
was trained with unless you pass `--spec`, `--agents` or `--cars`.

**Render options**:
- `--camera`:
  - World: `cutaway` (default; roof off, house + garden + street), `aerial`, `street`, `garden`, `top`, `follow`,
    `house` (roof off, from the east over the kitchen into the living room), `kitchen` (a corner camera inside the kitchen).
  - Room: `corner` (default), `top`, `follow`.
- `--engine cycles|eevee`: Cycles is the default for Rocketbox humans; EEVEE is a fast preview (procedural scenes;
  the photo-real world needs more than a 6 GB GPU in EEVEE).
- `--device gpu|cpu`: where Cycles renders (CPU fits the photo-real world in ~8 GB RAM when the GPUs are busy).
- `--res 1920x1080`, `--samples 32`, `--frames 300`, `--still 120` (one PNG frame).
- `--humans rocketbox|mannequin` and `--avatars Female_Adult_01 Male_Adult_05 ...`: Rocketbox is used if it has been downloaded.
- `--realism auto|photo|procedural`: which scene build to render (default: the photo-real one when it exists).

Each render also saves an animated `.blend` next to the video, so you can open it in Blender and scrub the timeline.

## The world (`configs/world.json`)
The world wraps the room in its surroundings. Coordinates continue from the room's: the origin
is the living room's inside south-west corner, the street is to the south (−y), and the garden is to the north (+y).

<p align="center">
  <img src="docs/media/world_kitchen.jpg" width="640" alt="The house with its roof off: the kitchen in front, the living room behind it, and people on the garden patio">
  <br><sub>The house with its roof off during a rollout. The kitchen is in front, the open door in its west wall
  leads into the living room, and people are out on the garden patio.</sub>
</p>

- **House**: the room's walls become solid colliders. The **front door** (south) and the **patio door**
  (north) are the only ways through, and both are drawn swung open, with their leaves as colliders.
  Outside, the house has siding, a gable roof, and a porch canopy with a light.
- **Kitchen** (`configs/kitchen.json`, the same one the egocentric data uses): built onto the east side of the
  house, with its own lower roof. An **open door** in the shared wall joins it to the living room. The fridge,
  the stove, the chopping counter and the island are goals, so people walk between the two rooms.
- **Back garden**: patio with table and umbrella, barbecue, vegetable and flower beds, two trees, a bench
  and a shed, all fenced. A **garden gate** with an arbour on the west side leads round to the front.
  The kitchen fills the east side of the house, and the bins stand in front of it.
- **Front**: path, porch step, shrubs, mailbox, a tree, and the sidewalk with street lamps.
- **Street**: two 3.5 m lanes with centre and edge markings, a zebra crossing in front of the house with
  tactile paving, and the far sidewalk with a **bus stop**. Neighbouring houses and street trees form the backdrop.
- **Cars** (`worldsim/traffic.py`):
  - They drive both lanes at 6–12 m/s, looping round off-screen. They follow each other using the
    Intelligent Driver Model and brake for people in or next to their lane ahead.
  - Braking is capped at 8 m/s², and a quarter of drivers are *distracted*: they only notice people
    within 7 m. Stepping out in front of a car is genuinely dangerous.
- **Goals**: 29 named places across the house, kitchen, garden, yard and street (sofa, bookshelf, fridge, back door, patio table,
  garden bench, shed, bins, mailbox, bus stop, ...), or random reachable spots off the road.

**What the humans get in the world:**
- **Routes** (`worldsim/nav.py`):
  - **Route distances:** the world is divided into 0.25 m cells. The shortest walkable path between every
    pair of cells is computed on the GPU at start-up (wavefront relaxation, ~3 s, ~130 MB).
  - **Crossing preference:** road cells outside the crossing count as 4× longer, so routes use the zebra
    crossing unless the detour is long.
  - **Reward:** progress is measured along the *route*. Going from the sofa to the bus stop (23 m by route,
    17 m in a straight line) starts by walking away from it, towards the front door.
  - **Observation:** each human sees a waypoint about 1 m ahead on the route.
- **Traffic awareness**: cars appear in the lidar, and the 2 nearest cars' relative position and velocity
  are part of the observation, along with flags for being indoors, on the road, or on the crossing.
- **Penalties**:
  - Being hit by a car costs −10 per step in the reward and −300 × car-hit rate in the PBT fitness.
  - Walking on the road outside the crossing (jaywalking) costs −0.05 per step.

## How it works
**Environment (`worldsim/env.py`)**: B worlds × N humans are simulated together as tensors on the GPU.
- **Bodies:** each human is a 0.25 m disc with unicycle dynamics (acceleration and turn-rate control, max 1.5 m/s).
- **Collisions:** contacts with rotated boxes (walls, furniture, fences, garden objects), other humans
  and cars are resolved every step. Cars are tested over their swept path, so a fast car can't pass through anyone.
- **Observations**:
  - Room: 43 numbers (16-ray 360° lidar, the goal in the body frame, own velocity, pose, and the 3 nearest humans).
  - World: 59 numbers, adding the route waypoint and distance, the indoor/road/crossing flags, and the 2 nearest cars.
- **Reward:** pays for progress and arrivals, and penalises bumps, personal-space intrusion (< 0.8 m),
  jerky control, and in the world, car hits and jaywalking.

**Policy and learning (`policy.py`, `ppo.py`)**:
- **Policy:** an actor-critic MLP with observation normalisation built in.
- **PPO:** with GAE; every human a member controls shares its policy.
- **Self-play:** in half of the worlds, the other humans are a *frozen opponent* (`selfplay.py`),
  drawn from the elite archive or the current population.

**Recursive self-improvement (`train.py`, `pbt.py`, `distill.py`)**: each generation:
1. Each of the 8 members trains with PPO (4 per GPU, one worker process per GPU).
2. Each member is scored on a fixed-seed benchmark:
   `score = goals/min × success − 80 × collision rate − 300 × car-hit rate`.
3. Exploit/explore: the bottom 25% copy the top 25%'s weights and mutate lr, entropy, clip,
   γ and λ. Sometimes the network width changes too, and the parent is then distilled into the new size.
4. The best policies enter an elite archive, where they become self-play opponents and teachers.
5. Every 5 generations, the worst member is reborn as a student distilled from the top-3
   elites (DAgger-style), and then keeps improving with RL.
6. Curriculum: once the best member clears the threshold, the next stage starts.

   | Mode | Threshold | Stages |
   |---|---|---|
   | Room | ≥ 90% success, ≤ 4% collisions, ≥ 6 goals/min | 2 → 3 → 4 → 6 humans |
   | World | ≥ 85% success, ≤ 4% collisions, ≥ 2.5 goals/min, ≤ 0.1% car-hit steps | 2 people + 2 cars → 3 + 4 → 4 + 6 → 6 + 8 |

   In both modes, goals also get farther apart at each stage.

Everything is checkpointed (`runs/<id>/gen_XXX/member_k.pt`, `state.json`, `history.jsonl`) and resumable.
The checkpoints record the spec and environment settings they were trained with.

**Photo-realistic digital humans (`blender/rocketbox.py`)**: [Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox)
avatars are rigged, textured, scan-quality characters under the MIT license. Six are fetched by default;
list more with `fetch_rocketbox.py --list` and add them with `--avatars`. They are animated with Rocketbox's own **motion capture**:
- **Root and limbs:** the trained policy drives each human's root (position and heading). The limbs come from
  mocap clips layered in Blender's NLA: `idle < walk_slow < walk_neutral < walk_fast`. The blend weights follow
  the policy's speed (0.8 / 1.0 / 1.5 m/s clips).
- **Feet stay planted:** all walk clips share one gait phase, which advances by *distance travelled ÷ stride length*.
  Clips are made in-place and phase-aligned automatically from the foot oscillation. Walking backwards plays the cycle in reverse.
- **Retargeting:** clip and avatar skeletons have different rest poses (arms-down vs T-pose). Each bone is retargeted
  with `q_avatar = (L_avatar⁻¹ · L_clip) · q_clip`, and root height is scaled to the avatar's body.
- **Materials:** rebuilt from the textures (colour, normal and specular maps, skin subsurface, alpha hair cards). Use Cycles for realism.

`--humans mannequin` uses the simple procedural rig instead (`build_human.py`, `skeleton.py`, `gait.py`).
`evaluate.py --bvh` writes that skeleton's motion as BVH, for retargeting onto other characters.

**Cars in Blender (`blender/cars.py`)**: procedural sedans (painted body, glass cabin, lights, mirrors,
spinning wheels), keyed from the rollout's car trajectories.

## Training results
<p align="center"><img src="docs/media/training.png" width="860" alt="Training curves for room and world modes"></p>

Best population member per generation, on the fixed-seed evaluation (`scripts/plot_training.py`). Each step-up of
"people" or "cars" is the curriculum moving to a harder stage, which is why goals/min drops at those points in room mode.
The table shows the generation saved as `runs/<id>/best.pt` (the highest-scoring member over the whole run).

| Mode (generation) | People | Cars | Success | Goals / min | Collision rate | Car-hit rate | Jaywalk rate |
|---|---|---|---|---|---|---|---|
| World (76 of 80) | 6 | 8 | 99.9% | 5.8 | 0.7% | 0.01% | 2.3% |
| Room (38 of 40) | 6 | – | 95% | 9.3 | 4.3% | – | – |

The world numbers were measured before the kitchen was added. On the world with the kitchen, the same checkpoint
(6 people, 8 cars, 64 worlds) still reaches 99.6% of its goals at 5.6 goals/min, with 0.02% car hits and 1.9% jaywalking,
but its collision rate rises from 0.8% to 2.7% in the same benchmark run. It never saw the doorway or the kitchen
furniture in training. Resuming training on the new world (`train.py --resume runs/world`) should bring that back down.

Goals per minute are lower in the world because the goals are much farther apart (routes of 10–25 m through doors, the
gate and the crossing, against 2–5 m inside the room).

## Humanoid robots
Humanoid robots can share the world with the digital humans, walk in it under physics, do the kitchen task with
their own cameras, and be exported to robot simulators.

<p align="center">
  <img src="docs/media/robots_lineup.jpg" width="860" alt="Five humanoid robots side by side: Unitree G1, Unitree H1, AgiBot X1 and two grey generic stand-ins">
  <br><sub>Unitree G1, Unitree H1 and AgiBot X1 from their makers' open models; the two grey robots are generic
  stand-ins built to the published size of Figure 02 and Tesla Optimus Gen 2, which have no public models.</sub>
</p>

| id | Robot | Model source (license) | Height, mass | DoF | Walker in MuJoCo | World limits |
|---|---|---|---|---|---|---|
| `unitree_g1` | Unitree G1 | [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) (BSD-3) | 1.32 m, 35 kg | 29 + Dex3 hands | Unitree's pretrained policy | 1.0 m/s, 1.5 rad/s |
| `unitree_h1` | Unitree H1 | unitree_rl_gym + [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) (BSD-3) | 1.80 m, 47 kg | 19 | Unitree's pretrained policy | 1.2 m/s, 1.5 rad/s |
| `agibot_x1` | AgiBot X1 | [agibot_x1_infer](https://github.com/AgibotTech/agibot_x1_infer) (Mulan PSL v2) | 1.30 m, 33 kg | 29 | trained here (`train_loco.py`) | 0.5 m/s, 1.0 rad/s |
| `figure02_approx` | Figure 02 **stand-in** | generated (`scripts/gen_approx_humanoid.py`) | 1.68 m, 70 kg | 33 | trained here | 0.6 m/s, 1.0 rad/s |
| `optimus_approx` | Optimus Gen 2 **stand-in** | generated | 1.73 m, 57 kg | 33 | trained here | 0.8 m/s, 1.0 rad/s |

The stand-ins are generic humanoids with the publicly reported height, mass and proportions, a generic joint layout
(waist 3, neck 2, arms 7 + a parallel gripper, legs 6) and no logos or styling. They are not models of the real
machines. AgiBot publishes a walking policy too, but it needs AgiBot's runtime (66-step history, parallel-ankle
filter), so X1 gets a MuJoCo-native walker from `train_loco.py` like the stand-ins. *World limits* are the speed and
turn rate the navigation policy may command (`agent` in `configs/robots.json`). For the three trained walkers they
are what the walker actually reaches, so a physics robot can follow what it is told.

### Walkers: learning to walk and turn
`train_loco.py` trains a velocity-tracking walker with PPO in MuJoCo on the CPU (1024 robots on 16 threads, ~4 s per
update), following unitree_rl_gym's humanoid task: the observation is the body's angular velocity, gravity, the
command (forward speed, turn rate), leg joints and a gait clock; the action is leg joint targets for a PD controller.
The reward is chosen with `--reward`:

| `--reward` | What it adds | Why |
|---|---|---|
| `default` | unitree_rl_gym-style tracking, posture, smoothness and a stance/swing pattern on the gait clock | |
| `speed` | tracking kernel narrowed (σ² 0.25 → 0.1) + linear forward-progress term | the wide kernel pays 0.70 for walking at 0.2 of a 0.5 m/s command, against 0.37 for standing still, so walkers stayed slow |
| `turn` | `speed` + turn tracking on the yaw rate smoothed over 0.4 s (weight ×2), a linear turn-progress term, lighter hip roll/yaw penalty | the torso sways with every step, so the instantaneous yaw rate is mostly noise; hip yaw is what turns a humanoid |
| `turn_soft` | `turn` with half the turn-progress pay, more hip penalty, twice the fall penalty | fine-tuning: fewer falls, less over-turning |

<p align="center">
  <img src="docs/media/walkers.png" width="860" alt="Top speed, turn rate reached and falls per minute for the three trained walkers across reward versions">
  <br><sub>Each walker version on the same fixed commands (<code>scripts/walker_bench.py</code>, 8 robots per command,
  6 s measured): straight lines up to the robot's training range, and turns of ±0.5 and ±1 rad/s in place and at
  0.4 m/s. Turn rate is measured from the heading change, so step-to-step sway averages out. Falls are small counts
  (1–11 per version in 17 robot-minutes) and noisy. X1 went straight from <code>default</code> to <code>turn</code> (dashed).</sub>
</p>

The walkers in use (`turn_soft`) walk 2–2.5× faster than the first ones and turn at close to the commanded rate.
The stand-ins reach 0.62 m/s (Figure 02) and 0.81 m/s (Optimus) and turn within ~20% of the command. X1 reaches
0.61 m/s but over-turns (~1.5× the command), which the world policy has to correct for.

<details>
<summary>How the walkers were trained (commands and run history)</summary>

```bash
.venv/bin/python train_loco.py agibot_x1                                  # default reward, ~2 h
.venv/bin/python train_loco.py figure02_approx --init <walker.pt> --reward speed --cmd-start 0.5 --cmd-gate 0.6
.venv/bin/python train_loco.py figure02_approx --init <walker.pt> --reward turn --cmd-start 0 --updates 1500
.venv/bin/python train_loco.py figure02_approx --init <walker.pt> --reward turn_soft --cmd-start 0 --updates 750
.venv/bin/python scripts/walker_bench.py figure02_approx runs/loco_figure02_approx/walker.pt --tag turn_soft --vmax 1.2
.venv/bin/python scripts/plot_walkers.py                                  # docs/media/walkers.png
```

Commands follow a curriculum: the forward-speed range starts at `--cmd-start` m/s and widens by 0.1 m/s whenever
the robots reach `--cmd-gate` of the commanded speed (`--cmd-start 0`: full range at once). A walker writes
`runs/loco_<robot>/walker.pt`, which `evaluate.py --physics` picks up, and re-records the robot's gait library
(`assets/robots/<id>/gait.npz`) for rendering kinematic rollouts.

1. **X1, default reward**: 2000 updates (~2 h), 1.2 falls/min at the end, top speed ~0.4 m/s.
2. **Stand-ins, default reward**: the first walkers learned to stand still. Retrained from those with the speed
   curriculum (`--init`, commands ≤ 0.4 m/s at first), they learned a slow walk but never reached 70% of the commanded
   speed to widen the range; with the gate at 50% (`--cmd-gate 0.5`) they settled at ~40% of 0.5 m/s commands
   (gaits up to 0.27 and 0.31 m/s).
3. **`--reward speed`** (stand-ins, 2000 updates each, ~2.4 h): commands widened to each robot's full range (1.2 and
   1.0 m/s) and the walkers ended at 65% and 77% of the commanded speed.
4. **`--reward turn`** (all three, 1500 updates, ~1.8 h; X1 ~1.3 h): ~100% of the commanded turn rate in training,
   up from 10–50%. The stand-ins gave up some straight speed and fell more (2–2.7 falls/min in training).
5. **`--reward turn_soft`** (all three, 750 updates, ~50 min): training falls down to 1.95 / 1.6 / 0.7 per minute
   (Figure 02 / Optimus / X1) with the turning kept.

</details>

```bash
.venv/bin/pip install mujoco trimesh
.venv/bin/python scripts/fetch_robots.py            # models (~140 MB) -> assets/robots/, stand-ins, Blender export
.venv/bin/python -m worldsim.robots.gait            # gait libraries for rendering (recorded in MuJoCo where a walker exists)
```
`configs/robots.json` holds every robot's source, specs, world-env parameters (radius, speed and turn limits,
personal space), camera mounts and hand links. `worldsim/robots/` loads the models in MuJoCo (standing pose,
forward and inverse kinematics) and exports each robot to Blender as one glTF per link plus its kinematic tree
(`blender/robots.py` builds and animates it).

### In the world, with the people
The last `n_robots` agent slots of the world env are robots, drawn from `robot_pool` at every reset. Each agent has
its own radius, speed and turn limits, acceleration and personal space. Robots also pay for coming within
1.2 m of a person (`r_robot_social`), so they learn to give way, and the PBT score penalises a robot touching a
person as heavily as a car hit. With `env.body_obs`, every agent sees its own body and whether each neighbour is a
robot. One policy drives everyone.

```bash
# fine-tune the human world policy with robots joining stage by stage (warm start, widened inputs)
.venv/bin/python train.py --config configs/world_robots.yaml --name world_robots
.venv/bin/python evaluate.py --ckpt runs/world_robots/best.pt --agents 9 --robots 3 --out renders/robots.npz
tools/blender/blender -b -P blender/render_rollout.py -- --rollout renders/robots.npz --camera follow --follow 8
```
`evaluate.py --robots N --robot-pool ...` puts robots into any checkpoint's world. A human-only policy also drives
them, within each robot's own limits, but it was never trained to give people a wider berth.

**Results** (`runs/world_robots`): 80 generations, warm-started from the human world policy. It ran on one GPU
(population 4, 128 worlds), alongside other jobs, in about 12.5 hours. The curriculum's slowest gate was the
human–robot contact rate (≤ 0.2%). Robots joined at these generations:

| Stage | Robots (pool) | Reached at gen |
|---|---|---|
| 1 | 1 G1 | 0 |
| 2 | 2 of G1 / H1 / X1 | 15 |
| 3 | 3 of all five | 47 |
| 4 | 4 of all five | 77 |

Benchmark of `best.pt` (gen 79) at the last stage: 6 people, 4 robots, 8 cars, 64 worlds, 60 s, kinematic robots.

| | Success | Goals / min | Collision rate | Human–robot contact | Within 1.2 m of a person |
|---|---|---|---|---|---|
| Everyone | 94% | 3.7 | 2.0% | – | – |
| Robots | 88% | 2.7 | 2.3% | 0.24% | 29% of steps |

On the same benchmark with 10 people and no robots, the fine-tuned policy keeps its human skills. Against the
human-only `runs/world/best.pt` on the world with the kitchen:

| Policy | Success | Goals / min | Collision rate |
|---|---|---|---|
| Fine-tuned (`runs/world_robots`) | 98.4% | 4.7 | 1.7% |
| Human-only (`runs/world`) | 98.1% | 4.9 | 4.0% |

Robots are slower (≈0.76 m/s against 0.98 m/s for people), which accounts for most of their lower goal rate. The
4-robot stage had only three generations of training, so a longer run should improve it further
(`train.py --resume runs/world_robots --generations 120`).

**Fine-tune with the walkers' limits** (`runs/world_robots_ft`): those numbers are for robots with their rated
speeds. Once `configs/robots.json` took the speed and turn limits the MuJoCo walkers actually reach, the same policy
lost ground, so it was fine-tuned for 20 generations on the 4-robot stage (population 8, 1024 worlds, two GPUs,
about 3 hours; best member from gen 15):

```bash
.venv/bin/python train.py --config configs/world_robots_ft.yaml --name world_robots_ft
```

Same benchmark (6 people, 4 robots, 8 cars, 64 worlds, 60 s, kinematic robots), both with the walkers' limits:

| Policy | | Success | Goals / min | Collision rate | Human–robot contact | Within 1.2 m of a person |
|---|---|---|---|---|---|---|
| Before (`runs/world_robots`) | Everyone | 91.1% | 3.5 | 1.9% | – | – |
| | Robots | 77.3% | 2.1 | 2.4% | 0.22% | 27% of steps |
| Fine-tuned (`runs/world_robots_ft`) | Everyone | 93.4% | 3.8 | 1.5% | – | – |
| | Robots | 81.4% | 2.3 | 1.8% | 0.18% | 28% of steps |

The fine-tune recovers about a third of the robot success lost to the slower limits (88% → 77% → 81%) and brings
human–robot contact under the 0.2% gate. Robots now average 0.64 m/s, so their goal rate stays below the rated-speed
run. With 10 people and no robots it is still as good as before: 99.3% success, 5.0 goals / min, 1.4% collisions
(`runs/world_robots` on the same 60 s benchmark: 99.1%, 4.8, 1.6%). Robot success moved between 76% and 82% from
generation to generation without a clear trend, so more generations of the same setup are unlikely to add much.

**Forward-only robots** (`runs/world_robots_fwd`, the policy in use): the policies above could back a robot up at up
to 0.2 m/s, and under physics the robots then visibly walked backwards (the H1 in half of the steps of the demo
rollout). Robots now have `min_speed` 0 in `configs/robots.json`: they stop and turn in place instead (people still
step back). Taking reverse away from the fine-tuned policy as it was cost robot success and doubled the contacts, so
it was fine-tuned again for 20 generations with the forward-only limit (same recipe, about 3 hours; best member
from gen 17):

```bash
.venv/bin/python train.py --config configs/world_robots_fwd.yaml --name world_robots_fwd
```

Same benchmark (6 people, 4 robots, 8 cars, 64 worlds, 60 s, kinematic robots):

| Policy | Robot limits | Robot success | Robot goals / min | Robot collisions | Human–robot contact | Within 1.2 m of a person |
|---|---|---|---|---|---|---|
| `runs/world_robots_ft` | reverse to −0.2 m/s | 81.4% | 2.3 | 1.8% | 0.18% | 28% of steps |
| `runs/world_robots_ft` | forward only | 75.6% | 2.0 | 3.5% | 0.45% | 32% of steps |
| `runs/world_robots_fwd` | forward only | 72.8% | 1.9 | 1.7% | 0.13% | 36% of steps |

The new policy keeps robots off people (contact back under the 0.2% gate, collisions back to 1.7%) by being more
careful: robots average 0.53 m/s and reach fewer goals. With 10 people and no robots it is unchanged (98.2% success,
4.7 goals / min, 1.3% collisions).

The walkers get their share of the fix in `worldsim/wbc/controllers.py` (`ForwardGuard`). Unitree's H1 walker drifts
back at ~0.05 m/s when asked to stand, and the X1 walker backs up at up to 0.14 m/s when asked to turn in place. Three
corrections to the forward command handle this: +0.06 m/s for the H1 (`locomotion.vx_offset`), at least 0.08 m/s while
the X1 turns (`locomotion.turn_vx_min`), and, for every robot, the smoothed backward speed of the base added back to
the command, which catches the step back when a walker stops. On flat ground no walker now drifts backwards standing
or turning in place. In the world (seeds 7, 1 and 2, 25 s each) a robot moves back by more than 5 cm within a second
in 0–6% of the time, against 44% for the H1 before. What is left is mostly a robot turning in place against a wall,
a plant or another body and being pushed off it.

### Physics: robots walking in MuJoCo
`evaluate.py --physics` closes the loop between the navigation policy and the robots' walkers:
1. Every 0.05 s, the policy picks each robot's speed and turn rate.
2. Each robot's walker tracks them in MuJoCo (500 Hz physics, 50 Hz walker). The MuJoCo scene holds the
   world's colliders at their real heights, with the people and cars as moving obstacles.
3. Each robot's measured pose and speed go back into the env.

The rollout records the robots' joint angles, which the renderer replays. Robots without a walker stay kinematic.

**Upper body, as people carry it.** The walkers only drive the legs; their arms hang and their torsos tip with the
pelvis, so a robot moved like a rigid object. The recorded pose is therefore given a human upper body
(`worldsim/robots/upper_body.py`, applied in `worldsim/wbc/runner.py`):
- the waist's pitch and roll joints keep the chest vertical, cancelling the pelvis's tilt (Figure 02 and Optimus
  stand-ins: 14° mean lean in the simulation, 0.5° rendered; X1 within 0.8°; H1 has no waist pitch or roll joint);
- the waist's yaw cancels the pelvis's step-by-step twist, so the shoulders face where the robot walks;
- the arms swing opposite the legs, from the hip angles, with the elbows slightly bent;
- the head is held at its standing pose.

The simulated angles stay in the rollout as `robot_qpos_sim`. The turn rate sent to the walkers is low-passed (0.3 s),
which cuts the sign flips of its turn command from 1.4 to 0.4–1.0 a second.

```bash
.venv/bin/python evaluate.py --ckpt runs/world_robots_fwd/best.pt --agents 8 --robots 2 --robot-pool unitree_g1 unitree_h1 \
    --physics --device cpu --out renders/phys.npz
.venv/bin/python train_loco.py agibot_x1            # a walker for robots without one (CPU threads, hours)
```

Example run with the earlier checkpoint: `runs/world_robots/best.pt` steering two Unitree H1s in MuJoCo among 6 people, 30 s (seed 2). No falls;
the walkers tracked the commanded speed to 0.06 m/s and turn rate to 0.13 rad/s; a robot touched a person in 3 of 600
steps. The rollout behind the [world clips](#demos) (`runs/world_robots_fwd/best.pt`, seed 7, 25 s) had an X1, an H1
and both stand-ins: no falls, speed tracked to 0.09 m/s and turn rate to 0.44 rad/s, and a robot touched a person in
18 of 500 steps (3 with the earlier `runs/world_robots_ft`, whose robots backed away from people). These runs are
single samples; the kinematic benchmark above is the measured one.

<p align="center">
  <a href="docs/media/robots_world.mp4"><img src="docs/media/robots_world.gif" width="640" alt="Follow camera on the Optimus stand-in walking up the front path behind the AgiBot X1 and into the living room, where the Figure 02 stand-in and people are"></a>
  <br><sub>Four robots walking in MuJoCo among 6 people, steered by the forward-only humans + robots policy
  (<code>runs/world_robots_fwd/best.pt</code>): the last 12 s of the seed-7 rollout behind the <a href="#demos">world clips</a>.
  The camera follows the Optimus stand-in from the sidewalk up the front path, just behind the AgiBot X1 and with a
  person following, and through the front door into the living room, where the Figure 02 stand-in and people are (roof
  hidden). Meanwhile the Unitree H1 (black, on Unitree's own walking policy) walks up the west side of the house to the garden; the
  stand-ins and X1 walk on the walkers trained here. No falls in the 25 s rollout;
  a robot touched a person in 18 of 500 steps. The renderer replays the recorded leg angles with the upper body held
  upright and the arms swinging (Cycles, photo-asset world, goal markers hidden). <a href="docs/media/robots_world.mp4">MP4</a></sub>
</p>

### Robot egocentric data
`gen_ego_episodes.py --body <robot>` has a robot do the kitchen task:
- **Same episode as the human.** For a given seed, the kitchen, apple, cuts and timeline are identical to the
  human episode, so human and robot episodes pair up.
- **Arms.** The robot stands at the counter. Its arms come from MuJoCo IK (`worldsim/robots/ik_traj.py`): the
  centre of the right hand follows the knife handle, the left hand holds the apple, and the hands close on the
  same grip signal.
- **Cameras.** The robot films with its own cameras (`cameras` in `configs/robots.json`, e.g. the G1's head
  depth camera and wrist cameras) plus the three fixed scene cameras.
- **Data.** `episode.json` also holds the joint angles of every frame. `scripts/ego_to_lerobot.py` adds
  joint-space `observation.state.joints` and `action.joints` columns and sets `robot_type` to the robot id.

```bash
tools/blender/blender -b -P blender/gen_ego_episodes.py -- --body unitree_g1 --out data/ego_raw_g1 --episodes 20
.venv/bin/python scripts/ego_to_lerobot.py --raw data/ego_raw_g1 --out data/ego_lerobot_g1
```

<p align="center">
  <a href="docs/media/robots_kitchen.mp4"><img src="docs/media/robots_kitchen.gif" width="640" alt="A Unitree G1 chopping an apple, seen from its head camera and from a scene camera"></a>
  <br><sub>A Unitree G1 chopping the apple: its head camera (left) and a fixed scene camera (right), photo-real
  kitchen. <a href="docs/media/robots_kitchen.mp4">MP4</a></sub>
</p>
<p align="center">
  <img src="docs/media/robots_kitchen_bodies.jpg" width="860" alt="The same moment of the same episode done by a person, a Unitree G1 and the Figure 02 stand-in">
  <br><sub>The same moment of the same episode (seed 3) done by a person, a Unitree G1 and the Figure 02 stand-in.</sub>
</p>

### Export to robot simulators
```bash
.venv/bin/python scripts/export_mjcf.py --spec configs/world.json --robots unitree_g1 --out export/world_mjcf
.venv/bin/python scripts/export_mjcf.py --rollout renders/phys.npz --out export/phys_mjcf   # + keyframes
python -m mujoco.viewer --mjcf export/phys_mjcf/scene.xml
tools/blender/blender -b -P scripts/export_usd.py -- --scene world --out export/world_usd  # Isaac Sim
```
- **MuJoCo.** The MJCF scene is self-contained: robot meshes are copied next to `scene.xml`, and with
  `--rollout` it also holds keyframes of the robots, people and cars.
- **Isaac Sim.** The USD stage (`scene.usda`) layers the Blender visuals (`visual.usdc`, with `--animation` for
  an animated rollout `.blend`) over a physics layer (`colliders.usda`). The physics layer holds the colliders
  with `UsdPhysics` collision and a physics scene. Isaac imports the robots themselves from their URDF/MJCF; the
  paths are in `robots.json` next to the stage.

## Egocentric kitchen data for VLA training
<p align="center">
  <img src="docs/media/ego_views.jpg" width="860" alt="Seven synchronized camera views of a woman chopping an apple: head, chest, both wrists and three scene cameras">
  <br><sub>Two episodes rendered in the house (`--scene house`), three moments each, all seven cameras. Every frame comes with both hands' 6-DoF poses, the grip
  state and every camera's intrinsics and pose. <a href="docs/media/ego_views.gif">Animated version</a> ·
  all seven views as video in the <a href="docs/media/demo.mp4">project demo</a> (from 2:26)</sub>
</p>

A woman chops an apple on a cutting board in a procedurally built kitchen, and a body-worn camera rig films it:

- **Scene** (`configs/kitchen.json`, `blender/build_kitchen.py`): counters along two walls with a sink under the
  window, a stove and hood, a fridge, wall cabinets, an island with stools, and small props. It uses the same schema
  as `room.json`. The west wall has an open door to the living room. In [the world](#the-world-configsworldjson) the kitchen is built onto
  the house, and `--scene house` renders the episodes there, with the living room visible through the doorway.
- **The cook** (`blender/chop.py`):
  - A Rocketbox woman, with her body from the `f_work_table` mocap clip. Rocketbox has no cutting mocap, so her arms are procedural.
  - An analytic two-bone IK, solved on top of the mocap, moves each wrist to a target and orients the hand. It is
    solved from joint positions, because the imported bones' tails aren't the next joint, and it blends in from the mocap pose.
  - The right-hand target is the knife's grip frame. She reaches for the knife lying on the board, grips it, turns it
    upright, and chops. Each stroke lifts and drops the blade, then steps sideways by one slice width.
  - Her left hand holds the apple in a claw grip and steps back after each cut.
  - The apple is pre-split with `bmesh` into pieces with flesh-coloured cut faces. Each piece tips over when its cut lands.
  - The head turns toward the work (knife, then the cut line) with small saccades. Wrists never dip into the worktop.
- **Cameras** (`blender/ego_rig.py`):

  | View | Mount | FOV |
  |---|---|---|
  | `head` | glasses, between the eyebrows, pitched down 30° | 110° (`--fisheye` = equisolid fisheye, Cycles) |
  | `chest` | GoPro-style chest mount | 120° |
  | `left_wrist`, `right_wrist` | watch position on the back of each wrist, looking along the hand (like a robot's wrist camera) | 100° |
  | `scene_front`, `scene_left`, `scene_right` | fixed, looking at the board | 60–70° |

  The bone axes from the FBX import are arbitrary, so the head and chest frames are calibrated in the rest pose
  (facing = the head→nose direction), and the wrist frames come from the elbow→wrist direction. Each body mount also
  gets a small random offset per episode (about 6 mm and 2°).
- **Randomised per episode** (`blender/gen_ego_episodes.py`):
  - One of three women, plus the mocap window.
  - The apple: colour (red, green, yellow or pink), size and shape.
  - The task: number of cuts (3–6) and chopping speed (1.1–1.8 Hz).
  - The setting: where she stands along the counter, board placement, the materials (cabinets, worktop, backsplash,
    floor and walls), sun and ceiling-light intensity and colour, and 0–3 distractor apples in the fruit bowl.
  - The instruction, from templates ("slice the green apple on the cutting board", "cut the red apple into 5 pieces", ...).
- **States and actions** (`worldsim/ego.py`), in the same layout as LIBERO, so LIBERO-pretrained policies line up:
  - `state` [8]: wrist position, wrist axis-angle, finger widths.
  - `action` [7]: Δposition, Δaxis-angle, gripper ±1.
  - By default the poses are in the **head-camera frame at time t** (`--ref world` for the world frame). Expressing the
    t→t+1 deltas in the frame at t means head motion isn't counted as hand motion.
  - Both-hands variants: `state.both_hands` [20] and `action.both_hands` [14].

```bash
tools/blender/blender -b -P blender/build_kitchen.py                         # assets/kitchen.blend
scripts/gen_ego_data.sh 200 2           # 200 episodes on 2 parallel jobs, then both exports (resumable)
# or step by step:
tools/blender/blender -b -P blender/gen_ego_episodes.py -- --out data/ego_raw --episodes 10 --start 0 --seed 0
tools/blender/blender -b -P blender/gen_ego_episodes.py -- --scene house --out data/ego_house --episodes 10  # in the whole house
SCENE=house RAW=data/ego_house scripts/gen_ego_data.sh 200 1    # the same, batched
.venv/bin/python scripts/ego_to_lerobot.py --raw data/ego_raw --out data/ego_lerobot        # LeRobot v2.0, all views
.venv/bin/python scripts/ego_to_vlaqwen.py --raw data/ego_raw --out data/ego_vlaqwen --views head right_wrist
.venv/bin/python scripts/ego_preview.py --raw data/ego_raw --episodes 0 1 --sheet preview.jpg --gif preview.gif
```

**Outputs:**
- **Raw episodes** (`data/ego_raw/episode_NNNNNN/`): one PNG folder per camera, plus `episode.json`. The JSON holds
  the instruction, the per-frame hand, knife and camera poses (OpenCV cam-to-world), the grip, the phase label, and the
  intrinsics.
- **LeRobot v2.0** (`data/ego_lerobot`): parquet files, one h264 mp4 per camera per episode, per-frame extrinsics,
  phase and cut count, and `meta/{info,episodes,tasks,stats,cameras}`.
- **vla-qwen format** (`data/ego_vlaqwen`): `images.u8` [N, 2, 224, 224, 3], `arrays.npz` and `meta.json`, the same
  files vla-qwen's `prepare_data.py` writes for LIBERO. vla-qwen's `LiberoDataset` loads it unchanged with
  `train.py --data`. Any two views can be chosen with `--views`.

Options for `gen_ego_episodes.py`:
- `--scene kitchen|house`: the standalone kitchen (`assets/kitchen.blend`), or the kitchen inside the whole house
  (`assets/world.blend`). For `house`, the house is moved so the kitchen's corner is the origin, so poses and
  actions are in the same frame in both scenes.
- `--res 256` (square), `--fps 10`, `--engine eevee|cycles`, `--device gpu|cpu` (Cycles), `--samples 8`, `--fisheye` (Cycles).
- `--views ...` renders a subset of the cameras.
- `--no-render` writes the poses only, and `--keep-blend` saves the animated scene.

Each episode records the maximum wrist-to-target error of its IK; over a 20-episode batch it was 1.6–4.4 cm (median 3.0 cm).

## Photo-realism and sim-to-real
The point of simulated data is to train models that work on real cameras, so the scenes and the cameras that film
them are made as close to real ones as we can, and the remaining gap is measured.

<p align="center">
  <img src="docs/media/photoreal_world.jpg" width="860" alt="Before and after: the procedural world vs photo-scanned materials, real trees, grass and street furniture under an HDRI sky">
  <br><sub>The same world, cameras and Cycles settings, before and after: procedural (left) vs photo-scanned
  materials, real models and an HDRI sky (right). Colliders, routes and checkpoints are unchanged.</sub>
</p>
<p align="center">
  <img src="docs/media/photoreal_ego.jpg" width="860" alt="One egocentric episode three ways: procedural, photo-real render, and photo-real with the simulated camera sensor">
  <br><sub>One egocentric episode (same seed, identical hand motion) three ways: the procedural kitchen, the
  photo-real render (Cycles, randomised textures, HDRI and clutter), and the same frames through the simulated
  camera (lens distortion, vignetting, exposure and white balance, noise, compression).</sub>
</p>

**Photo-scanned assets** (`configs/assets.json`, all CC0 from [Poly Haven](https://polyhaven.com)):
`python3 scripts/fetch_assets.py` downloads about 1.8 GB into `assets/polyhaven/` (not in git). With the assets
present, the three builders use them and write to `assets/photoreal/`. The procedural scenes in `assets/` stay as
the offline fallback (`--realism procedural`).
- **Materials** (`blender/pbr.py`): scanned colour, roughness, normal and AO maps for walls, ceilings, wood and
  tiled floors, cabinets, worktops, the backsplash, fabrics, rugs, lawn, soil, asphalt, pavements, pavers, siding,
  brick, roof tiles and fences.
  - Projection: they are box-projected in world space at the scan's real-world size, so they need no UVs and keep
    true scale.
  - Colour: each material is matched to the spec colour (its *albedo*). The photo keeps its detail, but its average
    colour is the one in `room.json` / `kitchen.json` / `world.json`, or the one the egocentric generator draws.
- **Models** (`blender/models.py`): real furniture and plants are fitted *inside* each JSON box, so the colliders,
  routes and checkpoints don't change.
  - Indoors: sofa, coffee and dining tables, chairs, bookshelf, potted plants, bar stools, kettle, fruit bowl, herb pot.
  - Outdoors: trees, shrubs, the bench, the patio table, street lamps, bins and the AC unit.
  - Scattered with geometry nodes: about 9,000 grass clumps on the lawn, and flowers and vegetables in the beds.
  - Clutter: 3–8 everyday objects (vases, pots, books, a clock, bananas, ...) on the free worktops.
- **Light**: an HDRI sky (sunny or overcast gardens) lights the scene through the windows, sun included. Cycles
  path-traces it; EEVEE extracts the sun from it for shadows.
- **Rendering** (`gen_ego_episodes.py --engine cycles`, the default in `gen_ego_data.sh`): adaptive sampling,
  denoising, indirect clamping, and 0.5-shutter motion blur as a real exposure has. A 78-frame, 7-view episode at
  256 px and 32 samples took 25 min on a shared RTX A2000 (EEVEE: a few minutes), so EEVEE (`ENGINE=eevee`) remains
  the fast option and still gets the photo assets.

**Domain randomisation** (per episode, recorded under `domain` in `episode.json`):
- the texture variant of the cabinets, worktop, backsplash, floor and walls, on top of the colour palette;
- the HDRI sky, its rotation and strength;
- the clutter: which objects, how many, and where.

It uses its own random stream, so a given seed still produces exactly the same hand motion as the procedural pipeline.

**Simulated cameras** (`worldsim/sensor.py`, applied by both exporters; `--sensor none` gives the clean renders):
- Each episode is filmed by its own simulated device per view (head glasses, chest, wrist and scene cameras each
  have a profile). The device adds:
  - lens distortion (OpenCV Brown–Conrady), vignetting;
  - exposure and white-balance error;
  - shot and read noise in linear light, lateral chromatic aberration;
  - JPEG compression (LeRobot videos are H.264 as well).
- Geometry stays exact: the exported intrinsics are the distorted camera's (K plus `dist` k1, k2, p1, p2, k3), stored
  per episode in `meta/episodes.jsonl` (LeRobot) or `meta.json` `sensors` (vla-qwen). A test checks that a point
  lands where `cv2.projectPoints` would put it.

**Measuring the gap** (`scripts/sim2real_metric.py`): KID and FID on Inception-v3 features between rendered frames and
a folder of real frames. Use, for example, a few thousand frames sampled from EPIC-KITCHENS or Ego4D, downloaded
under their licences. Run it on the procedural and the photo-real datasets to see how much closer each step gets:
```bash
.venv/bin/python scripts/sim2real_metric.py --real data/real/epic_frames --views head \
    --sim procedural=data/ego_raw photoreal=data/ego_photo --sensor realistic --out gap.json
```

## Make it *your* place
Everything comes from the JSON files. The physics the agents learn in and the Blender visuals
are both generated from them by the same code, so they always match.

**The room: `configs/room.json`**. Measure your room and edit:
- `width`, `depth`, `height`: interior size in metres. The origin is the inside south-west corner,
  x runs along the south wall, and y runs into the room.
- `openings`: doors and windows, each given as a wall, offset from the wall's start corner, width, height and sill.
  - Doors with `"open": "in"` or `"out"` and `"hinge": "left"` or `"right"` are drawn swung open.
  - In the world, door openings are the only way through a wall; windows are solid at walking height.
- `furniture`: for each piece:
  - `type`: sofa, table, chair, tv_stand, bookshelf, plant, lamp or rug (any other name gives a plain box).
  - `center` of the footprint, and `size` = [width, depth, height].
  - `rot`: 0 means the front faces south (−y).
  - `color`, and an optional `poi`: a goal point in front of the piece.
- `materials`, `lights`: floor, wall and ceiling colours, plus the sun direction.

**The surroundings: `configs/world.json`**:
- `bounds`: the walkable rectangle around the house.
- `annexes`: more rooms built onto the house, each with its own room-schema JSON, the `origin` of its south-west
  interior corner, the `shared_wall` that touches the house, and the `door` in that wall. The house's facing wall
  takes the door and loses any window there, and the shared wall is drawn and collided only once.
  `room.json` itself is unchanged, so room mode still trains in the living room alone.
- `objects`: garden and street furniture, using the same schema as room furniture. Types are patio, patio_table,
  bbq, tree (with `canopy` radius), shrub, garden_bed (with `flowers`), bench, shed, bins, mailbox, street_lamp,
  bus_stop, path, step and generic. Set `collide: false` for things you walk over.
- `fences`: straight runs `from` → `to`. Each `gates` entry is a gap in a run, with an offset along it and a width.
- `road`, `crosswalks`, `sidewalks`: axis-aligned rectangles.
- `traffic`: the lanes (`y`, `dir`), speed range, car size, driver behaviour and car colours.
- `nav`: the grid cell size and `road_cost`.
- `backdrop`: houses outside the walkable area (visual only).
- `extra_pois`: more named goals.

After editing, run `build_world.py` and/or `build_room.py`, which check that everything fits, and then retrain.
For photorealism indoors, pass a phone LiDAR scan of the real room via `render_rollout.py --room-scan scan.glb`
(Polycam, Scaniverse, etc., exported as `.glb` or `.obj` and aligned to the same origin). The scan replaces
the procedural visuals while the measured `room.json` stays the physics.

## Layout
```
configs/   room.json (the room), world.json (house + garden + street), kitchen.json (the kitchen: ego scene and the house annex), default.yaml (room training), world.yaml (world training),
           assets.json (photo-scanned textures, models and HDRIs per slot), robots.json (humanoid robots), world_robots.yaml (humans + robots),
           world_robots_ft.yaml (fine-tune with the walkers' real limits), world_robots_fwd.yaml (fine-tune with forward-only robots)
blender/   build_room.py, build_world.py, build_kitchen.py, build_human.py, rocketbox.py, cars.py, render_rollout.py, common.py
           chop.py (chopping task + arm IK), ego_rig.py (camera rig), gen_ego_episodes.py (ego data generator),
           pbr.py (photo materials, HDRI sky), models.py (real models fitted in the JSON boxes, scattering),
           robots.py (robots from their export), chop_robot.py (a robot does the chopping task)
worldsim/  room_spec, world_spec, layout, nav, traffic, sensors, env, gait, skeleton, policy, ppo, pbt, selfplay, distill, export,
           ego (egocentric state/action maths), sensor (simulated real cameras),
           robots/ (registry, MuJoCo models + IK, Blender export, gait library, kitchen IK trajectories,
                    upper_body: rendered human upper body, human_gait: retargeted human walking reference),
           wbc/ (MuJoCo scene, walkers, closed-loop runner, walker training env)
tests/     test_room.py (room, PPO, PBT, export), test_world.py (routes, crossing, traffic, car hits, world export),
           test_ego.py (kitchen spec, ego state/actions, LeRobot and vla-qwen exports),
           test_realism.py (asset manifest, camera sensor geometry, gap metric),
           test_robots.py (registry, models, IK, robot-aware env, warm start, physics scene, walkers, MJCF export)
scripts/   install_blender.sh, fetch_rocketbox.py, make_demo_media.sh (README media), make_demo_video.py (demo.mp4), plot_training.py,
           make_demo_4k.sh + make_narration.py + demo_narration.json (narrated 4K demo),
           gen_ego_data.sh, ego_to_lerobot.py, ego_to_vlaqwen.py, ego_preview.py,
           fetch_assets.py (CC0 photo assets), sim2real_metric.py (KID/FID against real frames),
           fetch_robots.py, gen_approx_humanoid.py (robot stand-ins), export_mjcf.py, export_usd.py, make_robot_media.sh (robot media),
           walker_bench.py + plot_walkers.py (walker benchmark and figure)
docs/media/  demo.mp4 (project demo) and its thumbnail, demo GIFs, MP4s, stills, training curves, walkers.png and walker_bench.json
train.py   evaluate.py   train_loco.py (robot walkers)
```
Not in git (see `.gitignore`): `tools/` (Blender), `.venv/`, `runs/` (checkpoints), `renders/`, `data/` (generated datasets),
`assets/rocketbox/`, `assets/polyhaven/` (downloaded CC0 assets), `assets/photoreal/` (photo-real scene builds) and
`assets/robots/` (robot models).
Re-create these with the quick-start commands.

## Notes
- Hardware: 2× RTX A2000 (6 GB).
  - Room mode: each worker peaks at about 0.6 GB, and a generation takes about 3 min (8 members × 40 updates × 1024 rooms).
  - World mode: about 300k human-steps/s per GPU (1024 worlds × 4 people with 6 cars, 1.2 GB), and a generation takes about 5 min.
- GPU utilisation is about 30% because the small simulation kernels are launch-bound. Raising `num_worlds`
  gives more samples nearly for free, and `torch.compile` or CUDA graphs on `env.step` is the next speed-up.
- Room and world policies aren't interchangeable, because their observations differ (43 vs 59 numbers).
- Sharing the GPUs with other jobs: `train.py --gpus 0 --num-worlds 128 --population 4 --eval-worlds 32` sizes a
  run to the free memory (about 0.75 GB on one GPU), and `DEVICE=cpu` renders the media on the CPU.
- `download.blender.org` blocks scripted downloads, so the installer falls back to official mirrors and checks SHA-256.
