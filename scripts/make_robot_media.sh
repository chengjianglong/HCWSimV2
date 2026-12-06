#!/usr/bin/env bash
# Re-create the humanoid-robot media in docs/media (README "Humanoid robots" section).
#   scripts/make_robot_media.sh [world_ckpt]
# Needs the robot models (scripts/fetch_robots.py), Rocketbox avatars and the kitchen build.
# Cycles; DEVICE=cpu (default here) renders on the CPU, so it runs beside GPU training (~1.5 h on 20 threads).
# WORLD_REALISM=photo (default) renders the photo-asset world (~8.5 GB RAM; build it with build_world.py --realism photo);
# procedural keeps the world clip within ~4 GB RAM.
# Resumable: steps whose outputs exist are skipped (delete docs/media/robots_* or renders/robots to redo them).
set -euo pipefail
cd "$(dirname "$0")/.."
WORLD_CKPT=${1:-runs/world/best.pt}
PY=.venv/bin/python
BL=tools/blender/blender
FF=$($PY -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
OUT=docs/media
TMP=renders/robots
DEVICE=${DEVICE:-cpu}
WORLD_REALISM=${WORLD_REALISM:-photo}
mkdir -p "$OUT" "$TMP"
gif() {  # gif <video> <out.gif> <start s> <length s> <width> [fps colours bayer_scale]
  "$FF" -v error -y -ss "$3" -t "$4" -i "$1" -vf \
    "fps=${6:-10},scale=$5:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=${7:-160}:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=${8:-4}:diff_mode=rectangle" "$2"
}
mp4() { "$FF" -v error -y -i "$1" -c:v libx264 -crf 23 -preset slow -pix_fmt yuv420p -movflags +faststart -an "$2"; }

# --- lineup -------------------------------------------------------------------------------------
[ -f $TMP/lineup.png ] || $BL -b -P blender/robot_lineup.py -- $TMP/lineup.png --device $DEVICE --samples 64
"$FF" -v error -y -i $TMP/lineup.png -q:v 3 $OUT/robots_lineup.jpg

# --- world: 4 different robots walking in MuJoCo (each with its walker, if trained), among 6 people ----------
# robots are drawn with replacement, so try seeds until the G1 and three other bodies are all in the rollout
if [ ! -f $TMP/world.npz ]; then
  for SEED in $(seq ${WORLD_SEED:-5} $(( ${WORLD_SEED:-5} + 30 ))); do
    $PY evaluate.py --ckpt "$WORLD_CKPT" --agents 10 --robots 4 \
      --robot-pool unitree_g1 unitree_h1 agibot_x1 figure02_approx optimus_approx \
      --physics --device cpu --steps 300 --seed $SEED --worlds 4 --bench-steps 50 --out $TMP/world_try.npz
    if $PY -c "
import numpy as np, sys; b = [str(x) for x in np.load('$TMP/world_try.npz', allow_pickle=True)['body']]
r = [x for x in b if x != 'human']; sys.exit(0 if 'unitree_g1' in r and len(set(r)) == len(r) else 1)"; then
      mv $TMP/world_try.npz $TMP/world.npz; echo "[media] world seed $SEED"; break
    fi
  done
fi
FOLLOW=$($PY -c "
import numpy as np; d = np.load('$TMP/world.npz', allow_pickle=True); b = list(d['body'])
print(next((i for i, x in enumerate(b) if x == 'unitree_g1'), len(b) - 1))")
[ -f $OUT/robots_world.mp4 ] || $BL -b -P blender/render_rollout.py -- --rollout $TMP/world.npz --camera follow --follow $FOLLOW --engine cycles \
  --device $DEVICE --samples 16 --res 960x540 --frames 240 --realism $WORLD_REALISM --no-goals --out $TMP/world.mp4
[ -f $OUT/robots_world.mp4 ] || mp4 $TMP/world.mp4 $OUT/robots_world.mp4
gif $TMP/world.mp4 $OUT/robots_world.gif 0.5 7 480 8 128 5  # photo grass + moving camera: keep it ~6 MB
"$FF" -v error -y -ss 6 -i $TMP/world.mp4 -frames:v 1 -q:v 3 $OUT/robots_world.jpg

# --- kitchen: the same episode (seed 3) done by a person, a Unitree G1 and the Figure 02 stand-in --------
for B in unitree_g1 figure02_approx human; do
  [ -f $TMP/ego_$B/episode_000000/episode.json ] && continue
  rm -rf $TMP/ego_$B
  V="head scene_left"
  $BL -b -P blender/gen_ego_episodes.py -- --body $B --out $TMP/ego_$B --episodes 1 --seed 3 --res 320 \
    --engine cycles --device $DEVICE --samples 16 --fps 10 --views $V
done
E=episode_000000
# G1: head camera | scene camera, side by side
"$FF" -v error -y -framerate 10 -i $TMP/ego_unitree_g1/$E/head/%06d.png -framerate 10 -i $TMP/ego_unitree_g1/$E/scene_left/%06d.png \
  -filter_complex "[0:v][1:v]hstack=inputs=2" -c:v libx264 -crf 20 -pix_fmt yuv420p $TMP/kitchen_g1.mp4
mp4 $TMP/kitchen_g1.mp4 $OUT/robots_kitchen.mp4
gif $TMP/kitchen_g1.mp4 $OUT/robots_kitchen.gif 0 9 640
# one frame of the same moment for each body (scene camera)
N=$(ls $TMP/ego_unitree_g1/$E/scene_left | wc -l); F=$(printf %06d $((N / 2)))
"$FF" -v error -y -i $TMP/ego_human/$E/scene_left/$F.png -i $TMP/ego_unitree_g1/$E/scene_left/$F.png \
  -i $TMP/ego_figure02_approx/$E/scene_left/$F.png -filter_complex "[0:v][1:v][2:v]hstack=inputs=3" -q:v 3 $OUT/robots_kitchen_bodies.jpg
echo "robot media -> $OUT"
