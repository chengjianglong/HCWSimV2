#!/usr/bin/env bash
# Re-create the README demo media in docs/media from trained checkpoints.
#   scripts/make_demo_media.sh [world_ckpt] [room_ckpt]
# The world rollout has 6 people and 4 humanoid robots (ROBOTS=0: people only), the robots walking in MuJoCo.
# Resumable: renders whose output exists in renders/demo are skipped (delete them to redo).
# Needs: tools/blender, Rocketbox avatars, `pip install imageio-ffmpeg matplotlib` in .venv.
# Renders with Cycles (the photo-real scenes are too big for EEVEE on a 6 GB GPU). DEVICE=cpu renders on the CPU,
# e.g. while the GPUs are busy training (about 5 h on a 20-thread Xeon; needs ~8 GB RAM).
set -euo pipefail
cd "$(dirname "$0")/.."
WORLD_CKPT=${1:-runs/world_robots_fwd/best.pt}
ROOM_CKPT=${2:-runs/main/best.pt}
PY=.venv/bin/python
BL=tools/blender/blender
FF=$($PY -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
OUT=docs/media
TMP=renders/demo
DEVICE=${DEVICE:-gpu}
ROBOTS=${ROBOTS:-4}
WORLD_SEED=${WORLD_SEED:-7}
LATE=${LATE:-160}   # the house and kitchen cameras render the rollout from this step
CY="--engine cycles --device $DEVICE"
mkdir -p "$OUT" "$TMP"

gif() {  # gif <video> <out.gif> <start s> <length s> <width>
  "$FF" -v error -y -ss "$3" -t "$4" -i "$1" -vf \
    "fps=12,scale=$5:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" "$2"
}
mp4() {  # mp4 <video> <out.mp4>: small web-friendly copy
  "$FF" -v error -y -i "$1" -c:v libx264 -crf 23 -preset slow -pix_fmt yuv420p -movflags +faststart -an "$2"
}

# --- world: one rollout, six cameras --------------------------------------------------------
# Seed 7 (runs/world_robots_fwd) draws four different robots (X1, the two stand-ins, H1); an Optimus stand-in crosses
# the street, and two people use the kitchen after step 160, so the house and kitchen cameras render from there.
# Clips are rendered only as long as the README and the video use them.
if [ ! -f $TMP/world.npz ]; then
  if [ "$ROBOTS" -gt 0 ]; then
    $PY evaluate.py --ckpt "$WORLD_CKPT" --spec configs/world.json --agents $((6 + ROBOTS)) --robots $ROBOTS \
      --robot-pool unitree_g1 unitree_h1 agibot_x1 figure02_approx optimus_approx \
      --physics --device cpu --steps 500 --seed $WORLD_SEED --worlds 4 --bench-steps 50 --out $TMP/world.npz
  else
    $PY evaluate.py --ckpt "$WORLD_CKPT" --spec configs/world.json --steps 500 --seed $WORLD_SEED --out $TMP/world.npz
  fi
fi
$PY -c "
import numpy as np, sys
d = dict(np.load('$TMP/world.npz', allow_pickle=True)); T = d['pos'].shape[0]
np.savez_compressed('$TMP/world_late.npz', **{k: v[$LATE:] if getattr(v, 'ndim', 0) and v.shape[0] == T else v for k, v in d.items()})"
for spec in "house world_late 400" "kitchen world_late 400" "cutaway world 260" "street world 240" "garden world 150" "aerial world 150"; do
  set -- $spec
  [ -f $TMP/$1.mp4 ] || $BL -b -P blender/render_rollout.py -- --rollout $TMP/$2.npz --camera $1 $CY --samples 16 --res 960x540 \
    --frames $3 --out $TMP/$1.mp4
done
for cam in cutaway house street aerial garden; do mp4 $TMP/$cam.mp4 $OUT/world_$cam.mp4; done
mp4 $TMP/kitchen.mp4 $OUT/world_kitchen_inside.mp4
[ -f $TMP/top_f420.png ] || $BL -b -P blender/render_rollout.py -- --rollout $TMP/world.npz --camera top $CY --samples 16 --res 1280x720 --still 420 --out $TMP/top.mp4
"$FF" -v error -y -i $TMP/top_f420.png -q:v 3 $OUT/world_top.jpg
"$FF" -v error -y -ss 12 -i $TMP/house.mp4 -frames:v 1 -q:v 3 $OUT/world_kitchen.jpg
# hero GIF: 5 s of the whole lot, then a crossfade to the roof-off house view with people in the kitchen
"$FF" -v error -y -ss 1 -t 5.5 -i $TMP/cutaway.mp4 -ss 5 -t 6 -i $TMP/house.mp4 -filter_complex \
  "[0:v]fps=12,scale=720:-1:flags=lanczos,setsar=1[a];[1:v]fps=12,scale=720:-1:flags=lanczos,setsar=1[b];[a][b]xfade=transition=fade:duration=0.6:offset=4.9,split[x][y];[x]palettegen=max_colors=160:stats_mode=diff[p];[y][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
  $OUT/world_cutaway.gif
gif $TMP/house.mp4   $OUT/world_house.gif 5 8 480
gif $TMP/kitchen.mp4 $OUT/world_kitchen_inside.gif 8 8 480
gif $TMP/street.mp4  $OUT/world_street.gif 1 8 480
gif $TMP/garden.mp4  $OUT/world_garden.gif 0.3 7 480
gif $TMP/aerial.mp4  $OUT/world_aerial.gif 0.3 7 480

# --- room: Rocketbox avatars, Cycles ----------------------------------------------------------
[ -f $TMP/room.npz ] || $PY evaluate.py --ckpt "$ROOM_CKPT" --steps 300 --out $TMP/room.npz
[ -f $TMP/room.mp4 ] || $BL -b -P blender/render_rollout.py -- --rollout $TMP/room.npz --camera corner $CY --samples 16 --out $TMP/room.mp4
mp4 $TMP/room.mp4 $OUT/room_corner.mp4
gif $TMP/room.mp4 $OUT/room.gif 2 8 480

# --- training curves --------------------------------------------------------------------------
$PY scripts/plot_training.py --log "runs/main.log:Room mode" --log "runs/world.log:World mode" --out $OUT/training.png

# --- egocentric episodes for the video (house scene, two of them) -----------------------------
for ep in 3 12; do
  [ -f $TMP/ego/episode_$(printf %06d $ep)/episode.json ] || $BL -b -P blender/gen_ego_episodes.py -- --scene house \
    --out $TMP/ego --start $ep --episodes 1 --res 384 $CY
done

# --- captioned demo video (uses the renders above, training.png and, if rendered, scripts/make_robot_media.sh's clips) ---
# docs/media/demo.mp4 is the narrated cut from scripts/make_demo_4k.sh; this silent 720p cut goes to renders/demo instead
# unless NARRATED=0.
DEMO=$OUT; [ "${NARRATED:-1}" = 1 ] && [ -f renders/demo4k/demo_4k.mp4 ] && DEMO=$TMP
$PY scripts/make_demo_video.py --demo $TMP --room $TMP/room.mp4 --ego $TMP/ego/episode_000003 $TMP/ego/episode_000012 \
  $([ -f renders/robots/world.mp4 ] && echo --robots renders/robots/world.mp4) \
  $([ -f renders/robots/kitchen_g1.mp4 ] && echo --robot-ego renders/robots/kitchen_g1.mp4) --out $DEMO/demo.mp4
$PY -c "
from PIL import Image, ImageDraw
import subprocess, imageio_ffmpeg
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-y', '-ss', '29', '-i', '$DEMO/demo.mp4', '-frames:v', '1', '$TMP/thumb.png'], check=True)
im = Image.open('$TMP/thumb.png').convert('RGBA'); W, H = im.size
ov = Image.new('RGBA', im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov); cx, cy, r = W // 2, H // 2 - 40, 70
d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(15, 26, 43, 200))
d.polygon([(cx - 22, cy - 36), (cx - 22, cy + 36), (cx + 40, cy)], fill=(246, 244, 238, 255))
Image.alpha_composite(im, ov).convert('RGB').resize((960, 540), Image.LANCZOS).save('$DEMO/demo_thumb.jpg', quality=88)"
ls -lh $OUT
