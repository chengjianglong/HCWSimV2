#!/usr/bin/env bash
# The narrated 4K demo video (3840x2160, voice-over): renders/demo4k/demo_4k.mp4.
#   scripts/make_demo_4k.sh
# Run scripts/make_demo_media.sh and scripts/make_robot_media.sh first: this reuses their rollouts (renders/demo/
# world.npz, world_late.npz, room.npz; renders/robots/world_full.npz), so the 4K video shows the same motion.
# Only the frames the video uses are rendered, at 3840x2160 into PNG folders (renders/demo4k/frames/<clip>), so an
# interrupted run resumes where it stopped and a crashed render (e.g. a GPU taken by another job) is retried.
# Cycles renders in 1024 px tiles with CPU denoising, so 4K fits a 6 GB GPU: ~70-100 s a frame on 2x RTX A2000,
# about 2.5 days in all. The voice-over comes from scripts/make_narration.py (Kokoro TTS, its own venv).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
BL=tools/blender/blender
FF=$($PY -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
SRC=renders/demo
ROB=renders/robots
O=renders/demo4k
RES=3840x2160
DEVICE=${DEVICE:-gpu}
CY="--engine cycles --device $DEVICE --samples 16"
mkdir -p $O/frames $O/logs

retry() {  # retry <name> <command...>: re-run a resumable render until it exits cleanly (6 tries, 5 min apart)
  local name=$1; shift
  for try in 1 2 3 4 5 6; do
    "$@" >> $O/logs/$name.log 2>&1 && ! grep -q "Illegal address\|CUDA error\|out of memory" $O/logs/$name.log && return 0
    echo "$(date '+%F %T') $name: try $try failed, retrying"; mv $O/logs/$name.log $O/logs/$name.fail$try.log; sleep 300
  done
  echo "$(date '+%F %T') $name: giving up"; return 1
}

clip() {  # clip <name> <rollout.npz> <first frame> <last frame> <render_rollout args...>: a 20 fps clip of those frames
  local name=$1 ro=$2 first=$3 last=$4; shift 4
  [ -f $O/$name.mp4 ] && return 0
  echo "$(date '+%F %T') $name: frames $first-$last"
  retry $name $BL -b -P blender/render_rollout.py -- --rollout $ro $CY --res $RES --tile 1024 \
    --png-dir $O/frames/$name --range $first $last --out $O/frames/$name.mp4 "$@" || return 1
  "$FF" -v error -y -framerate 20 -start_number $first -i $O/frames/$name/%06d.png -c:v libx264 -crf 12 -preset slow \
    -pix_fmt yuv420p $O/$name.mp4
  $PY -c "print(round(($first - 1) * 0.05, 3))" > $O/$name.mp4.offset   # frame 1 is t = 0 of the rollout
}

# --- voice-over first: the segment lengths (and so the frames below) follow it -----------------------------------
[ -f $O/narration/durations.json ] || tools/tts_venv/bin/python scripts/make_narration.py --out $O/narration

# --- the robot follow clip starts earlier than renders/robots/world.npz, to cover its longer narration -----------
FOLLOW_BODY=${FOLLOW_BODY:-optimus_approx}
[ -f $O/robots.npz ] || $PY -c "
import numpy as np
d = dict(np.load('$ROB/world_full.npz', allow_pickle=True)); T = d['pos'].shape[0]
np.savez_compressed('$O/robots.npz', **{k: v[110:] if getattr(v, 'ndim', 0) and v.shape[0] == T else v for k, v in d.items()})"
FOLLOW=$($PY -c "
import numpy as np; b = list(np.load('$O/robots.npz', allow_pickle=True)['body'])
print(next((i for i, x in enumerate(b) if x == '$FOLLOW_BODY'), len(b) - 1))")

# --- world clips (frame ranges: each segment's start and narrated length in make_demo_video.py, 20 fps, +2 frames)
clip cutaway $SRC/world.npz      9 347 --camera cutaway
clip robots  $O/robots.npz       9 391 --camera follow --follow $FOLLOW --realism photo --no-goals
clip street  $SRC/world.npz      9 248 --camera street
clip house   $SRC/world_late.npz 59 330 --camera house
clip kitchen $SRC/world_late.npz 179 323 --camera kitchen
clip garden  $SRC/world.npz      5 190 --camera garden
clip aerial  $SRC/world.npz      5 192 --camera aerial
clip room    $SRC/room.npz       39 224 --camera corner
[ -f $O/top_f420.png ] || retry top $BL -b -P blender/render_rollout.py -- --rollout $SRC/world.npz --camera top $CY \
  --res $RES --tile 1024 --still 420 --out $O/top.mp4

# --- egocentric episodes: the head view fills 1536 px of the 4K mosaic ------------------------------------------
for ep in 3 12; do
  [ -f $O/ego/episode_$(printf %06d $ep)/episode.json ] || retry ego$ep $BL -b -P blender/gen_ego_episodes.py -- \
    --scene house --out $O/ego --start $ep --episodes 1 --res 1536 $CY
done
# a Unitree G1 doing the same task: head camera | scene camera, each 1920 px square
if [ ! -f $O/kitchen_g1.mp4 ]; then
  [ -f $O/ego_unitree_g1/episode_000000/episode.json ] || { rm -rf $O/ego_unitree_g1; retry ego_g1 $BL -b -P \
    blender/gen_ego_episodes.py -- --body unitree_g1 --out $O/ego_unitree_g1 --episodes 1 --seed 3 --res 1920 \
    $CY --fps 10 --views head scene_left; }
  E=$O/ego_unitree_g1/episode_000000
  "$FF" -v error -y -framerate 10 -i $E/head/%06d.png -framerate 10 -i $E/scene_left/%06d.png \
    -filter_complex "[0:v][1:v]hstack=inputs=2" -c:v libx264 -crf 12 -pix_fmt yuv420p $O/kitchen_g1.mp4
fi

# --- training chart at print resolution, then the video ---------------------------------------------------------
$PY scripts/plot_training.py --log "runs/main.log:Room mode" --log "runs/world.log:World mode" --dpi 300 \
  --out $O/training.png
$PY scripts/make_demo_video.py --scale 3 --crf 18 --narration $O/narration --demo $O --room $O/room.mp4 \
  --chart $O/training.png --ego $O/ego/episode_000003 $O/ego/episode_000012 --robots $O/robots.mp4 \
  --robot-ego $O/kitchen_g1.mp4 --out $O/demo_4k.mp4
# 720p copy for the README (docs/media/demo.mp4, ~30 MB) and its thumbnail (the top-down map at 29 s)
FF=$($PY -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
"$FF" -v error -y -i $O/demo_4k.mp4 -vf "scale=1280:720:flags=lanczos" -c:v libx264 -crf 23 -preset slow \
  -pix_fmt yuv420p -c:a aac -b:a 128k -movflags +faststart docs/media/demo.mp4
"$FF" -v error -y -ss 29 -i docs/media/demo.mp4 -frames:v 1 $O/thumb.png
$PY -c "
from PIL import Image, ImageDraw
im = Image.open('$O/thumb.png').convert('RGBA'); W, H = im.size
ov = Image.new('RGBA', im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov); cx, cy, r = W // 2, H // 2 - 40, 70
d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(15, 26, 43, 200))
d.polygon([(cx - 22, cy - 36), (cx - 22, cy + 36), (cx + 40, cy)], fill=(246, 244, 238, 255))
Image.alpha_composite(im, ov).convert('RGB').resize((960, 540), Image.LANCZOS).save('docs/media/demo_thumb.jpg', quality=88)"
echo "$(date '+%F %T') DONE -> $O/demo_4k.mp4"
