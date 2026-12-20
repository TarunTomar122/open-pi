#!/bin/sh
# Builds the two looping clips, ../bridge-clips.gif and ../bridge-clips-2.gif.
# It downloads eight short episodes of BridgeData V2 into a temporary folder,
# draws the paper frame with Chrome, and lays the moving clips into it with ffmpeg.
# Needs Google Chrome, ffmpeg, curl and an internet connection.
set -e
cd "$(dirname "$0")"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
BASE="https://huggingface.co/datasets/IPEC-COMMUNITY/bridge_orig_lerobot/resolve/main/videos"
TMP="$(mktemp -d)"

fetch() { # episode number
  chunk=$(printf "%03d" $(($1 / 1000)))
  name=$(printf "episode_%06d.mp4" "$1")
  [ -f "${CLIPS:-$TMP}/$name" ] && cp "${CLIPS:-$TMP}/$name" "$TMP/$1.mp4" && return
  curl -sL -o "$TMP/$1.mp4" "$BASE/chunk-$chunk/observation.images.image_0/$name"
}

build() { # set letter, output name, frames to play, four episode numbers
  set_name=$1; out=$2; frames=$3; shift 3
  for ep in "$@"; do fetch "$ep"; done
  "$CHROME" --headless=new --disable-gpu --hide-scrollbars --no-first-run \
    --user-data-dir="$TMP/profile" --force-device-scale-factor=1 --window-size=1200,440 \
    --virtual-time-budget=9000 --screenshot="$TMP/frame.png" "file://$PWD/gif-frame.html?set=$set_name" >/dev/null 2>&1
  hold="tpad=stop_mode=clone:stop=-1,trim=end_frame=$frames,setpts=PTS-STARTPTS"
  ffmpeg -loglevel error -y -framerate 5 -loop 1 -i "$TMP/frame.png" \
    -i "$TMP/$1.mp4" -i "$TMP/$2.mp4" -i "$TMP/$3.mp4" -i "$TMP/$4.mp4" -filter_complex "
      [1:v]$hold[a];[2:v]$hold[b];[3:v]$hold[c];[4:v]$hold[d];
      [0:v][a]overlay=40:96[w];[w][b]overlay=328:96[x];[x][c]overlay=616:96[y];[y][d]overlay=904:96:shortest=1,
      split[s0][s1];[s0]palettegen=max_colors=220:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
    -r 5 "../$out"
  echo "wrote ../$out"
}

build a bridge-clips.gif 41 5856 2319 35846 24336
build b bridge-clips-2.gif 46 3030 5654 34751 39978
rm -rf "$TMP"
