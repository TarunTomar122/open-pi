#!/bin/sh
# Turns the diagram pages in this folder into PNG files one level up.
# Usage: ./render.sh            (all pages)
#        ./render.sh hero       (one page)
# Needs Google Chrome and an internet connection (the fonts load from Google Fonts). Set CHROME to its path if it lives somewhere else.
set -e
cd "$(dirname "$0")"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
PROFILE="$(mktemp -d)"

shot() { # name width height
  "$CHROME" --headless=new --disable-gpu --hide-scrollbars --no-first-run \
    --user-data-dir="$PROFILE" --force-device-scale-factor=2 \
    --window-size="$2,$3" --virtual-time-budget=9000 --screenshot="../$1.png" "file://$PWD/$1.html" >/dev/null 2>&1
  echo "wrote ../$1.png"
}

xshot() { # source page (without .html), output name in ../x/ (without .png); always 1600 x 900
  mkdir -p ../x
  "$CHROME" --headless=new --disable-gpu --hide-scrollbars --no-first-run \
    --user-data-dir="$PROFILE" --force-device-scale-factor=2 \
    --window-size=1600,900 --virtual-time-budget=9000 --screenshot="../x/$2.png" "file://$PWD/$1.html" >/dev/null 2>&1
  echo "wrote ../x/$2.png"
}

want="${1:-all}"
[ "$want" = all ] || [ "$want" = hero ] && shot hero 1600 900 && cp ../hero.png ../x/01-hero.png
[ "$want" = all ] || [ "$want" = architecture ] && shot architecture 1600 1000
[ "$want" = all ] || [ "$want" = architecture-v1 ] && shot architecture-v1 1600 1000
[ "$want" = all ] || [ "$want" = architecture-v2 ] && shot architecture-v2 1600 1000
[ "$want" = all ] || [ "$want" = stages ] && shot stages 1600 900 && cp ../stages.png ../x/04-stages.png
[ "$want" = all ] || [ "$want" = pipeline ] && shot pipeline 1600 1360
# the images for the X thread, one per post, all 1600 x 900
[ "$want" = all ] || [ "$want" = x ] || [ "$want" = x-model ] && xshot x-model 02-model
[ "$want" = all ] || [ "$want" = x ] || [ "$want" = x-stage2 ] && xshot x-stage2 03-stage2
[ "$want" = all ] || [ "$want" = x ] || [ "$want" = x-pipeline ] && xshot x-pipeline 05-pipeline
[ "$want" = all ] || [ "$want" = x ] || [ "$want" = x-questions-training ] && xshot x-questions-training 06-questions-training
[ "$want" = all ] || [ "$want" = x ] || [ "$want" = x-questions-data ] && xshot x-questions-data 07-questions-data
[ "$want" = all ] || [ "$want" = x ] || [ "$want" = x-open-data ] && xshot x-open-data 08-open-data
if [ "$want" = all ] || [ "$want" = bridge-samples ]; then
  shot bridge-samples 1600 920
  # photos compress far better as JPEG
  sips -s format jpeg -s formatOptions 86 ../bridge-samples.png --out ../bridge-samples.jpg >/dev/null
  rm ../bridge-samples.png
fi
rm -rf "$PROFILE"
