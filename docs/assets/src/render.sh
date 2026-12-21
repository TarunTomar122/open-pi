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

want="${1:-all}"
[ "$want" = all ] || [ "$want" = hero ] && shot hero 1600 900
[ "$want" = all ] || [ "$want" = architecture ] && shot architecture 1600 1000
[ "$want" = all ] || [ "$want" = stages ] && shot stages 1600 726
[ "$want" = all ] || [ "$want" = pipeline ] && shot pipeline 1600 1360
if [ "$want" = all ] || [ "$want" = bridge-samples ]; then
  shot bridge-samples 1600 920
  # photos compress far better as JPEG
  sips -s format jpeg -s formatOptions 86 ../bridge-samples.png --out ../bridge-samples.jpg >/dev/null
  rm ../bridge-samples.png
fi
rm -rf "$PROFILE"
