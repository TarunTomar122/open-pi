#!/usr/bin/env bash
# Test tools/publish_run.sh against a local bare repository instead of GitHub.
#
#   bash tools/test_publish_run.sh
#
# Needs git, python3 and Pillow (for tools/make_fake_run.py). Touches nothing outside
# a temporary folder, and never contacts GitHub.

set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PUB="$ROOT/tools/publish_run.sh"
T=$(mktemp -d "${TMPDIR:-/tmp}/opi-test.XXXXXX")
trap 'rm -rf "$T"' EXIT

PASS=0
FAIL=0
ok() { PASS=$((PASS + 1)); printf 'ok    %s\n' "$1"; }
bad() { FAIL=$((FAIL + 1)); printf 'FAIL  %s\n' "$1"; }
check() { if eval "$2"; then ok "$1"; else bad "$1"; fi; }

export OPI_REMOTE="$T/remote.git"
export OPI_CACHE="$T/cache/open-pi-run-data"
export OPI_LEAK_PATTERNS="$T/private-patterns.txt"
export OPI_PUBLISH_EVERY_MIN=60
printf '# private names, one per line\nexamplebox\n' > "$OPI_LEAK_PATTERNS"

git init -q --bare "$OPI_REMOTE"
python3 "$ROOT/tools/make_fake_run.py" --out "$T/src" >/dev/null || { echo "make_fake_run.py failed"; exit 1; }
LONG="$T/src/runs/example-stage2-long"
TINY="$T/src/runs/example-stage1-tiny"

R() { git --git-dir="$OPI_REMOTE" "$@"; }
head_of() { R rev-parse -q --verify refs/heads/run-data 2>/dev/null || echo none; }
files() { R ls-tree -r --name-only run-data; }
publish() { bash "$PUB" "$@" > "$T/out" 2>&1; echo $? > "$T/rc"; }
rc() { cat "$T/rc"; }

# 1. First publish creates the branch.
publish "$LONG"
check "first publish exits 0" '[ "$(rc)" = 0 ]'
check "first publish prints nothing" '[ ! -s "$T/out" ]'
check "branch has index.json" 'files | grep -qx index.json'
for f in run.json status.json metrics.jsonl samples/index.json; do
  check "branch has runs/example-stage2-long/$f" 'files | grep -qx "runs/example-stage2-long/$f"'
done
check "branch has the sample pictures and clips" '[ "$(files | grep -cE "\.(jpg|gif)$")" -ge 12 ]'
check "index.json names the run as current" 'R show run-data:index.json | grep -q "\"current\": \"example-stage2-long\""'
check "branch is a single commit" '[ "$(R rev-list --count run-data)" = 1 ]'
FIRST=$(head_of)

# 2. A second publish within the hour is skipped.
publish "$LONG"
check "rate limit: exits 0" '[ "$(rc)" = 0 ]'
check "rate limit: branch unchanged" '[ "$(head_of)" = "$FIRST" ]'

# 3. --force publishes a second run; the branch stays one commit and keeps both runs.
publish --force "$TINY"
check "second run publishes" '[ "$(rc)" = 0 ] && [ "$(head_of)" != "$FIRST" ]'
check "branch is still a single commit" '[ "$(R rev-list --count run-data)" = 1 ]'
check "both runs are on the branch" 'files | grep -q "^runs/example-stage2-long/run.json$" && files | grep -q "^runs/example-stage1-tiny/run.json$"'
check "index.json names the newer run" 'R show run-data:index.json | grep -q "example-stage1-tiny"'

# 4. Thinning, file types, and big GIFs.
cp -R "$TINY" "$T/big"
python3 - "$T/big/metrics.jsonl" <<'PY'
import json, sys
with open(sys.argv[1], "w") as f:
    for s in range(1, 5001):
        row = {"step": s, "loss": {"flow": 1.0 / s}}
        if s % 500 == 0:
            row["val"] = {"flow": 1.0 / s}
        f.write(json.dumps(row) + "\n")
PY
echo "not published" > "$T/big/notes.txt"
echo "not published" > "$T/big/.hidden.json"
head -c 1500000 /dev/urandom > "$T/big/samples/huge.gif"
publish --force "$T/big" big-run
check "thinned run publishes" '[ "$(rc)" = 0 ]'
N=$(R show run-data:runs/big-run/metrics.jsonl | wc -l | tr -d ' ')
check "metrics.jsonl thinned to at most 2,000 lines (got $N)" '[ "$N" -le 2000 ] && [ "$N" -ge 1500 ]'
check "every val line is kept" '[ "$(R show run-data:runs/big-run/metrics.jsonl | grep -c "\"val\"")" = 10 ]'
check "the last line is kept" 'R show run-data:runs/big-run/metrics.jsonl | tail -n 1 | grep -q "\"step\": 5000"'
check "a .txt file is not copied" '! files | grep -q notes.txt'
check "a hidden file is not copied" '! files | grep -q hidden'
check "a GIF over 1 MB is left out with a warning" '! files | grep -q huge.gif && grep -q "leaving out" "$T/out"'
BEFORE=$(head_of)

# 5. Leaks: each must be refused, push nothing, and not print the matched text.
leak_case() {  # $1 description, $2 folder
  publish --force "$2" leak-run
  check "leak refused: $1 (exit 2)" '[ "$(rc)" = 2 ]'
  check "leak refused: $1 (branch unchanged)" '[ "$(head_of)" = "$BEFORE" ]'
  check "leak refused: $1 (match not printed)" '! grep -qiE "someone|examplebox|person@" "$T/out"'
}

cp -R "$TINY" "$T/leak1"
sed 's|"notes": "|"notes": "/home/someone/data |' "$TINY/run.json" > "$T/leak1/run.json"
leak_case "home path in run.json" "$T/leak1"
check "the report names the file and pattern line" 'grep -q "run.json matches tools/leak_patterns.txt line" "$T/out"'

cp -R "$TINY" "$T/leak2"
printf '{"step": 99999, "message": "running on examplebox"}\n' >> "$T/leak2/metrics.jsonl"
leak_case "private name in metrics.jsonl" "$T/leak2"
check "the report names the private file by line only" 'grep -q "metrics.jsonl matches the private pattern file line 2" "$T/out"'

cp -R "$TINY" "$T/leak3"
cp "$TINY/samples/step020000/example-0.jpg" "$T/leak3/samples/step020000/examplebox.jpg"
leak_case "private name in a file name" "$T/leak3"
check "the report says a file name matched" 'grep -q "a file name matches" "$T/out"'

cp -R "$TINY" "$T/leak4"
python3 - "$T/leak4/samples/step020000/example-0.jpg" <<'PY'
import sys
from PIL import Image
from PIL.PngImagePlugin import PngInfo
meta = PngInfo()
meta.add_text("Author", "person@example.org")
Image.open(sys.argv[1]).save(sys.argv[1].replace(".jpg", ".png"), pnginfo=meta)
PY
leak_case "email in PNG metadata" "$T/leak4"

cp -R "$TINY" "$T/leak6"
python3 - "$T/leak6/samples/step020000/example-1.jpg" "$T/leak6/samples/step020000/success.gif" <<'PY'
import sys
from PIL import Image
jpg, gif = sys.argv[1], sys.argv[2]
im = Image.open(jpg)
exif = im.getexif()
exif[0x013B] = "Made on examplebox"  # Artist
im.save(jpg, exif=exif)
PY
leak_case "private name in JPEG EXIF" "$T/leak6"

cp -R "$TINY" "$T/leak7"
python3 - "$T/leak7/samples/step020000/success.gif" <<'PY'
import sys
from PIL import Image
im = Image.open(sys.argv[1])
im.save(sys.argv[1], save_all=True, comment=b"saved in /home/someone/run")
PY
leak_case "home path in a GIF comment" "$T/leak7"

cp -R "$TINY" "$T/leak5"
printf '{"token": "hf_%s"}\n' "abcdefghijklmnopqrstuvwxyz0123" > "$T/leak5/samples/extra.json"
leak_case "access token in a JSON file" "$T/leak5"

# 6. Other refusals.
cp -R "$TINY" "$T/huge"
head -c 6000000 /dev/urandom > "$T/huge/samples/huge.png"
publish --force "$T/huge" huge-run
check "a 6 MB picture is refused (exit 3)" '[ "$(rc)" = 3 ] && [ "$(head_of)" = "$BEFORE" ]'

publish --force "$TINY" "Bad_ID"
check "a bad run id is refused (exit 1)" '[ "$(rc)" = 1 ]'

OPI_LEAK_PATTERNS="" bash "$PUB" --force "$TINY" > "$T/out" 2>&1
echo $? > "$T/rc"
check "publishing without a private pattern file is refused" '[ "$(rc)" = 1 ] && [ "$(head_of)" = "$BEFORE" ]'

cp -R "$TINY" "$T/broken"
printf '{"step": 1,' > "$T/broken/status.json"
publish --force "$T/broken" broken-run
check "a broken JSON file is refused" '[ "$(rc)" = 1 ] && [ "$(head_of)" = "$BEFORE" ]'

# 7. The run logger writes a run that publishes.
python3 - "$ROOT" "$T/logger" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from tools.run_logger import RunLogger
log = RunLogger(sys.argv[2], "logger-test", total_steps=1000, publish=False, info={
    "stage": 1, "stage_name": "Turning noise into motion", "title": "Logger test",
    "losses": [{"key": "flow", "label": "Flow matching"}], "architecture": "tiny"})
for s in range(100, 1001, 100):
    log.log(s, loss={"flow": 1.0 / s}, lr=1e-4)
log.log(1000, val={"flow": 0.01})
log.sample_dir(1000)
log.add_checkpoint(1000, examples=[], rollouts=[])
log.close("done")
PY
publish --force "$T/logger/runs/logger-test"
check "a run written by run_logger.py publishes" '[ "$(rc)" = 0 ] && R show run-data:runs/logger-test/status.json | grep -q "\"done\""'

# 8. Over the total limit, the runs updated longest ago are removed first.
cp -R "$TINY" "$T/evict"
OPI_MAX_TOTAL_MB=12 bash "$PUB" --force "$T/evict" evict-run > "$T/out" 2>&1
echo $? > "$T/rc"
SIZE=$(R ls-tree -r -l run-data | awk '{s += $4} END {print s}')
check "over the limit: publishes and warns" '[ "$(rc)" = 0 ] && grep -q "removing the older run" "$T/out"'
check "over the limit: branch is under 12 MB (got $((SIZE / 1024)) KB)" '[ "$SIZE" -le $((12 * 1024 * 1024)) ]'
check "over the limit: the new run and the newest other run stay" 'files | grep -q "^runs/evict-run/run.json$" && files | grep -q "^runs/logger-test/run.json$"'

echo
echo "$PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
