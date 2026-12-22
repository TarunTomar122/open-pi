#!/usr/bin/env bash
# Publish one training run's snapshot to the run-data branch, for docs/run.html.
#
#   tools/publish_run.sh [--force] [--dry-run] [-v] RUN_DIR [RUN_ID]
#
# RUN_DIR is the folder that holds run.json, status.json, metrics.jsonl and samples/
# (the layout in tools/RUN_FORMAT.md). RUN_ID defaults to the folder's name.
#
# The script copies the allowed small files into a persistent clone of run-data, sets
# the run as current in index.json, scans everything for leaks, and force-pushes the
# result as a single commit with no history. It prints nothing on success unless -v
# is given. A training job should never stop because publishing failed, so call it as
#
#   tools/publish_run.sh "$OUT/runs/$RUN_ID" || true
#
# Options:
#   --force     publish even if the last push was less than OPI_PUBLISH_EVERY_MIN ago
#   --dry-run   build and scan the snapshot, but do not push
#   -v          say what happens
#
# Environment:
#   OPI_LEAK_PATTERNS      private pattern file (required; lives only on the cluster)
#   OPI_DEPLOY_KEY         SSH key for the push (default ~/.ssh/open-pi-deploy)
#   OPI_REMOTE             git remote (default git@github.com:TarunTomar122/open-pi.git)
#   OPI_BRANCH             branch to publish to (default run-data)
#   OPI_CACHE              persistent clone (default ~/.cache/open-pi-run-data)
#   OPI_PUBLISH_EVERY_MIN  least minutes between pushes (default 60)
#   OPI_SET_CURRENT        0 keeps the current run in index.json (default 1: this run becomes current)
#   OPI_MAX_FILE_MB        largest file allowed, except GIFs (default 5)
#   OPI_MAX_GIF_MB         larger GIFs are left out with a warning (default 1)
#   OPI_MAX_TOTAL_MB       largest snapshot allowed, all runs together (default 20)
#   OPI_MAX_METRIC_LINES   thin metrics.jsonl above this many lines (default 2000)
#
# Exit codes: 0 published or skipped by the rate limit, 1 usage or setup error,
# 2 leak found, 3 size limit, 4 git or network error.

set -u
umask 022

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
GENERIC_PATTERNS="$SCRIPT_DIR/leak_patterns.txt"
DEFAULT_REMOTE="git@github.com:TarunTomar122/open-pi.git"

REMOTE=${OPI_REMOTE:-$DEFAULT_REMOTE}
BRANCH=${OPI_BRANCH:-run-data}
CACHE=${OPI_CACHE:-$HOME/.cache/open-pi-run-data}
KEY=${OPI_DEPLOY_KEY:-$HOME/.ssh/open-pi-deploy}
EVERY_MIN=${OPI_PUBLISH_EVERY_MIN:-60}
MAX_FILE_MB=${OPI_MAX_FILE_MB:-5}
MAX_GIF_MB=${OPI_MAX_GIF_MB:-1}
MAX_TOTAL_MB=${OPI_MAX_TOTAL_MB:-20}
MAX_LINES=${OPI_MAX_METRIC_LINES:-2000}
KEEP_TAIL=200

FORCE=0
DRY=0
VERBOSE=0

say() { [ "$VERBOSE" = 1 ] && printf 'publish_run: %s\n' "$*" >&2; return 0; }
warn() { printf 'publish_run: warning: %s\n' "$*" >&2; }
die() { code=$1; shift; printf 'publish_run: error: %s\n' "$*" >&2; exit "$code"; }

usage() { sed -n '2,/^$/s/^# \{0,1\}//p' "$0" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --force) FORCE=1 ;;
    --dry-run) DRY=1 ;;
    -v) VERBOSE=1 ;;
    -h|--help) usage ;;
    --) shift; break ;;
    -*) die 1 "unknown option $1" ;;
    *) break ;;
  esac
  shift
done
[ $# -ge 1 ] && [ $# -le 2 ] || usage

SRC=${1%/}
[ -d "$SRC" ] || die 1 "run folder not found"
SRC=$(cd "$SRC" && pwd)
RUN_ID=${2:-$(basename "$SRC")}
printf '%s' "$RUN_ID" | grep -Eq '^[a-z0-9][a-z0-9-]{0,79}$' \
  || die 1 "run id must use lowercase letters, digits and dashes"
[ -f "$SRC/run.json" ] && [ -f "$SRC/status.json" ] || die 1 "run folder needs run.json and status.json"

for n in "$EVERY_MIN" "$MAX_FILE_MB" "$MAX_GIF_MB" "$MAX_TOTAL_MB" "$MAX_LINES"; do
  case "$n" in ''|*[!0-9]*) die 1 "size, line and minute settings must be whole numbers" ;; esac
done

# ---------- leak pattern files (fail closed) ----------
[ -r "$GENERIC_PATTERNS" ] || die 1 "tools/leak_patterns.txt is missing"
[ -n "${OPI_LEAK_PATTERNS:-}" ] || die 1 "OPI_LEAK_PATTERNS is not set; it must name the private pattern file"
[ -r "$OPI_LEAK_PATTERNS" ] || die 1 "the file named by OPI_LEAK_PATTERNS cannot be read"

# ---------- lock and rate limit ----------
mkdir -p "$(dirname "$CACHE")" || die 1 "cannot create the cache folder"
LOCK="$CACHE.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  # A lock older than an hour belongs to a publish that died; take it over.
  if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +60 2>/dev/null)" ]; then
    rmdir "$LOCK" 2>/dev/null; mkdir "$LOCK" 2>/dev/null || die 1 "another publish is running"
  else
    die 1 "another publish is running"
  fi
fi
WORK=$(mktemp -d "${TMPDIR:-/tmp}/opi-publish.XXXXXX") || die 1 "cannot make a temporary folder"
cleanup() { rm -rf "$WORK"; rmdir "$LOCK" 2>/dev/null; }
trap cleanup EXIT
trap 'exit 1' INT TERM HUP

STAMP="$CACHE.last-push"
NOW=$(date +%s)
if [ "$FORCE" = 0 ] && [ "$DRY" = 0 ] && [ -f "$STAMP" ]; then
  LAST=$(cat "$STAMP" 2>/dev/null)
  case "$LAST" in ''|*[!0-9]*) LAST=0 ;; esac
  if [ $((NOW - LAST)) -lt $((EVERY_MIN * 60)) ]; then
    say "last push was $(((NOW - LAST) / 60)) minutes ago; skipping (use --force to publish now)"
    exit 0
  fi
fi

# ---------- git remote and SSH ----------
G() { git -C "$CACHE" "$@"; }
FALLBACK=""
case "$REMOTE" in
  git@*|ssh://*)
    [ -r "$KEY" ] || die 1 "deploy key not found (set OPI_DEPLOY_KEY)"
    export GIT_SSH_COMMAND="ssh -i $KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR"
    case "$REMOTE" in
      git@github.com:*) FALLBACK="ssh://git@ssh.github.com:443/${REMOTE#git@github.com:}" ;;
    esac
    ;;
esac
export GIT_TERMINAL_PROMPT=0

# Find a remote that answers, and whether the branch exists yet.
HEADS=""
if HEADS=$(git ls-remote --heads "$REMOTE" "$BRANCH" 2>/dev/null); then
  :
elif [ -n "$FALLBACK" ] && HEADS=$(git ls-remote --heads "$FALLBACK" "$BRANCH" 2>/dev/null); then
  say "port 22 failed; using port 443"
  REMOTE=$FALLBACK
elif [ -n "$FALLBACK" ] && PROXY="${https_proxy:-${HTTPS_PROXY:-}}" && [ -n "$PROXY" ] && command -v nc >/dev/null 2>&1; then
  # Machines with no direct internet often allow HTTPS through a web proxy. SSH to port 443
  # can go through the same proxy with an HTTP CONNECT request (OpenBSD netcat's -X connect).
  PROXY="${PROXY#*://}"; PROXY="${PROXY%%/*}"
  export GIT_SSH_COMMAND="$GIT_SSH_COMMAND -o ProxyCommand='nc -X connect -x $PROXY %h %p'"
  if HEADS=$(git ls-remote --heads "$FALLBACK" "$BRANCH" 2>/dev/null); then
    say "direct connections failed; using port 443 through the web proxy"
    REMOTE=$FALLBACK
  else
    die 4 "cannot reach the git remote, even through the web proxy"
  fi
else
  die 4 "cannot reach the git remote"
fi

# ---------- persistent clone, reset to the published branch ----------
if ! G rev-parse --git-dir >/dev/null 2>&1; then
  rm -rf "$CACHE"
  git init -q "$CACHE" || die 4 "cannot create the cache clone"
fi
G config core.autocrlf false
if [ -n "$HEADS" ]; then
  say "fetching $BRANCH"
  G fetch -q --depth 1 "$REMOTE" "+refs/heads/$BRANCH:refs/remotes/pub/$BRANCH" 2>/dev/null \
    || die 4 "cannot fetch $BRANCH"
  G checkout -q -f -B "$BRANCH" "refs/remotes/pub/$BRANCH" || die 4 "cannot check out $BRANCH"
else
  say "$BRANCH does not exist yet; starting it"
  G symbolic-ref HEAD "refs/heads/$BRANCH"
  G update-ref -d "refs/heads/$BRANCH" 2>/dev/null
  G read-tree --empty
  find "$CACHE" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
fi
G clean -q -f -d -x

# ---------- copy the allowed files ----------
size_of() { wc -c < "$1" | tr -d ' '; }
DEST="$CACHE/runs/$RUN_ID"
rm -rf "$DEST"
mkdir -p "$DEST" || die 1 "cannot write the cache clone"

thin_metrics() {
  # Keep every val or eval line, the last KEEP_TAIL lines, and an even sample of the rest.
  n=$(wc -l < "$1" | tr -d ' ')
  if [ "$n" -le "$MAX_LINES" ]; then cp "$1" "$2"; return; fi
  say "thinning metrics.jsonl from $n lines"
  awk -v n="$n" -v keep="$MAX_LINES" -v tail="$KEEP_TAIL" '
    BEGIN { k = int((n - tail + keep - tail - 1) / (keep - tail)); if (k < 1) k = 1 }
    /"(val|eval)"[ ]*:/ || NR > n - tail || NR % k == 0 { print }
  ' "$1" > "$2"
}

MAX_FILE=$((MAX_FILE_MB * 1024 * 1024))
MAX_GIF=$((MAX_GIF_MB * 1024 * 1024))
(cd "$SRC" && find . -type f) | sed 's|^\./||' | sort > "$WORK/files"
while IFS= read -r rel; do
  case "$rel" in
    .*|*/.*) continue ;;
  esac
  ext=$(printf '%s' "${rel##*.}" | tr 'A-Z' 'a-z')
  case "$ext" in json|jsonl|png|jpg|jpeg|gif) ;; *) say "skipping $rel (not an allowed type)"; continue ;; esac
  if ! printf '%s' "$rel" | grep -Eq '^[A-Za-z0-9._/-]+$'; then
    warn "skipping a file whose name has characters other than letters, digits, dot, dash and underscore"
    continue
  fi
  src="$SRC/$rel"
  [ -L "$src" ] && continue
  bytes=$(size_of "$src")
  if [ "$ext" = gif ] && [ "$bytes" -gt "$MAX_GIF" ]; then
    warn "leaving out $rel ($((bytes / 1024)) KB, over $MAX_GIF_MB MB)"
    continue
  fi
  if [ "$bytes" -gt "$MAX_FILE" ]; then
    die 3 "$rel is $((bytes / 1024 / 1024)) MB, over the $MAX_FILE_MB MB limit; nothing was published"
  fi
  mkdir -p "$DEST/$(dirname "$rel")"
  if [ "$rel" = metrics.jsonl ]; then
    thin_metrics "$src" "$DEST/$rel"
  else
    cp "$src" "$DEST/$rel" || die 1 "cannot copy $rel"
  fi
done < "$WORK/files"

PUBLISHED=$(date -u +%Y-%m-%dT%H:%M:%SZ)
# OPI_SET_CURRENT=0 (a second run training alongside) keeps the current run the page opens on.
CURRENT="$RUN_ID"
if [ "${OPI_SET_CURRENT:-1}" = "0" ] && [ -f "$CACHE/index.json" ]; then
  KEEP=$(sed -n 's/.*"current": *"\([A-Za-z0-9._-]*\)".*/\1/p' "$CACHE/index.json")
  [ -n "$KEEP" ] && [ -d "$CACHE/runs/$KEEP" ] && CURRENT="$KEEP"
fi
printf '{ "current": "%s", "published": "%s" }\n' "$CURRENT" "$PUBLISHED" > "$CACHE/index.json"

# Check the JSON files parse, when Python is around to do it.
if command -v python3 >/dev/null 2>&1; then
  (cd "$CACHE" && find . -path ./.git -prune -o -type f -name '*.json' -print) > "$WORK/json"
  python3 - "$CACHE" "$WORK/json" <<'PY' || die 1 "a JSON file does not parse; nothing was published"
import json, sys
root, listing = sys.argv[1], sys.argv[2]
bad = 0
for rel in open(listing).read().split("\n"):
    if not rel:
        continue
    try:
        json.load(open(root + "/" + rel, encoding="utf-8"))
    except Exception:
        print("publish_run: error: " + rel[2:] + " is not valid JSON", file=sys.stderr)
        bad = 1
sys.exit(bad)
PY
fi

# ---------- total size ----------
# Other runs already on the branch stay, so the page can still show them with ?id=.
# When everything together passes the limit, the runs updated longest ago go first.
measure() {
  (cd "$CACHE" && find . -path ./.git -prune -o -type f -print) | sed 's|^\./||' | sort > "$WORK/tree"
  TOTAL=0
  while IFS= read -r rel; do
    TOTAL=$((TOTAL + $(size_of "$CACHE/$rel")))
  done < "$WORK/tree"
}
oldest_other_run() {
  for d in "$CACHE"/runs/*/; do
    [ -d "$d" ] || continue
    id=$(basename "$d")
    [ "$id" = "$RUN_ID" ] && continue
    u=$(sed -n 's/.*"updated"[ ]*:[ ]*"\([^"]*\)".*/\1/p' "$d/status.json" 2>/dev/null | head -n 1)
    printf '%s %s\n' "${u:-0}" "$id"
  done | sort | head -n 1 | cut -d' ' -f2
}
MAX_TOTAL=$((MAX_TOTAL_MB * 1024 * 1024))
measure
while [ "$TOTAL" -gt "$MAX_TOTAL" ]; do
  old=$(oldest_other_run)
  [ -n "$old" ] || break
  warn "removing the older run $old from the branch to stay under $MAX_TOTAL_MB MB"
  rm -rf "$CACHE/runs/$old"
  measure
done
say "snapshot is $((TOTAL / 1024)) KB in $(wc -l < "$WORK/tree" | tr -d ' ') files"
[ "$TOTAL" -le "$MAX_TOTAL" ] \
  || die 3 "the snapshot is $((TOTAL / 1024 / 1024)) MB, over the $MAX_TOTAL_MB MB limit; nothing was published"

# ---------- leak scan (fail closed) ----------
# Build a text view of the whole tree. Text files go in as they are. For pictures and
# clips, the text is everything except the pixel data: EXIF, XMP, comments, PNG text
# chunks (unpacked if compressed), GIF extensions and any bytes after the image ends.
# Pixel data is left out because random bytes match short patterns by chance. If a
# picture cannot be parsed, or Python is missing, all printable strings in the file
# are scanned instead, which may refuse a clean file but never passes a leaky one.
SCAN="$WORK/scan"
mkdir -p "$SCAN/tree"
: > "$WORK/images"
while IFS= read -r rel; do
  mkdir -p "$SCAN/tree/$(dirname "$rel")"
  case "$rel" in
    *.json|*.jsonl) cp "$CACHE/$rel" "$SCAN/tree/$rel" ;;
    *) printf '%s\n' "$rel" >> "$WORK/images" ;;
  esac
done < "$WORK/tree"
cp "$WORK/tree" "$SCAN/names"

all_strings() {  # $1 file in, $2 file out
  if command -v strings >/dev/null 2>&1; then
    strings -a -n 4 "$1" > "$2" 2>/dev/null
  else
    LC_ALL=C tr -c '[:print:]' '\n' < "$1" | grep -E '.{4,}' > "$2"
  fi
}
if [ -s "$WORK/images" ]; then
  if command -v python3 >/dev/null 2>&1; then
    python3 - "$CACHE" "$SCAN/tree" "$WORK/images" > "$WORK/unparsed" <<'PY' || die 1 "the metadata reader failed"
import re, struct, sys, zlib

src, dst, listing = sys.argv[1], sys.argv[2], sys.argv[3]

def png(b):
    if b[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError
    out, i = [], 8
    while i < len(b):
        n, kind = struct.unpack(">I4s", b[i:i + 8])
        data = b[i + 8:i + 8 + n]
        if len(data) != n:
            raise ValueError
        i += 12 + n
        if kind == b"IEND":
            out.append(b[i:])
            return out
        if kind in (b"IHDR", b"PLTE", b"IDAT", b"tRNS"):
            continue
        out.append(data)
        if kind == b"zTXt":
            out.append(zlib.decompress(data.split(b"\0", 1)[1][1:]))
        elif kind == b"iTXt":
            key, rest = data.split(b"\0", 1)
            if rest[0] == 1:
                out.append(zlib.decompress(rest[2:].split(b"\0", 2)[2]))
    raise ValueError

def jpeg(b):
    if b[:2] != b"\xff\xd8":
        raise ValueError
    out, i = [], 2
    while i < len(b):
        if b[i] != 0xFF:
            raise ValueError
        m = b[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m == 0xD9:
            out.append(b[i + 2:])
            return out
        if 0xD0 <= m <= 0xD7 or m == 0x01:
            i += 2
            continue
        n = struct.unpack(">H", b[i + 2:i + 4])[0]
        if 0xE0 <= m <= 0xEF or m == 0xFE:
            out.append(b[i + 4:i + 2 + n])
        i += 2 + n
        if m == 0xDA:  # skip entropy-coded data up to the next real marker
            while i < len(b) - 1 and not (b[i] == 0xFF and b[i + 1] not in (0x00,) and not 0xD0 <= b[i + 1] <= 0xD7):
                i += 1
    raise ValueError

def gif(b):
    if b[:6] not in (b"GIF87a", b"GIF89a"):
        raise ValueError
    out = []
    flags = b[10]
    i = 13 + (3 * 2 ** ((flags & 7) + 1) if flags & 0x80 else 0)
    def blocks(i, keep):
        while True:
            n = b[i]
            if keep:
                out.append(b[i + 1:i + 1 + n])
            i += 1 + n
            if n == 0:
                return i
    while i < len(b):
        t = b[i]
        if t == 0x3B:
            out.append(b[i + 1:])
            return out
        if t == 0x21:
            label = b[i + 1]
            i = blocks(i + 2, label != 0xF9)
        elif t == 0x2C:
            f = b[i + 9]
            i += 10 + (3 * 2 ** ((f & 7) + 1) if f & 0x80 else 0)
            i = blocks(i + 1, False)
        else:
            raise ValueError
    raise ValueError

def text(chunks):
    lines = []
    for c in chunks:
        lines += re.findall(rb"[\x20-\x7e\t]{4,}", c)
        lines += [s.replace(b"\0", b"") for s in re.findall(rb"(?:[\x20-\x7e]\x00){4,}", c)]
    return b"\n".join(lines) + b"\n"

for rel in open(listing).read().split("\n"):
    if not rel:
        continue
    b = open(src + "/" + rel, "rb").read()
    ext = rel.rsplit(".", 1)[-1].lower()
    try:
        chunks = {"png": png, "jpg": jpeg, "jpeg": jpeg, "gif": gif}[ext](b)
    except Exception:
        print(rel)
        continue
    open(dst + "/" + rel, "wb").write(text(chunks))
PY
    while IFS= read -r rel; do
      [ -n "$rel" ] && all_strings "$CACHE/$rel" "$SCAN/tree/$rel"
    done < "$WORK/unparsed"
  else
    while IFS= read -r rel; do all_strings "$CACHE/$rel" "$SCAN/tree/$rel"; done < "$WORK/images"
  fi
fi

HITS=0
scan_with() {  # $1 pattern file, $2 label for messages
  lineno=0
  while IFS= read -r pat || [ -n "$pat" ]; do
    lineno=$((lineno + 1))
    pat=$(printf '%s' "$pat" | tr -d '\r')
    case "$pat" in ''|'#'*) continue ;; esac
    out=$(LC_ALL=C grep -E -i -r -l -e "$pat" "$SCAN" 2>/dev/null)
    rc=$?
    if [ "$rc" -gt 1 ]; then
      printf 'publish_run: error: %s line %d is not a valid pattern\n' "$2" "$lineno" >&2
      HITS=$((HITS + 1))
      continue
    fi
    [ -n "$out" ] || continue
    printf '%s\n' "$out" | while IFS= read -r f; do
      case "$f" in
        "$SCAN/names") where="a file name" ;;
        *) where=${f#"$SCAN/tree/"} ;;
      esac
      printf 'publish_run: leak: %s matches %s line %d\n' "$where" "$2" "$lineno" >&2
    done
    HITS=$((HITS + 1))
  done < "$1"
}
scan_with "$GENERIC_PATTERNS" "tools/leak_patterns.txt"
scan_with "$OPI_LEAK_PATTERNS" "the private pattern file"
[ "$HITS" = 0 ] || die 2 "the leak scan matched; nothing was published"
say "leak scan clean"

if [ "$DRY" = 1 ]; then
  say "dry run: not pushing"
  exit 0
fi

# ---------- one commit with no parent, force-pushed ----------
G add -A . || die 4 "git add failed"
TREE=$(G write-tree) || die 4 "git write-tree failed"
COMMIT=$(printf 'Run snapshot: %s at %s\n' "$RUN_ID" "$PUBLISHED" | \
  GIT_AUTHOR_NAME="open-pi run publisher" GIT_AUTHOR_EMAIL="run-publisher@users.noreply.github.com" \
  GIT_COMMITTER_NAME="open-pi run publisher" GIT_COMMITTER_EMAIL="run-publisher@users.noreply.github.com" \
  G commit-tree "$TREE") || die 4 "git commit-tree failed"
G update-ref "refs/heads/$BRANCH" "$COMMIT"
say "pushing"
G push -q --force "$REMOTE" "$COMMIT:refs/heads/$BRANCH" >/dev/null 2>&1 || die 4 "git push failed"
printf '%s\n' "$NOW" > "$STAMP"

# Drop the objects of earlier snapshots so the cache stays small.
G update-ref -d "refs/remotes/pub/$BRANCH" 2>/dev/null
G reflog expire --expire=now --all 2>/dev/null
G gc -q --prune=now 2>/dev/null
say "published $RUN_ID"
exit 0
