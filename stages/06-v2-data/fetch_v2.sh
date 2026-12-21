#!/usr/bin/env bash
# Download the v2 robot data to the box at low priority, beside the running v1 job, and
# optionally pack each source as soon as it is complete (docs/pilots/2026-12-21-v2-data.md).
#
#   stages/06-v2-data/fetch_v2.sh [options] [SOURCE ...]
#
# Sources, in the default order (small first, so early failures show early):
#   taco_play fractal bc_z droid so100_v1 so100_v2        and so100_v3 only when named or with --all
# Options:
#   --all               also so100_v3 (212 GB)
#   --reserve-gb N      always leave N GB free on the data disk (default 400: v1 data, checkpoints and saves)
#   --pack              after a source is complete, pack it (pack_v2.py) and build its statistics
#   --delete-videos     after packing passes, delete the source's raw videos (keeps data/ and meta/)
#   --workers N         packing processes (default 3 of the box's 12 CPUs; v1 keeps the rest)
#   --max-workers N     parallel downloads per source (default 3)
#   --dry-run           print what would run
# Every step is resumable: a source with raw/v2/<source>/.fetched is skipped, `hf download`
# continues partial downloads, and packing skips finished shards. Run it in tmux, e.g.
#   tmux new -d -s v2data 'stages/06-v2-data/fetch_v2.sh --pack --delete-videos 2>&1 | tee -a ~/v2-fetch.log'
# The HF token is read from $HF_TOKEN or ~/.config/open-pi/hf_token and never printed.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OPI_DATA="${OPI_DATA:-$HOME/open-pi-data}"
RAW="$OPI_DATA/raw/v2"
STORE="$OPI_DATA/datasets/v2"
HF_PIN="huggingface_hub==2.8.0"

RESERVE_GB=400; PACK=0; DELETE=0; WORKERS=3; DL_WORKERS=3; DRY=0; ALL=0; SOURCES=()
while [ $# -gt 0 ]; do
    case "$1" in
        --all) ALL=1 ;;
        --reserve-gb) RESERVE_GB="$2"; shift ;;
        --pack) PACK=1 ;;
        --delete-videos) DELETE=1 ;;
        --workers) WORKERS="$2"; shift ;;
        --max-workers) DL_WORKERS="$2"; shift ;;
        --dry-run) DRY=1 ;;
        -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
        -*) echo "unknown option $1" >&2; exit 2 ;;
        *) SOURCES+=("$1") ;;
    esac
    shift
done
if [ ${#SOURCES[@]} -eq 0 ]; then
    SOURCES=(taco_play fractal bc_z droid so100_v1 so100_v2)
    [ "$ALL" = 1 ] && SOURCES+=(so100_v3)
fi

if [ -z "${HF_TOKEN:-}" ] && [ -r "$HOME/.config/open-pi/hf_token" ]; then
    HF_TOKEN="$(cat "$HOME/.config/open-pi/hf_token")"
fi
export HF_TOKEN="${HF_TOKEN:-}"
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_ETAG_TIMEOUT=60 HF_HUB_DOWNLOAD_TIMEOUT=120
export OPI_DATA

log() { echo "[$(date '+%F %T')] $*"; }
# Lowest CPU and disk priority: v1's training and data loading come first.
low() { if command -v ionice >/dev/null; then nice -n 19 ionice -c 3 "$@"; else nice -n 19 "$@"; fi; }
run() { if [ "$DRY" = 1 ]; then echo "+ $*"; else "$@"; fi; }
helper() { uv run -q --no-project --with "$HF_PIN" python "$HERE/fetch_helper.py" "$@"; }
free_gb() { df -Pk "$OPI_DATA" | awk 'NR==2 {print int($4 / 1048576)}'; }
used_gb() { if [ -d "$1" ]; then du -sk "$1" | awk '{print int($1 / 1048576)}'; else echo 0; fi; }

mkdir -p "$RAW" "$STORE"
log "data root $OPI_DATA: $(free_gb) GB free, keeping $RESERVE_GB GB in reserve; sources: ${SOURCES[*]}"

for s in "${SOURCES[@]}"; do
    dest="$RAW/$s"
    IFS=$'\t' read -r repo rev gb < <(helper info "$s")
    if [ -f "$dest/.fetched" ]; then
        log "$s: already downloaded ($repo)"
    else
        have=$(used_gb "$dest"); have=${have:-0}
        need=$(python3 -c "import math; print(max(0, math.ceil($gb * 1.03 - $have)))")
        free=$(free_gb)
        if [ $((free - need)) -lt "$RESERVE_GB" ]; then
            log "$s: needs about $need GB more, $free GB free, reserve $RESERVE_GB GB: stopping here"
            exit 3
        fi
        log "$s: downloading $repo @ ${rev:0:10} (about $gb GB, $have GB already here)"
        mkdir -p "$dest"
        helper includes "$s" > "$dest/.includes"
        args=()
        while IFS= read -r p; do args+=(--include "$p"); done < "$dest/.includes"
        ok=0
        for attempt in 1 2 3 4 5 6; do
            if run low uv run -q --no-project --with "$HF_PIN" hf download "$repo" --repo-type dataset \
                    --revision "$rev" --local-dir "$dest" --max-workers "$DL_WORKERS" "${args[@]}" > "$dest/.download.log" 2>&1; then
                ok=1; break
            fi
            log "$s: download attempt $attempt stopped ($(tail -1 "$dest/.download.log" | cut -c1-200)); retrying in $((attempt * 120)) s"
            sleep $((attempt * 120))
        done
        [ "$ok" = 1 ] || { log "$s: download failed 6 times, see $dest/.download.log"; exit 4; }
        [ "$DRY" = 1 ] && continue
        if ! helper verify "$s" "$dest"; then
            log "$s: files missing or of the wrong size after the download; run again to resume"
            exit 5
        fi
        log "$s: complete, $(used_gb "$dest") GB"
    fi

    if [ "$PACK" = 1 ]; then
        if [ -f "$STORE/$s/meta/stats.json" ]; then
            log "$s: already packed"
        else
            # The packed store can be bigger than the download (Fractal and BC-Z about 3x), so check
            # the room for it first; the reserve keeps v1's checkpoint saves safe.
            case "$s" in taco_play) f=1.8 ;; fractal|bc_z) f=3.3 ;; droid) f=0.9 ;; *) f=0.3 ;; esac
            pneed=$(python3 -c "import math; print(math.ceil($gb * $f))"); free=$(free_gb)
            if [ $((free - pneed)) -lt "$RESERVE_GB" ]; then
                log "$s: packing needs about $pneed GB, $free GB free, reserve $RESERVE_GB GB: stopping here"
                exit 6
            fi
            log "$s: packing with $WORKERS processes (about $pneed GB)"
            run low uv run -q "$HERE/pack_v2.py" --source "$s" --workers "$WORKERS"
            run low uv run -q "$HERE/stats_v2.py" --source "$s"
        fi
        if [ "$DELETE" = 1 ] && [ -f "$STORE/$s/meta/stats.json" ]; then
            read -r bad eps < <(python3 -c "import json; i = json.load(open('$STORE/$s/meta/info.json')); print(i['bad_episodes'], i['episodes'])")
            # Up to 5 bad episodes, or 0.5% of a big source, still lets the raw videos go.
            if [ "$bad" -le 5 ] || [ $((bad * 200)) -le "$eps" ]; then
                log "$s: deleting raw videos ($bad bad episodes; data/ and meta/ stay)"
                if [ "$s" = "${s#so100}" ]; then run rm -rf "$dest/videos"; else run find "$dest" -mindepth 3 -maxdepth 3 -type d -name videos -exec rm -rf {} +; fi
                run touch "$dest/.videos_deleted"
            else
                log "$s: $bad bad episodes, keeping the raw videos for a look"
            fi
        fi
    fi
done
log "done: $(free_gb) GB free"
