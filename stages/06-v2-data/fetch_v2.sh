#!/usr/bin/env bash
# Download the v2 robot data to the box at low priority, beside the running v1 job, and
# optionally pack each source as soon as it is complete (docs/pilots/2026-12-21-v2-data.md).
#
#   stages/06-v2-data/fetch_v2.sh [options] [SOURCE ...]
#
# Sources, in the default order (small first, so early failures show early):
#   taco_play fractal bc_z droid so100_v1 so100_v2        and so100_v3 only when named or with --all
# Real failures for stage 5 (docs/pilots/2026-12-21-real-failures.md), only when named:
#   droid_fail   packed from droid's download (with --pack, right after droid and before its videos go)
#   soar_fail    SOAR's RLDS failure split (soar.py), never redistributed
# Tier-1 sets (tier1.py), only when named:
#   molmoact_household molmoact_tabletop fmb hydra armnetbench
#   armnetbench_fail   packed from armnetbench's download (name it after armnetbench)
#   roboarena_fail     RoboArena's failures (roboarena.py: metadata stripped on arrival, safe unpickling)
# Options:
#   --all               also so100_v3 (212 GB)
#   --reserve-gb N      always leave N GB free on the data disk (default 400: v1 data, checkpoints and saves)
#   --pack              after a source is complete, pack it (pack_v2.py) and build its statistics
#   --delete-videos     after packing passes, delete the source's raw main-camera videos (keeps data/ and
#                       meta/); never touches raw/v2/<source>/wrist/ (fetch_wrist.py), which is never deleted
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

pack_one() {   # pack_one SOURCE GB_RAW FACTOR: pack and build statistics if there is room
    local s="$1" gb="$2" f="$3" pneed free
    if [ -f "$STORE/$s/meta/stats.json" ]; then log "$s: already packed"; return 0; fi
    pneed=$(python3 -c "import math; print(math.ceil($gb * $f))"); free=$(free_gb)
    if [ $((free - pneed)) -lt "$RESERVE_GB" ]; then
        log "$s: packing needs about $pneed GB, $free GB free, reserve $RESERVE_GB GB: stopping here"
        exit 6
    fi
    log "$s: packing with $WORKERS processes (about $pneed GB)"
    local extra=()
    # droid_fail: $DROID_TASK_MAP names instructions for the failures that have none (the note, section 3)
    [ "$s" = droid_fail ] && [ -n "${DROID_TASK_MAP:-}" ] && extra=(--task-map "$DROID_TASK_MAP")
    run low uv run -q "$HERE/pack_v2.py" --source "$s" --workers "$WORKERS" ${extra[@]+"${extra[@]}"}
    run low uv run -q "$HERE/stats_v2.py" --source "$s"
}

for s in "${SOURCES[@]}"; do
    if [ "$s" = droid_fail ]; then      # no download of its own: droid's raw folder
        if [ "$PACK" = 1 ] && [ ! -f "$STORE/droid_fail/meta/stats.json" ]; then
            if [ -f "$RAW/droid/.videos_deleted" ]; then
                log "droid_fail: droid's raw videos were deleted after packing; download droid again first"; exit 7
            fi
            [ -f "$RAW/droid/.fetched" ] || { log "droid_fail: droid is not downloaded yet"; exit 7; }
            pack_one droid_fail 167.5 0.15
        fi
        continue
    fi
    if [ "$s" = armnetbench_fail ]; then      # no download of its own: armnetbench's raw folder
        if [ "$PACK" = 1 ] && [ ! -f "$STORE/armnetbench_fail/meta/stats.json" ]; then
            [ -f "$RAW/armnetbench/.videos_deleted" ] && { log "armnetbench_fail: armnetbench's raw videos were deleted; download it again first"; exit 7; }
            [ -f "$RAW/armnetbench/.fetched" ] || { log "armnetbench_fail: armnetbench is not downloaded yet"; exit 7; }
            pack_one armnetbench_fail 17.4 0.6
        fi
        continue
    fi
    if [ "$s" = roboarena_fail ]; then        # RoboArena's failures: stripped index, then NPZ and one video each
        dest="$RAW/roboarena_fail"
        if [ ! -f "$dest/.fetched" ]; then
            need=$(helper info roboarena_fail | cut -f3); need=${need%.*}; free=$(free_gb)
            if [ $((free - need - 1)) -lt "$RESERVE_GB" ]; then
                log "roboarena_fail: needs about $need GB, $free GB free, reserve $RESERVE_GB GB: stopping here"; exit 3
            fi
            log "roboarena_fail: fetching the failures (about $need GB)"
            run low uv run -q "$HERE/roboarena.py" fetch --out "$dest" --workers "$DL_WORKERS" || { log "roboarena_fail: fetch stopped; run again to resume"; exit 4; }
        fi
        [ "$PACK" = 1 ] && pack_one roboarena_fail "$(helper info roboarena_fail | cut -f3)" 1.0
        if [ "$DELETE" = 1 ] && [ -f "$STORE/roboarena_fail/meta/stats.json" ]; then
            log "roboarena_fail: deleting the raw videos (index and NPZ stay)"; run find "$dest/evaluation_sessions" -name '*.mp4' -delete; run touch "$dest/.videos_deleted"
        fi
        continue
    fi
    if [ "$s" = soar_fail ]; then       # SOAR's RLDS failure split from the RAIL server, resumable
        dest="$RAW/soar_fail"
        if [ ! -f "$dest/.fetched" ]; then
            need=$(helper info soar_fail | cut -f3); need=$(( ${need%.*} / 2 + 1 )); free=$(free_gb)   # compacted as it lands
            if [ $((free - need - 1)) -lt "$RESERVE_GB" ]; then
                log "soar_fail: needs about $need GB, $free GB free, reserve $RESERVE_GB GB: stopping here"; exit 3
            fi
            log "soar_fail: downloading SOAR's failure split (about $need GB)"
            run low uv run -q --no-project --with numpy==2.5.5 python "$HERE/soar.py" fetch --out "$dest" || { log "soar_fail: download stopped; run again to resume"; exit 4; }
        fi
        [ "$PACK" = 1 ] && pack_one soar_fail "$(helper info soar_fail | cut -f3)" 0.5
        if [ "$DELETE" = 1 ] && [ -f "$STORE/soar_fail/meta/stats.json" ]; then
            log "soar_fail: deleting the raw RLDS files (the packed store stays)"; run rm -rf "$dest/rlds"; run touch "$dest/.videos_deleted"
        fi
        continue
    fi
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
        # The packed store can be bigger than the download (Fractal and BC-Z about 3x), so check
        # the room for it first; the reserve keeps v1's checkpoint saves safe.
        case "$s" in taco_play) f=1.8 ;; fractal|bc_z) f=3.3 ;; droid) f=0.9 ;; fmb|hydra) f=3.0 ;; molmoact_*|armnetbench) f=0.6 ;; *) f=0.3 ;; esac
        pack_one "$s" "$gb" "$f"
        # DROID's failures come from the same videos: pack them before the videos can go.
        if [ "$s" = droid ] && printf '%s\n' "${SOURCES[@]}" | grep -qx droid_fail; then
            pack_one droid_fail "$gb" 0.15
        fi
        # The same for ArmnetBench's failures.
        if [ "$s" = armnetbench ] && printf '%s\n' "${SOURCES[@]}" | grep -qx armnetbench_fail; then
            pack_one armnetbench_fail "$gb" 0.6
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
