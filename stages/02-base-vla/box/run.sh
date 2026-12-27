#!/bin/bash
# One milestone of the v1 chain on a rented GPU machine, per call. box.sh starts it in tmux, so a
# dropped connection does not stop it. Each call stops at its milestone and leaves a marker in the
# state folder ($JOB/state): <key>.done or <key>.failed, with <key>.json, a summary. We look at
# the result and start the next milestone by hand. wait.sh on the laptop waits for the marker.
#
#   run.sh 2a                  stage 2a (2,000 steps), then the gate              key 2a
#   run.sh 2b --to N           plain 2b (RUN_2B) up to step N; again with a larger N
#                              continues the same run                             key 2b-N
#   run.sh video --to N        stage 3: 2b with --video (RUN_3), from the same 2a
#                              checkpoint, seed and data order                    key video-N
#   run.sh eval CKPT [--full] [--ema]  the SimplerEnv eval of a checkpoint: 2b:N, video:N or a path;
#                              quick (4 tasks x 24 layouts) or --full (x 3 seeds); --ema: the
#                              EMA weights saved with them                      key eval-<run>-<N>-quick|full[-ema]
#   run.sh eval CKPT --probe   the stage-2b grasp probe on practice tasks (3 tasks x dev layouts
#                              1000-1023, about 15 min)                          key eval-<run>-<N>-probe[-ema]
#   run.sh eval CKPT --practice [--layouts N] [--seed S]  the practice suite on dev layouts
#                              (8 practice tasks, ids from 1000)                key eval-<run>-<N>-practice[-ema]
#   run.sh rollouts            practice rollouts for stage 5 (not written yet)   key rollouts
#   run.sh bench               30 steps of 2a without and with --compile          key bench
#   run.sh status | summary | stop
#
# Every call first makes sure the machine is ready (key prepare, once): the data restored from
# Hugging Face (hf_backup.py restore and verify), the pinned weights, a GPU check; the simulator
# environment and, if missing, the FAST codes are then built in the background. Training runs
# resume from their checkpoint, here or on the Hub: each run is uploaded to the public run
# repository (cleaned of anything private, see hf_runs.py) every BACKUP_MIN minutes, at the end and when stopped. The state folder goes there too
# (under pipeline/), so a new machine knows what is done.
#
# Safety stops inside a milestone (marker .failed, the reason in the JSON): a loss turns nan or inf
# (the last good checkpoint is kept); the gate fails (2a); a run keeps running out of memory.
# An eval at MIN_SR_FROM steps or more with an overall success below MIN_SR is flagged in its JSON.
#
# Settings: ~/opi-job/job.env (box.sh --set KEY=VALUE writes it), all optional:
#   MODE=full|smoke   smoke: laptop-sized models on the CPU, a tiny restore, a stand-in simulator
#   RUN_2A=s2a-qwen3-1  RUN_2B=s2b-qwen3-1  RUN_3=s2b-video-qwen3-1   MIN_SR=0.05  MIN_SR_FROM=10000
#   MICRO_BATCH= (empty: 64 at 75 GB or more, 32 at 45 GB, 16 at 30 GB)   COMPILE=0   BENCH_STEPS=30
#   CKPT_MIN=30  BACKUP_MIN=30   SETS=...  OPI_DATA=~/open-pi-data  OPI_RUNS_REPO=<user>/open-pi-runs
#   OPI_RUNS_CAP_GB=250  TORCH_INDEX= (empty: the index train.py names)
# The Hugging Face token sits in ~/.config/open-pi/hf_token (mode 600). It is never printed.
set -uo pipefail
JOB="${OPI_JOB_DIR:-$HOME/opi-job}"
STATE="$JOB/state"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
TOKEN_FILE="$HOME/.config/open-pi/hf_token"
PC=stages/00-set-the-table/pipeline-check
export PATH="$HOME/.local/bin:$PATH"

phase() { echo "$1" > "$JOB/phase"; echo "== $(date -u +%FT%TZ) phase $1"; }
note() { echo "== $(date -u +%FT%TZ) $*"; }
tools() { python3 "$HERE/pipeline_tools.py" "$@"; }
hf_runs() { uv run -q --script "$HERE/hf_runs.py" "$@"; }
train() { uv run -q stages/02-base-vla/train.py "$@"; }
is_done() { [ -f "$STATE/$1.done" ]; }
results_step() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['step'])" "$1" 2>/dev/null || echo 0; }

load_env() {
    # shellcheck source=/dev/null
    [ -f "$JOB/job.env" ] && source "$JOB/job.env"
    MODE="${MODE:-full}"
    RUN_2A="${RUN_2A:-s2a-qwen3-1}"; RUN_2B="${RUN_2B:-s2b-qwen3-1}"; RUN_3="${RUN_3:-s2b-video-qwen3-1}"
    S2A_STEPS="${S2A_STEPS:-2000}"; MIN_SR="${MIN_SR:-0.05}"; MIN_SR_FROM="${MIN_SR_FROM:-10000}"
    MICRO_BATCH="${MICRO_BATCH:-}"; COMPILE="${COMPILE:-0}"; BENCH_STEPS="${BENCH_STEPS:-30}"
    CKPT_MIN="${CKPT_MIN:-30}"; BACKUP_MIN="${BACKUP_MIN:-30}"
    SETS="${SETS:-bridge-frames,bridge-grounding,robot-scenes,imagetext-web,fast,fast-codes,bridge-latents}"
    TORCH_INDEX="${TORCH_INDEX:-}"; SESSION_TAG="${SESSION_TAG:-$(date -u +%Y%m%dT%H%M)}"
    export OPI_DATA="${OPI_DATA:-$HOME/open-pi-data}"
    export OPI_PUSH_STATE="$JOB/push-state.json"
    [ -n "${OPI_RUNS_REPO:-}" ] && export OPI_RUNS_REPO
    [ -n "${OPI_RUNS_CAP_GB:-}" ] && export OPI_RUNS_CAP_GB
    if [ "$MODE" = smoke ]; then
        OUTS="$REPO/outputs/smoke"; PAGE="$REPO/outputs/smoke/run-page"; DATA_ROOT="$REPO/outputs/smoke/data"
        S2A_STEPS=8; STATE_ID="test-state-${RUN_2A}"
    else
        OUTS="$REPO/outputs/stage2"; PAGE="$REPO/outputs/run-page"; DATA_ROOT="$OPI_DATA"; STATE_ID=pipeline
    fi
}

# ---------- Hugging Face ----------

push_state() {   # the state folder and the logs, under pipeline/ in the run repository
    hf_runs push --run-id "$STATE_ID" --out "$STATE" --page "$JOB/no-page" \
        --log "$JOB/job.log" "$JOB/restore.log" "$JOB/sim_setup.log" "$JOB/fast_codes.log" \
        --log-prefix "$SESSION_TAG-" > /dev/null 2>&1 || note "state upload failed; the next one retries"
}

backup() {   # $1: run id; more arguments go to hf_runs.py push
    local run="$1"; shift
    hf_runs push --run-id "$run" --out "$OUTS/$run" --page "$PAGE/runs/$run" "$@"
}

PULLED=" "
ensure_pulled() {   # bring a run's saved files from the Hub, once per call (a new machine has none)
    case "$PULLED" in *" $1 "*) return 0 ;; esac
    hf_runs pull --run-id "$1" --out "$OUTS/$1" --page "$PAGE/runs/$1" || { note "pull of $1 failed"; return 1; }
    PULLED="$PULLED$1 "
}

# ---------- Markers ----------

# End this milestone: $1 done or failed, $2 a JSON object (the summary; key, status and time are
# added). Writes <key>.json and <key>.done|failed, uploads the state, and exits.
end_with() {
    local status="$1" json="$2"
    [ -n "${BPID:-}" ] && kill "$BPID" 2>/dev/null
    [ -n "${WPID:-}" ] && kill "$WPID" 2>/dev/null
    BPID=""; WPID=""
    python3 - "$KEY" "$status" "$json" "$STATE/$KEY.json" <<'EOF'
import json, sys, time
key, status, extra, path = sys.argv[1:]
d = dict(key=key, status=status, time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
d.update(json.loads(extra or "{}"))
open(path, "w").write(json.dumps(d) + "\n")
print("== summary:", json.dumps(d))
EOF
    rm -f "$STATE/$KEY.done" "$STATE/$KEY.failed"
    date -u +%FT%TZ > "$STATE/$KEY.$status"
    phase "$KEY-$status"
    rm -f "$JOB/current"
    push_state
    if [ "$MODE" = smoke ] && [ "${KEEP_TEST:-0}" != 1 ] && [ "${SMOKE_LAST:-0}" = 1 ]; then
        local r; for r in "$RUN_2A" "$RUN_2B" "$RUN_3" "$STATE_ID"; do hf_runs delete --path "$r" || true; done
    fi
    exit 0
}

jstr() { python3 -c "import json,sys; print(json.dumps(sys.argv[1]))" "$1"; }   # a shell string as JSON

# ---------- Preparing the machine ----------

detached() {   # start a command in its own session at low priority, so it outlives this call and tmux
    local log="$1"; shift
    local lo=(nice -n 10); command -v ionice >/dev/null && lo+=(ionice -c 3)
    if command -v setsid >/dev/null; then setsid "${lo[@]}" "$@" >> "$log" 2>&1 < /dev/null &
    else nohup "${lo[@]}" "$@" >> "$log" 2>&1 < /dev/null & fi
    echo $!
}

running() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }

prepare() {
    GPU=0
    if nvidia-smi >/dev/null 2>&1; then
        GPU=1
        local cc; cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | cut -d. -f1)
        # The CUDA 12.6 builds that train.py names carry no kernels for the newest cards.
        if [ -z "$TORCH_INDEX" ] && [ "${cc:-0}" -ge 10 ]; then TORCH_INDEX=https://download.pytorch.org/whl/cu130; fi
    elif [ "$MODE" != smoke ]; then
        end_with failed '{"reason": "no GPU visible (nvidia-smi failed)"}'
    fi
    if [ -n "$TORCH_INDEX" ]; then export UV_INDEX="pytorch-cu126=$TORCH_INDEX"; fi
    # The v2 data download hook, at the lowest priority; nothing waits for it.
    if [ -f "$HERE/fetch_v2.sh" ] && ! running "$JOB/fetch_v2.pid"; then
        detached "$JOB/fetch_v2.log" nice -n 19 bash "$HERE/fetch_v2.sh" > "$JOB/fetch_v2.pid"
    fi
    if is_done prepare && [ "$(cat "$STATE/sets" 2>/dev/null)" = "$SETS" ] && { [ "$MODE" = smoke ] || [ -d "$OPI_DATA/datasets/bridge_jpeg" ]; }; then
        PY=$(uv python find --script stages/02-base-vla/train.py 2>/dev/null) || PY=""
        [ -x "$PY" ] && return 0
    fi
    phase prepare
    nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader 2>/dev/null
    [ -n "$TORCH_INDEX" ] && note "torch from $TORCH_INDEX"
    local rpid
    if [ "$MODE" = smoke ]; then
        hf_runs restore --data-root "$OPI_DATA" --mix 2a --tiny --headroom-gb 5 > "$JOB/restore.log" 2>&1 &
        rpid=$!
    else
        local known
        known=$(python3 -c "
import sys; sys.path.insert(0, 'stages/00-set-the-table/data'); import hf_backup as H
print(','.join(n for n in sys.argv[1].split(',') if n in H.BY_NAME))" "$SETS")
        note "restore sets: $known"
        ( uv run -q stages/00-set-the-table/data/hf_backup.py restore --sets "$known" \
            && uv run -q stages/00-set-the-table/data/hf_backup.py verify --sets "$known" --report "$JOB/verify.json" \
            && python3 -c "
import json, sys
bad = [r for r in json.load(open(sys.argv[1])) if r['only_on_hub'] or r['missing'] or r['size_mismatch']]
for r in bad: print('verify:', r['set'], r['status'], 'only on hub', r['only_on_hub'], r['missing_examples'][:2], r['mismatch_examples'][:2])
sys.exit(1 if any(r['only_on_hub'] for r in bad) else 0)" "$JOB/verify.json" ) > "$JOB/restore.log" 2>&1 &
        rpid=$!
        # The download prints little; a line every 5 minutes with the size so far shows progress.
        ( last=""; while kill -0 "$rpid" 2>/dev/null; do sleep 300
              now=$(du -sh "$OPI_DATA" 2>/dev/null | cut -f1); [ "$now" != "$last" ] && note "restore: $now so far"; last="$now"
          done ) &
    fi
    local ok=1
    train --stage 2a --lm qwen3 --fetch || ok=0
    if [ "$ok" = 1 ]; then
        PY=$(uv python find --script stages/02-base-vla/train.py)
        "$PY" -c "
import torch
print('torch', torch.__version__, '| cuda', torch.cuda.is_available())
if $GPU:
    x = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)
    torch.cuda.synchronize()
    import time; t = time.time()
    for _ in range(20): y = x @ x
    torch.cuda.synchronize()
    print(f'GPU check: {torch.cuda.get_device_name()}, bf16 matmul {20 * 2 * 4096**3 / (time.time() - t) / 1e12:.0f} TFLOP/s')
" || ok=0
    fi
    if [ "$ok" = 0 ]; then
        kill "$rpid" 2>/dev/null
        end_with failed '{"reason": "the Python environment, the weights or the GPU check failed (see job.log)"}'
    fi
    wait "$rpid"; local rc=$?
    cat "$JOB/restore.log"
    [ "$rc" = 0 ] || end_with failed '{"reason": "the data restore or its check failed (see restore.log)"}'
    echo "$SETS" > "$STATE/sets"
    date -u +%FT%TZ > "$STATE/prepare.done"
    push_state
    note "the machine is ready"
}

background_builds() {   # the simulator environment and the FAST codes, if missing, outliving this call
    [ "$MODE" = smoke ] && return 0
    if [ "$(cat "$JOB/sim_setup.rc" 2>/dev/null)" != 0 ] && ! running "$JOB/sim_setup.pid"; then
        note "building the simulator environment in the background (sim_setup.log)"
        detached "$JOB/sim_setup.log" bash -c "bash $PC/setup.sh --steps clone,venv,overlay,ycb; echo \$? > $JOB/sim_setup.rc" > "$JOB/sim_setup.pid"
    fi
    if [ ! -f "$OPI_DATA/derived/fast_codes/.complete" ] && [ ! -d "$OPI_DATA/derived/fast_codes" ] && ! running "$JOB/fast_codes.pid"; then
        note "building the FAST codes in the background (fast_codes.log)"
        detached "$JOB/fast_codes.log" uv run -q stages/02-base-vla/fast_codes.py build --workers 4 > "$JOB/fast_codes.pid"
    fi
}

pick_micro_batch() {
    # The batch is 256, so the micro-batch must divide it. Measured earlier: 64 fits in about
    # 71 GB and 32 in a 48 GB card (43.5 GB peak); below that we take 16.
    [ -n "$MICRO_BATCH" ] && { echo "$MICRO_BATCH"; return; }
    local mib
    mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    if [ "$mib" -ge 75000 ]; then echo 64
    elif [ "$mib" -ge 45000 ]; then echo 32
    elif [ "$mib" -ge 30000 ]; then echo 16
    else echo 0; fi
}

# ---------- Training ----------

# Train run $1 up to step $2 (the rest goes to train.py), resuming from the Hub. Uploads every
# BACKUP_MIN minutes; a watcher kills the trainer if a loss turns nan or inf (the last good
# checkpoint stays). On running out of memory it resumes with half the micro-batch.
# Sets TRAIN_WHY and returns 0 when the run has reached the step.
train_to() {
    local run="$1" steps="$2"; shift 2
    local out="$OUTS/$run" tag; tag=$(printf "%06d" "$steps")
    TRAIN_WHY=""
    ensure_pulled "$run" || { TRAIN_WHY="could not bring $run from the Hub"; return 1; }
    if [ -f "$out/results.json" ] && [ "$(results_step "$out/results.json")" -ge "$steps" ]; then
        note "$run is already at step $(results_step "$out/results.json")"
        return 0
    fi
    ( while sleep $((BACKUP_MIN * 60)); do backup "$run" || note "backup failed; the next one retries"; done ) &
    BPID=$!
    local mb="$MB" attempt start trc=1
    local more=(); [ -f "$out/results.json" ] && more=(--allow-more-steps)      # finished at a smaller N: a larger --steps is meant, and nothing else
    for attempt in 1 2 3; do
        local mbarg=(); [ "$MODE" = smoke ] || mbarg=(--micro-batch "$mb")
        note "train $run to step $steps, attempt $attempt, micro-batch ${mb:-smoke}"
        start=$(wc -c < "$JOB/job.log" 2>/dev/null || echo 0)
        rm -f "$JOB/nan"
        # uv itself in the background (not a shell function), so $! is uv, which passes signals on.
        uv run -q stages/02-base-vla/train.py --run-id "$run" --steps "$steps" "$@" "${mbarg[@]}" "${more[@]}" &
        TPID=$!
        ( while sleep 60; do
              if tools nan "$JOB/job.log" "$start"; then
                  touch "$JOB/nan"; pkill -KILL -P "$TPID" 2>/dev/null; kill -KILL "$TPID" 2>/dev/null; exit 0
              fi
          done ) &
        WPID=$!
        wait "$TPID"; trc=$?
        while kill -0 "$TPID" 2>/dev/null; do wait "$TPID"; trc=$?; done   # a trapped signal interrupts wait
        kill "$WPID" 2>/dev/null; WPID=""; TPID=""
        note "train $run exit $trc"
        if [ -f "$JOB/nan" ] || tools nan "$JOB/job.log" "$start"; then
            touch "$JOB/nan"
            TRAIN_WHY="a loss turned nan or inf: $(grep -aiE '^step .*\b(nan|inf)\b' < <(tail -c +"$((start + 1))" "$JOB/job.log") | head -1 | cut -c1-160)"
            break
        fi
        if [ "$trc" = 0 ] || [ "$STOP" = 1 ]; then break; fi
        if [ "$MODE" != smoke ] && grep -q "OutOfMemoryError\|CUDA out of memory" < <(tail -c +"$((start + 1))" "$JOB/job.log"); then
            mb=$((mb / 2)); note "out of memory: resuming with micro-batch $mb"
            TRAIN_WHY="out of memory down to micro-batch $mb"
            [ "$mb" -ge 4 ] && continue
        fi
        [ -z "$TRAIN_WHY" ] && TRAIN_WHY="train.py exit $trc (see job.log)"
        break
    done
    kill "$BPID" 2>/dev/null; BPID=""
    local reached=0
    if [ ! -f "$JOB/nan" ] && [ -f "$out/results.json" ] \
            && [ "$(results_step "$out/results.json")" -ge "$steps" ]; then
        reached=1; TRAIN_WHY=""
        # The weights at this step in bfloat16, for the eval-step copies on the Hub (half the size).
        local src="$out/final-step$tag.pt"; [ -f "$src" ] || src="$out/final.pt"
        [ "$MODE" = smoke ] || "$PY" "$HERE/pipeline_tools.py" bf16 "$src" "$out/eval-ckpt/step$tag.bf16.pt" || note "bf16 copy failed"
    elif [ "$STOP" = 1 ] && [ -z "$TRAIN_WHY" ]; then
        TRAIN_WHY="stopped on request at step $(grep -a '^step ' "$JOB/job.log" | tail -1 | awk '{print $2}'); run the same command to resume"
    fi
    local big=(); [ "$reached" = 1 ] && big=(--big)
    backup "$run" "${big[@]}" || { sleep 60; backup "$run" "${big[@]}"; } || note "upload of $run failed"
    [ "$reached" = 1 ]
}

train_summary() {   # $1 run, $2 target step: a JSON object for the marker
    local out="$OUTS/$1"
    python3 - "$1" "$2" "$out" "$JOB/job.log" <<'EOF'
import json, sys
from pathlib import Path
run, target, out, log = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
d = dict(run=run, target_step=target)
if (out / "results.json").exists():
    r = json.loads((out / "results.json").read_text())
    d.update(step=r.get("step"), hours=r.get("hours"))
tag = f"{target:06d}"
for name in (f"final-step{tag}.pt", "final.pt"):
    if (out / name).exists():
        d.update(weights=str(out / name), weights_gb=round((out / name).stat().st_size / 1e9, 2))
        break
if (out / "ckpt" / "latest.pt").exists():
    d["latest_gb"] = round((out / "ckpt" / "latest.pt").stat().st_size / 1e9, 2)
elif (out / "ckpt" / "sharded").is_dir():      # train.py --gpus N: one file per GPU
    d["latest_gb"] = round(sum(f.stat().st_size for f in (out / "ckpt" / "sharded").iterdir()) / 1e9, 2)
lines = [l for l in Path(log).read_text(errors="replace").splitlines() if l.startswith("step ")]
if lines:
    d["last_log"] = lines[-1][:240]
vals = [l for l in Path(log).read_text(errors="replace").splitlines() if l.startswith("[val ")]
if vals:
    d["last_val"] = vals[-1][:240]
print(json.dumps(d))
EOF
}

milestone_train() {   # $1 key prefix (2b or video), $2 run, $3 target step; the rest goes to train.py
    local name="$1" run="$2" steps="$3"; shift 3
    if [ ! -f "$OUTS/$RUN_2A/final.pt" ]; then ensure_pulled "$RUN_2A" || true; fi
    [ -f "$OUTS/$RUN_2A/final.pt" ] || end_with failed "{\"reason\": \"no $RUN_2A final.pt here or on the Hub; run 2a first\"}"
    if [ "$(tools gate "$OUTS/$RUN_2A" | cut -f1)" != pass ] && [ "${FORCE:-0}" != 1 ] && [ "$MODE" != smoke ]; then
        end_with failed "{\"reason\": \"the 2a gate has not passed; --force overrides\", \"gate\": $(jstr "$(tools gate "$OUTS/$RUN_2A" | cut -f2)")}"
    fi
    if [ "$MODE" != smoke ] && running "$JOB/fast_codes.pid"; then
        note "waiting for the FAST codes"
        while running "$JOB/fast_codes.pid"; do sleep 30; done
    fi
    phase "$KEY"
    train_to "$run" "$steps" --stage 2b --init "$OUTS/$RUN_2A/final.pt" "${COMMON[@]}" "$@"
    local rc=$? sum; sum=$(train_summary "$run" "$steps")
    if [ "$rc" = 0 ]; then end_with "done" "$sum"; fi
    end_with failed "$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); d['reason']=sys.argv[2]; print(json.dumps(d))" "$sum" "$TRAIN_WHY")"
}

# ---------- Milestones ----------

cmd_2a() {
    phase 2a
    train_to "$RUN_2A" "$S2A_STEPS" --stage 2a "${COMMON[@]}"
    local rc=$? sum; sum=$(train_summary "$RUN_2A" "$S2A_STEPS")
    [ "$rc" = 0 ] || end_with failed "$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); d['reason']=sys.argv[2]; print(json.dumps(d))" "$sum" "$TRAIN_WHY")"
    phase gate
    local g; g=$(tools gate "$OUTS/$RUN_2A")
    if [ "$(echo "$g" | cut -f1)" = none ]; then
        local gx=(); [ "$MODE" = smoke ] && gx=(--data-root "$DATA_ROOT" --page-out "$PAGE" --no-fail-exit)
        uv run -q stages/02-base-vla/gate.py --ckpt "$OUTS/$RUN_2A/final.pt" --run-id "$RUN_2A" "${gx[@]}"
        g=$(tools gate "$OUTS/$RUN_2A")
        backup "$RUN_2A" || note "upload of the gate result failed"
    fi
    local verdict; verdict=$(echo "$g" | cut -f1)
    sum=$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); d.update(gate=sys.argv[2], gate_summary=sys.argv[3]); print(json.dumps(d))" \
        "$sum" "$verdict" "$(echo "$g" | cut -f2)")
    case "$verdict" in
        pass) end_with "done" "$sum" ;;
        fail) [ "$MODE" = smoke ] && end_with "done" "$sum"
              end_with failed "$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); d['reason']='the gate failed; 2b should not start'; print(json.dumps(d))" "$sum")" ;;
        *) end_with failed "$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); d['reason']='the gate gave no result (see job.log)'; print(json.dumps(d))" "$sum")" ;;
    esac
}

cmd_eval() {   # $1 a checkpoint: 2b:N, video:N or a path; $2 optional --full; more arguments go to sim_client.py
    local spec="$1"; shift
    local kind=quick extra=() ema=()
    while [ $# -gt 0 ]; do case "$1" in
        --full) kind=full; extra+=(--full) ;;
        --ema) ema=(--ema) ;;
        --probe) kind=probe; extra+=(--suite practice --probe) ;;
        --practice) kind=practice; extra+=(--suite practice) ;;
        *) extra+=("$1") ;;
    esac; shift; done
    [ "${#ema[@]}" -gt 0 ] && kind="$kind-ema"
    local run step ck
    case "$spec" in
        2b:*|video:*)
            run="$RUN_2B"; [ "${spec%%:*}" = video ] && run="$RUN_3"
            step="${spec#*:}"; [[ "$step" =~ ^[0-9]+$ ]] || end_with failed '{"reason": "the step after the colon must be a number"}'
            ensure_pulled "$run" || true
            local out="$OUTS/$run" tag; tag=$(printf "%06d" "$step")
            ck="$out/final-step$tag.pt"
            if [ ! -f "$ck" ]; then
                if [ -f "$out/final.pt" ] && [ "$(results_step "$out/results.json")" = "$step" ]; then ck="$out/final.pt"
                else ck="$out/eval-ckpt/step$tag.bf16.pt"; fi
            fi
            if [ ! -f "$ck" ]; then   # an eval-step copy on the Hub (pull leaves these out)
                hf_runs get --path "$run/out/eval-ckpt/step$tag.bf16.pt" --dest "$ck" || true
            fi ;;
        *)
            ck="$spec"; run=$(basename "$(dirname "$ck")"); [ "$run" = ckpt ] && run=$(basename "$(dirname "$(dirname "$ck")")")
            step="" ;;
    esac
    [ -f "$ck" ] || end_with failed "{\"reason\": $(jstr "no checkpoint at $ck")}"
    local dir; dir="$OUTS/$run/sim/$(basename "$ck" .pt)-$kind"
    [ -n "$step" ] && dir="$OUTS/$run/sim/step$(printf "%06d" "$step")-$kind"
    phase "$KEY"
    note "eval $run ($kind) from $ck"
    local rc=0
    if [ "$MODE" = smoke ]; then
        SMOKE_SERVER_ARGS="${ema[*]:-}"
        smoke_eval "$ck" --run-id "$run" --out "$dir" "${extra[@]}" || rc=$?
    else
        if running "$JOB/sim_setup.pid"; then note "waiting for the simulator setup"; while running "$JOB/sim_setup.pid"; do sleep 30; done; fi
        local setup=(); [ "$(cat "$JOB/sim_setup.rc" 2>/dev/null)" = 0 ] || setup=(--setup)
        bash stages/02-base-vla/sim_eval.sh "${setup[@]}" "${ema[@]}" "$ck" --run-id "$run" --out "$dir" "${extra[@]}" || rc=$?
        [ "${#setup[@]}" -gt 0 ] && [ "$rc" = 0 ] && echo 0 > "$JOB/sim_setup.rc"
    fi
    if [ "$rc" != 0 ] || [ ! -f "$dir/results.json" ]; then
        end_with failed "{\"reason\": \"the eval failed (exit $rc; see job.log)\", \"run\": \"$run\", \"ckpt\": $(jstr "$ck")}"
    fi
    local line; line=$(tools eval "$dir/results.json" "$( [ "$run" = "$RUN_3" ] && echo video || echo 2b)" "$run" "${step:-0}" "$kind")
    echo "$line" >> "$STATE/evals.jsonl"
    backup "$run" || note "upload of the eval failed"
    line=$(python3 -c "
import json, sys
d = json.loads(sys.argv[1]); d['ckpt'] = sys.argv[2]; d['out'] = sys.argv[3]
d['below_min_sr'] = bool(d['step'] >= int(sys.argv[5]) and d['overall'] < float(sys.argv[4]))
print(json.dumps(d))" "$line" "$ck" "$dir" "$MIN_SR" "$MIN_SR_FROM")
    end_with "done" "$line"
}

smoke_eval() {   # the laptop test: the policy server and the client with stage 1's drawn stand-in
    local ck="$1"; shift
    local port=$((21000 + $$ % 1000)) log="$JOB/smoke-server.log"
    uv run -q stages/02-base-vla/sim_server.py --ckpt "$ck" ${SMOKE_SERVER_ARGS:-} --port "$port" --stats "$DATA_ROOT/datasets/bridge_jpeg/meta/stats.json" > "$log" 2>&1 &
    local spid=$! rc=0
    # the stand-in runs one task for two episodes: a test task, or a practice task for the practice suite
    local pick=(--tasks widowx_carrot_on_plate --episodes 2)
    if [[ " $* " == *" --probe "* ]]; then pick=()
    elif [[ " $* " == *" --suite practice "* ]]; then pick=(--tasks practice_strawberry_in_bowl --episodes 2); fi
    uv run -q --no-project --python 3.12 --with "torch==2.14.1" --with "torchvision==0.29.1" --with "numpy==2.5.5" \
        --with "pillow==13.0.0" --with opencv-python-headless --with transforms3d --with imageio --with "pyarrow==26.0.1" \
        python stages/02-base-vla/sim_client.py --server "http://127.0.0.1:$port" --wait 600 --dry-run \
        ${pick[@]+"${pick[@]}"} --videos none --no-page "$@" || rc=$?
    pkill -P "$spid" 2>/dev/null; kill "$spid" 2>/dev/null
    [ "$rc" = 0 ] || sed 's/^/[server] /' "$log" | tail -20
    return "$rc"
}

cmd_bench() {   # BENCH_STEPS steps of 2a with the language model training from step 0, without and with --compile
    local name flags dir start
    phase bench
    mkdir -p "$JOB/bench"
    for name in eager compile; do
        flags=(); [ "$name" = compile ] && flags=(--compile)
        dir="$JOB/bench/$name"
        rm -rf "$dir"
        note "bench 2a $name: $BENCH_STEPS steps, micro-batch $MB"
        start=$(wc -c < "$JOB/job.log")
        train --stage 2a --lm qwen3 --run-id "bench-2a-$name" --out "$dir" --page-out "$JOB/bench/page" --no-publish \
            --steps "$BENCH_STEPS" --freeze-steps 0 --ramp-steps 5 --no-baseline --val-every 0 --gate-every 0 \
            --log-every 5 --ckpt-every-min 100000 --micro-batch "$MB" "${flags[@]}"
        note "bench $name exit $?"
        tail -c +"$((start + 1))" "$JOB/job.log" > "$dir.log"
        rm -rf "$dir"    # the checkpoints of a timing run are of no use
        [ "$STOP" = 1 ] && end_with failed '{"reason": "stopped on request"}'
    done
    local sum; sum=$(python3 - "$JOB/bench" "$MB" <<'EOF'
import json, re, sys
from pathlib import Path
d = dict(micro_batch=int(sys.argv[2]))
for name in ("eager", "compile"):
    f = Path(sys.argv[1]) / f"{name}.log"
    rows = [l for l in f.read_text(errors="replace").splitlines() if l.startswith("step ")] if f.exists() else []
    sps = [float(m.group(1)) for l in rows if (m := re.search(r"([\d.]+) samples/s", l))]
    peak = [float(m.group(1)) for l in rows if (m := re.search(r"peak ([\d.]+) GiB", l))]
    last = sps[-3:]
    d[name] = dict(samples_per_s=round(sum(last) / len(last), 1) if last else None, first_log=sps[0] if sps else None,
                   peak_gib=max(peak) if peak else None, logs=len(rows))
print(json.dumps(d))
EOF
)
    end_with "done" "$sum"
}

# ---------- Entry ----------

cmd_milestone() {
    mkdir -p "$JOB" "$STATE"
    load_env
    if running "$JOB/pid"; then echo "run.sh: another milestone is running (pid $(cat "$JOB/pid"))" >&2; exit 1; fi
    echo $$ > "$JOB/pid"
    STOP=0; TPID=""; BPID=""; WPID=""; PY=python3
    trap 'STOP=1; note "stop requested"; [ -n "$TPID" ] && kill -USR1 "$TPID" 2>/dev/null' TERM USR1 INT HUP
    cd "$REPO" || exit 1
    local what="$1"; shift
    local to="" force=0 args=()
    while [ $# -gt 0 ]; do
        case "$1" in
            --to) to="$2"; shift ;;
            --force) force=1 ;;
            *) args+=("$1") ;;
        esac
        shift
    done
    FORCE="$force"
    case "$what" in
        2a) KEY=2a ;;
        2b|video) [[ "$to" =~ ^[0-9]+$ ]] || { echo "run.sh $what needs --to STEPS" >&2; exit 2; }; KEY="$what-$to" ;;
        eval) [ "${#args[@]}" -ge 1 ] || { echo "run.sh eval needs a checkpoint (2b:N, video:N or a path)" >&2; exit 2; }
              local k=quick e=""; for a in "${args[@]}"; do case "$a" in --full) k=full ;; --probe) k=probe ;; --practice) k=practice ;; --ema) e=-ema ;; esac; done
              KEY="eval-$(echo "${args[0]}" | tr ':/' '--' | sed 's/^-*//' | cut -c1-80)-$k$e" ;;
        bench|rollouts) KEY="$what" ;;
        *) echo "run.sh: unknown milestone $what" >&2; exit 2 ;;
    esac
    echo "$KEY" > "$JOB/current"
    rm -f "$STATE/$KEY.done" "$STATE/$KEY.failed"
    note "== milestone $KEY | mode $MODE | ref $(git rev-parse --short HEAD) | data $DATA_ROOT"
    [ -s "$TOKEN_FILE" ] || end_with failed '{"reason": "no Hugging Face token (box.sh setup copies it)"}'
    HF_TOKEN="$(cat "$TOKEN_FILE")"; export HF_TOKEN
    [ -s "$HOME/.config/open-pi/private-patterns.txt" ] \
        || note "WARNING: no private pattern file (box.sh setup copies it); no logs or metrics will be uploaded"
    export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_XET_HIGH_PERFORMANCE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        TOKENIZERS_PARALLELISM=false
    command -v uv >/dev/null || end_with failed '{"reason": "no uv (run box.sh setup)"}'
    mkdir -p "$OPI_DATA"
    # Checkpoints go under outputs/. If the data folder sits on another, larger disk than the repo,
    # keep them there too.
    if [ ! -e "$REPO/outputs" ] && [ "$(df -P "$OPI_DATA" | awk 'NR==2{print $1}')" != "$(df -P "$REPO" | awk 'NR==2{print $1}')" ]; then
        mkdir -p "$(dirname "$OPI_DATA")/open-pi-outputs"
        ln -s "$(dirname "$OPI_DATA")/open-pi-outputs" "$REPO/outputs"
        note "outputs/ -> $(dirname "$OPI_DATA")/open-pi-outputs"
    fi
    # What an earlier machine did, if this one is new (markers, summaries, evals).
    [ -f "$STATE/prepare.done" ] || hf_runs pull --run-id "$STATE_ID" --out "$STATE" --page "$JOB/no-page" > /dev/null 2>&1 || true
    rm -f "$STATE/$KEY.done" "$STATE/$KEY.failed"

    prepare
    background_builds
    MB=""; [ "$MODE" = smoke ] || MB=$(pick_micro_batch)
    [ "$MODE" = smoke ] || [ "${MB:-0}" -gt 0 ] || end_with failed '{"reason": "the card has too little memory"}'
    COMMON=(--lm qwen3 --ckpt-every-min "$CKPT_MIN")
    if [ "$MODE" = smoke ]; then COMMON+=(--smoke); else COMMON+=(--no-publish); fi
    [ "$COMPILE" = 1 ] && COMMON+=(--compile)

    case "$what" in
        2a) cmd_2a ;;
        2b) milestone_train 2b "$RUN_2B" "$to" "${args[@]}" ;;
        video) milestone_train video "$RUN_3" "$to" --video "${args[@]}" ;;
        eval) cmd_eval "${args[@]}" ;;
        bench) [ "$MODE" = smoke ] && end_with failed '{"reason": "no bench in smoke mode"}'; cmd_bench ;;
        rollouts)
            # TODO(stage 5): practice rollouts of the final v1 models. The practice tasks exist
            # (practice_tasks.py; sim_client.py --suite practice --layout-start 1100 runs them on
            # rollout layouts), but the collector that saves what the value expert trains on
            # (frames, actions, success labels) is not written, so this milestone ends rather than guess.
            end_with failed '{"reason": "not written yet: the rollout collector for stage 5 (the practice tasks exist: sim_client.py --suite practice --layout-start 1100)", "todo": true}' ;;
    esac
}

cmd_status() {
    load_env
    local key; key=$(cat "$JOB/current" 2>/dev/null)
    echo "current=${key:-none}"
    echo "phase=$(cat "$JOB/phase" 2>/dev/null || echo none)"
    local alive=0; [ -f "$JOB/pid" ] && kill -0 "$(cat "$JOB/pid")" 2>/dev/null && alive=1
    echo "alive=$alive"
    if nvidia-smi >/dev/null 2>&1; then
        echo "gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader | head -1)"
    fi
    echo "disk=$(df -h "$OPI_DATA" 2>/dev/null | awk 'NR==2{print $4 " free of " $2}')"
    echo "log_age_s=$(( $(date +%s) - $(stat -c %Y "$JOB/job.log" 2>/dev/null || stat -f %m "$JOB/job.log" 2>/dev/null || date +%s) ))"
    echo "step=$(grep -a '^step ' "$JOB/job.log" 2>/dev/null | tail -1 | cut -c1-200)"
    echo "last=$(grep -av '^ *$' "$JOB/job.log" 2>/dev/null | tail -1 | cut -c1-200)"
    local m list=""; for m in "$STATE"/*.done "$STATE"/*.failed; do [ -e "$m" ] && list+="${m##*/} "; done
    echo "markers=$list"
    echo "background=sim_setup:$(running "$JOB/sim_setup.pid" && echo running || cat "$JOB/sim_setup.rc" 2>/dev/null || echo -) fast_codes:$(running "$JOB/fast_codes.pid" && echo running || echo -)"
    return 0
}

cmd_summary() {
    load_env
    local f; for f in "$STATE"/*.json; do [ -e "$f" ] && cat "$f"; done
    [ -f "$STATE/evals.jsonl" ] && { echo "evals:"; cat "$STATE/evals.jsonl"; }
    return 0
}

cmd_stop() {
    if [ -f "$JOB/pid" ] && kill -TERM "$(cat "$JOB/pid")" 2>/dev/null; then
        echo "asked the milestone to stop: it saves a checkpoint, uploads it and ends; the same command resumes"
    else
        echo "nothing running"
    fi
}

case "${1:-}" in
    2a|2b|video|eval|bench|rollouts) cmd_milestone "$@" ;;
    status) cmd_status ;;
    summary) cmd_summary ;;
    stop) cmd_stop ;;
    *) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
esac
