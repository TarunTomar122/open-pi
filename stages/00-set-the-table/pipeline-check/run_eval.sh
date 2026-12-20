#!/usr/bin/env bash
# Run open-pi-zero's own evaluation script, unmodified, on one standard Bridge task, with the
# settings of its published Bridge run (open-pi-zero slurm/eval_simpler_bridge.sh at the pinned
# commit): 240 episodes (24 starting states x 10 trials), seed 42, 4 predicted and 4 executed
# actions, 10 flow steps, fp32, torch.compile on, a video of every episode.
#
# Usage: bash run_eval.sh TASK [--run-id ID] [--episodes N] [--no-compile] [--skip-preflight]
#                              [--print-config]
#   TASK            one of widowx_carrot_on_plate, widowx_put_eggplant_in_basket,
#                   widowx_spoon_on_towel, widowx_stack_cube
#   --run-id ID     results go to $OPI_PC_OUT/ID/TASK (default: a timestamp)
#   --episodes N    fewer episodes for a smoke test (default 240, the published number)
#   --no-compile    turn torch.compile off (a deviation from the published run; noted in meta.json)
#   --print-config  print the resolved Hydra config and exit, without a GPU (checks the arguments)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

TASK="${1:-}"; shift || true
RUN_ID="$(date +%Y%m%d-%H%M%S)"; EPISODES=240; COMPILE=True; PREFLIGHT=1; PRINT_CONFIG=0
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) RUN_ID="$2"; shift 2 ;;
    --episodes) EPISODES="$2"; shift 2 ;;
    --no-compile) COMPILE=False; shift ;;
    --skip-preflight) PREFLIGHT=0; shift ;;
    --print-config) PRINT_CONFIG=1; PREFLIGHT=0; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ " ${PC_TASKS[*]} " == *" $TASK "* ]] || { echo "TASK must be one of: ${PC_TASKS[*]}" >&2; exit 2; }
say() { echo "[run_eval $(date +%H:%M:%S)] $*"; }
die() { echo "[run_eval] ERROR: $*" >&2; exit 1; }

# The authors' code must be at the pinned commits and unmodified.
check_clone() {
  local dir="$1" commit="$2"
  [ -d "$dir/.git" ] || [ -f "$dir/.git" ] || die "$dir missing; run setup.sh first"
  [ "$(git -C "$dir" rev-parse HEAD)" = "$commit" ] || die "$dir is not at pinned commit $commit"
  [ -z "$(git -C "$dir" status --porcelain --untracked-files=no)" ] || die "$dir has local changes"
}
check_clone "$OPZ_DIR" "$OPZ_COMMIT"
check_clone "$SIMPLER_DIR" "$SIMPLER_COMMIT"
check_clone "$SIMPLER_DIR/ManiSkill2_real2sim" "$MS2_COMMIT"
[ -x "$PY" ] || die "venv missing at $VENV_DIR; run setup.sh first"
[ -f "$TOK_DIR/tokenizer.model" ] || die "tokenizer missing at $TOK_DIR; run setup.sh first"
if [ "$PRINT_CONFIG" = 0 ]; then
  [ -f "$CKPT_PATH.sha256-ok" ] || die "checkpoint missing or unverified at $CKPT_PATH; run setup.sh first"
fi

TASK_OUT="$OPI_PC_OUT/$RUN_ID/$TASK"
mkdir -p "$TASK_OUT"

# Compiler caches on fast local disk, not the shared home folder.
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${TMPDIR:-/tmp}/opi-pc-inductor-${USER:-u}}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${TMPDIR:-/tmp}/opi-pc-triton-${USER:-u}}"
export MS2_RENDERER_LOG_LEVEL="${MS2_RENDERER_LOG_LEVEL:-warn}"

if [ "$PREFLIGHT" = 1 ]; then
  say "preflight for $TASK"
  pf_args=(--task "$TASK" --out "$TASK_OUT")
  [ "$COMPILE" = True ] || pf_args+=(--no-compile)
  "$PY" "$PC_DIR/preflight.py" "${pf_args[@]}"
  source "$PC_DIR/env.sh"   # picks up a Vulkan driver file that preflight may have written
fi

# The published command, with the checkpoint path filled in. Slurm sets CUDA_VISIBLE_DEVICES, so
# it is not forced to 0 here as in the authors' script; device=cuda:0 is the first visible GPU.
CMD=("$PY" scripts/run.py
  --config-name=bridge --config-path=../config/eval
  device=cuda:0 seed=42
  "n_eval_episode=$EPISODES" "n_video=$EPISODES"
  "env.task=$TASK"
  horizon_steps=4 act_steps=4
  use_bf16=False "use_torch_compile=$COMPILE"
  name=bridge_beta
  "checkpoint_path=\"$CKPT_PATH\"")

cd "$OPZ_DIR"   # the config reads config/bridge_statistics.json relative to the repo root
export PYTHONPATH="$OPZ_DIR"   # open-pi-zero's code is imported as the top-level package `src`
export HYDRA_FULL_ERROR=1 VLA_LOG_DIR="$TASK_OUT" TOKENIZERS_PARALLELISM=false

if [ "$PRINT_CONFIG" = 1 ]; then
  exec "${CMD[@]}" --cfg job --resolve
fi

say "task=$TASK episodes=$EPISODES compile=$COMPILE out=$TASK_OUT"
START="$(date -u +%Y-%m-%dT%H:%M:%SZ)"; T0=$SECONDS
set +e
"${CMD[@]}" 2>&1 | tee "$TASK_OUT/stdout.log"
STATUS=${PIPESTATUS[0]}
set -e
WALL=$((SECONDS - T0))
say "exit status $STATUS after $((WALL / 60)) min"

# Record what ran. No host names or GPU model names, so the file can be published as is.
"$PY" - "$TASK_OUT/meta.json" "${CMD[@]:1}" <<PYEOF
import json, sys
compile_on = "$COMPILE" == "True"
deviations = []
if not compile_on:
    deviations.append("torch.compile off")
if $EPISODES != 240:
    deviations.append("$EPISODES episodes instead of 240")
meta = {
    "task": "$TASK", "run_id": "$RUN_ID", "status": $STATUS,
    "started_utc": "$START", "wall_seconds": $WALL,
    "episodes_requested": $EPISODES, "seed": 42, "horizon_steps": 4, "act_steps": 4,
    "num_inference_steps": 10, "use_bf16": False, "use_torch_compile": compile_on,
    "deviations": deviations,
    "sim": "original SimplerEnv (author's fork; ManiSkill2_real2sim on SAPIEN 2)",
    "open_pi_zero_commit": "$OPZ_COMMIT", "simplerenv_commit": "$SIMPLER_COMMIT",
    "maniskill2_real2sim_commit": "$MS2_COMMIT",
    "checkpoint": "$CKPT_HF_REPO/$CKPT_FILE@$CKPT_HF_REVISION", "checkpoint_sha256": "$CKPT_SHA256",
    # Arguments as run, with the local checkpoint path reduced to its file name.
    "command": " ".join(a.replace("$CKPT_PATH", "$CKPT_FILE") for a in sys.argv[2:]),
}
with open(sys.argv[1], "w") as fh:
    json.dump(meta, fh, indent=2)
PYEOF
uv pip freeze --python "$PY" 2>/dev/null | grep -v "^-e " > "$TASK_OUT/pip-freeze.txt" || true

[ "$STATUS" = 0 ] || die "open-pi-zero's eval exited with status $STATUS; see $TASK_OUT/stdout.log"
grep -q "Success rate:" "$TASK_OUT/stdout.log" || die "no 'Success rate:' line in the output"
say "$(grep "Success rate:" "$TASK_OUT/stdout.log" | tail -1)"
