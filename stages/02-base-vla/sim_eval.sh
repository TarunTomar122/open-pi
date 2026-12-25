#!/usr/bin/env bash
# The stage-2 SimplerEnv evaluation on one GPU machine: start the policy server (sim_server.py, in
# the stage-2 environment that uv builds from its header) in the background, wait until it has
# loaded the model, run the simulator client (sim_client.py, in the pipeline-check environment),
# then stop the server. Both share the one GPU (the model and SAPIEN's renderer).
#
#   bash stages/02-base-vla/sim_eval.sh CKPT [sim_client.py arguments]
#   bash stages/02-base-vla/sim_eval.sh random:qwen3 --tasks widowx_carrot_on_plate --episodes 3   # smoke test
#   bash stages/02-base-vla/sim_eval.sh --setup CKPT                                               # a fresh machine
#   bash stages/02-base-vla/sim_eval.sh --ema CKPT                       # the EMA weights of train.py --eval-ema
#   bash stages/02-base-vla/sim_eval.sh CKPT --suite practice --probe     # the stage-2b grasp probe (72 episodes)
#   bash stages/02-base-vla/sim_eval.sh CKPT --suite practice --layouts 24 --seed 0   # practice dev layouts 1000-1023
#   bash stages/02-base-vla/sim_eval.sh CKPT --center-crop 0.9            # the policy sees the middle 90% of the frame
#
#   bash stages/02-base-vla/sim_eval.sh CKPT --best-of 8                  # the value expert picks one of 8 chunks (stage 4)
#
#   bash stages/02-base-vla/sim_eval.sh CKPT --reason                     # stage 4 with reasoning on (sim_reason.py)
#
# --center-crop and --best-of go to the server, wherever they stand after CKPT; every other argument to the client.
# CKPT is a stage-2b (or stage-3) final.pt or ckpt/latest.pt, or random:<lm> for random weights.
# --setup readies a fresh Linux machine with an NVIDIA GPU and internet (a cloud box or a Colab
# runtime): it installs uv if missing, the Vulkan loader if missing (apt, as root), the simulator
# environment (pipeline-check setup.sh: the two pinned clones and the locked venv, then stage 1's
# overlay, then the YCB object pack of the practice tasks) and the training statistics stats.json from our public Bridge frame set on Hugging
# Face. About 10 to 15 minutes, mostly the venv's 6 GB of packages. Safe to run again.
# Environment: OPI_DATA (data root; default ~/open-pi-data), OPI_PC_HOME (simulator environment;
# default ~/open-pi-envs/openpizero), OPI_SIM_PORT (default 20000 + job id mod 20000).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
SETUP=0; EMA=()
while [ "${1:-}" = "--setup" ] || [ "${1:-}" = "--ema" ]; do
  if [ "$1" = "--setup" ]; then SETUP=1; else EMA=(--ema); fi
  shift
done
CKPT="${1:?usage: bash stages/02-base-vla/sim_eval.sh [--setup] [--ema] CKPT|random:LM [sim_client.py arguments]}"; shift
CROP=(); BEST=(); REST=(); REASON=0
while [ $# -gt 0 ]; do case "$1" in
  --center-crop) CROP=(--center-crop "${2:?--center-crop needs a share of the area, e.g. 0.9}"); shift 2 ;;
  --center-crop=*) CROP=(--center-crop "${1#*=}"); shift ;;
  --best-of) BEST=(--best-of "${2:?--best-of needs a number of chunks, e.g. 8}"); shift 2 ;;
  --best-of=*) BEST=(--best-of "${1#*=}"); shift ;;
  --reason) REASON=1; shift ;;
  *) REST+=("$1"); shift ;;
esac; done
set -- ${REST[@]+"${REST[@]}"}
export OPI_DATA="${OPI_DATA:-$HOME/open-pi-data}"
PC=stages/00-set-the-table/pipeline-check
STATS="$OPI_DATA/datasets/bridge_jpeg/meta/stats.json"
say() { echo "[sim-eval $(date +%H:%M:%S)] $*"; }

if [ "$SETUP" = 1 ]; then
  if ! command -v uv > /dev/null; then
    say "installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  if ! ldconfig -p 2>/dev/null | grep -q "libvulkan.so.1"; then
    if command -v apt-get > /dev/null && [ "$(id -u)" = 0 ]; then
      say "installing the Vulkan loader (libvulkan1)"
      apt-get -qq update && apt-get -qq install -y libvulkan1 > /dev/null
    else
      say "warning: no libvulkan.so.1 and no root apt; the simulator's renderer needs it"
    fi
  fi
  bash "$PC/setup.sh" --steps clone,venv,overlay,ycb
  if [ ! -f "$STATS" ]; then
    say "fetching stats.json from the public Bridge frame set"
    mkdir -p "$OPI_DATA"
    uv run -q --no-project --with "huggingface_hub==2.8.0" python - "$OPI_DATA" <<'PYEOF'
import os, sys
from huggingface_hub import hf_hub_download
user = os.environ.get("OPI_HF_USER", "tarat122")
hf_hub_download(f"{user}/open-pi-bridge-frames", "datasets/bridge_jpeg/meta/stats.json", repo_type="dataset",
                local_dir=sys.argv[1])
PYEOF
  fi
fi
[ -f "$STATS" ] || { echo "no $STATS (run with --setup, or set OPI_DATA)"; exit 2; }
# shellcheck source=../00-set-the-table/pipeline-check/env.sh
source "$PC/env.sh"
[ -x "$PY" ] || { echo "no simulator environment at $VENV_DIR (run with --setup)"; exit 2; }
# The practice suite needs the YCB object pack (26 MB, fetched once).
if [[ " $* " == *" --suite practice "* ]] && [ ! -f "$OPI_YCB_DIR/.sha256-ok" ]; then
  bash "$PC/setup.sh" --steps ycb
fi
case "$CKPT" in
  random:*) SERVER_ARGS=(--random "${CKPT#random:}") ;;
  *) [ -f "$CKPT" ] || { echo "checkpoint not found: $CKPT"; exit 2; }; SERVER_ARGS=(--ckpt "$CKPT" ${EMA[@]+"${EMA[@]}"}) ;;
esac
SERVER_ARGS+=(${CROP[@]+"${CROP[@]}"} ${BEST[@]+"${BEST[@]}"})
ID="${SLURM_JOB_ID:-$$}"
PORT="${OPI_SIM_PORT:-$((20000 + ID % 20000))}"
LOGS="outputs/stage2/sim-logs"; mkdir -p "$LOGS"
SLOG="$LOGS/server-$ID.log"

# 1. The policy server, in the background (it loads the model, times a few calls, then serves).
say "starting the policy server on port $PORT (log $SLOG)"
# Without TRANSFORMERS_CACHE: env.sh points it at the reference model's folder, and the server reads
# the LM's tokenizer and config from the usual Hugging Face cache.
SERVE=(uv run stages/02-base-vla/sim_server.py)
if [ "$REASON" = 1 ]; then   # the same packages, so the same environment; every written text goes to the log
  SERVE=("$(uv python find --script stages/02-base-vla/sim_server.py)" stages/02-base-vla/sim_reason.py --text-log "$LOGS/texts-$ID.jsonl")
fi
env -u TRANSFORMERS_CACHE "${SERVE[@]}" "${SERVER_ARGS[@]}" --port "$PORT" --stats "$STATS" \
  > "$SLOG" 2>&1 &
SPID=$!
stop_server() { kill "$SPID" 2>/dev/null || true; pkill -P "$SPID" 2>/dev/null || true; }
trap stop_server EXIT

# 2. The simulator: the GPU, Vulkan and one rendered frame, while the model loads. The card only
#    needs room for the renderer here; the model's memory is the server's business.
"$PY" "$PC/preflight.py" --task widowx_carrot_on_plate --out "outputs/stage2/sim-preflight/$ID" --no-compile --min-gb 8
source "$PC/env.sh"   # picks up a Vulkan driver file that preflight may have written

# 3. Wait for the server (model load and warm-up: a few minutes for the 2.8B model).
for _ in $(seq 1 720); do
  grep -q "^serving on" "$SLOG" && break
  if ! kill -0 "$SPID" 2>/dev/null; then
    echo "the policy server stopped:"; sed 's/^/[server] /' "$SLOG"; exit 1
  fi
  sleep 5
done
grep -q "^serving on" "$SLOG" || { echo "the policy server did not start within an hour"; sed 's/^/[server] /' "$SLOG"; exit 1; }
sed 's/^/[server] /' "$SLOG"

# 4. The client.
export PYTHONPATH="$OVERLAY_DIR" OPI_FONT_DIR="$OVERLAY_DIR/fonts" PYTHONDONTWRITEBYTECODE=1
export SIMPLER_COMMIT MS2_COMMIT OPZ_COMMIT MS2_RENDERER_LOG_LEVEL="${MS2_RENDERER_LOG_LEVEL:-warn}"
status=0
"$PY" stages/02-base-vla/sim_client.py --server "http://127.0.0.1:$PORT" --wait 120 "$@" || status=$?
say "client exit $status"
exit "$status"
