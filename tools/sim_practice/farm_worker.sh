#!/bin/bash
#SBATCH --no-requeue
# One small GPU of stage 5's farm (stage5_driver.py --farm sends these as a Slurm array): one policy server in half
# precision and a few simulators, until no episode is left to claim. Everything it reads and writes is in the shared folder.
#   farm_worker.sh <repo> <sim env file> <python> <weights> <stats.json> <share> <pass> <simulators> <--dev|--takeover> <tag>
# <share>/groups: one line per group of episodes, "<first>-<last> task task ..."
set -u; umask 077
REPO=$1 ENV=$2 PY=$3 CKPT=$4 STATS=$5 SHARE=$6 PASS=$7 SIMS=$8 MODE=$9 TAG=${10}
ID=$PASS-${SLURM_ARRAY_TASK_ID:-0}; LOG=$SHARE/logs; mkdir -p "$LOG"
PORT=$((20000 + ${SLURM_JOB_ID:-$$} % 20000))          # several of these run on one node
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
cd "$REPO" || exit 1
# the weights: one copy on this node's own disk (reading them from the shared disk piece by piece is slow), gone with its last user
N=${FARM_TMP:-/disk/scratch/$USER/opi-s5-farm}; mkdir -p "$N"; L=$N/$(basename "$CKPT")
exec 8> "$L.lock"; flock 8; [ -s "$L" ] || { cp "$CKPT" "$L.part" && mv "$L.part" "$L" || { rm -f "$L.part"; exit 1; }; }
flock -s 8; CKPT=$L
leave() { kill $(jobs -p) 2>/dev/null; flock -n 8 && rm -f "$L"; }
trap leave EXIT; trap 'exit 143' TERM
"$PY" tools/sim_practice/server.py --ckpt "$CKPT" --ema --port $PORT --stats "$STATS" > "$LOG/server-$ID.log" 2>&1 8>&- & SERVER=$!
until grep -q "^serving on" "$LOG/server-$ID.log"; do kill -0 $SERVER 2>/dev/null || { echo "the server died"; tail -5 "$LOG/server-$ID.log"; exit 1; }; sleep 1; done
sims() { # the simulator crashes now and then when it starts: again at once, with the episodes nobody has claimed yet
  source "$ENV"; cd "$REPO"; n=0; trap 'kill $CHILD 2>/dev/null; exit 143' TERM
  while read -r layouts tasks; do n=$((n + 1))
    for go in $(seq 12); do
      "$PY" tools/sim_practice/rollout.py --policy 2b --server http://127.0.0.1:$PORT "$MODE" --tasks $tasks --layouts "$layouts" \
        --claims "$PASS-$n" --tag "$TAG" --seconds 36000 --out "$SHARE/out" < /dev/null & CHILD=$!
      wait $CHILD; rc=$?; [ $rc = 0 ] && break; echo "rollout.py: code $rc"; sleep 2
    done
  done < "$SHARE/groups"; }
W=(); for k in $(seq "$SIMS"); do ( trap - EXIT; sims ) > "$LOG/sim-$ID-$k.log" 2>&1 8>&- & W+=($!); done
wait "${W[@]}"; echo "$ID: done"
