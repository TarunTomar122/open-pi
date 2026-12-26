#!/bin/bash
# bash arm.sh <name> <steps> <seed> [more train.py flags]: one arm on the job's GPU, Bridge only, the 1.7B v2 recipe.
# Arm A is the recipe before 26 December (text weight 0.3, split 0.5 0.25 0.25); an arm's own flags come later and win.
# The data root is a folder of our own: links to the v1 data (read only) and our own FAST fit at clip 2.
umask 077; N=$1 STEPS=$2 SEED=$3; shift 3
H=$HOME/open-pi-v2part3; D=/disk/scratch/$USER/v2part3; O=$H/out/$N; mkdir -p $D/tmp $O $H/data/datasets $H/data/derived
R=$HOME/open-pi-data; A=$H/data
for x in datasets/bridge_jpeg datasets/bridge_latents derived/imagetext derived/reason raw; do [ -e $A/$x ] || ln -s $R/$x $A/$x; done
cp -n $R/versions.json $A/ 2>/dev/null
PY=$HOME/.cache/uv/environments-v2/train-16dfa493bba9ab34/bin/python; cd $H/code
export OPI_DATA=$A HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TMPDIR=$D/tmp \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 XDG_CACHE_HOME=$D/tmp/cache HF_HOME=$HOME/.cache/huggingface
unset OPI_V2_MIX OPI_V2_TAGS
echo "[$(date -u '+%d %b %T') UTC] $N starts: $*"
INIT=$HOME/open-pi/outputs/stage2/s2a-qwen3-1/final.pt      # read whole once: page by page over the network it takes 40 minutes
cat $INIT $R/raw/weights/google--siglip2-large-patch16-256/model.safetensors > /dev/null; echo "[$(date -u '+%T')] start weights read"
$PY stages/02-base-vla/part3/run_arm.py --stage 2b --recipe v2 --lm qwen3 --init $INIT \
  --run-id part3-$N --out $O --page-out $O/page --data-root $A --v2-data bridge --reasoning-parquet $A/derived/reason/label-off/reasoning.parquet \
  --mix 2b --steps $STEPS --seed $SEED --batch 64 --micro-batch 32 --eval-ema 0 --grad-diag-every 0 --weights-every 0 \
  --log-every 5 --ckpt-every-min 100000 --no-publish --text-weight 0.3 --reason-split 0.5 0.25 0.25 "$@" > $O/train.log 2>&1
c=$?; echo "[$(date -u '+%d %b %T') UTC] $N ended with code $c"; exit $c
