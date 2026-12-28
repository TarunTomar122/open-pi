#!/bin/bash
#SBATCH --gres=gpu:1    # one GPU with 70 GB or more; add your partition
#SBATCH -c 8
#SBATCH --mem=60000
#SBATCH -t 16:00:00
#SBATCH --no-requeue
#SBATCH --job-name=opi-part3
#SBATCH --output=%x-%j.out
# The arms one after another, the most useful first; an arm that has reached the last step is skipped, so a second job goes on.
# A = today's defaults. B = the three flags a short run can judge. M, R, T = one of them each. s1 = another seed.
S=${STEPS:-2000}; M="--video-motion-weight 1.5"; R="--reason-split 0.65 0.30 0.05"; T="--text-weight 0.6"
# Every arm keeps the recipe of that time: image-text on every 8th step, one flow draw (since 28 December every 4th step and four draws).
H=$HOME/open-pi-v2part3; arm() {
  n=$1; s=$2; shift 2
  [ -s $H/out/$n/results.json ] && { echo "$n is there"; return; }
  rm -rf $H/out/$n; bash $H/code/stages/02-base-vla/part3/arm.sh $n $S $s --workers 6 --val-every 1000 --val-samples 1024 \
    --val-video-samples 2048 --text-ratio 0.125 --flow-draws 1 --tau-strata 0 "$@"
}
arm a-s0 0
arm b-s0 0 $M $R $T
arm a-s0-again 0
arm a-s1 1
arm b-s1 1 $M $R $T
arm m-s0 0 $M
arm r-s0 0 $R
arm t-s0 0 $T
