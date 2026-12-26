#!/bin/bash
#SBATCH --gres=gpu:1    # one GPU with 70 GB or more; add your partition
#SBATCH -c 4
#SBATCH --mem=60000
#SBATCH -t 00:40:00
#SBATCH --no-requeue
#SBATCH --job-name=opi-part3-pilot
#SBATCH --output=%x-%j.out
# speed and memory: the LM and the vision encoder train from step 10, so that every Adam moment exists; two validations
bash $HOME/open-pi-v2part3/code/stages/02-base-vla/part3/arm.sh pilot 60 0 --freeze-steps 10 --ramp-steps 5 --vision-freeze-steps 10 \
  --vision-ramp-steps 5 --val-every 60 --val-samples 512 --val-video-samples 512
