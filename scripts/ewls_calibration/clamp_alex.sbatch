#!/bin/bash
#SBATCH -J clamp_alex
#SBATCH -p bebb
#SBATCH --gres=gpu:1
#SBATCH --exclude=n0000.catscan0,n0001.catscan0
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH --no-requeue
#SBATCH -D /clusterfs/bebb/users/pghosh2/182_project/project182
# Usage: sbatch clamp_alex.sbatch <seed>   (A4500 or 4500 Ada; the 1080 Ti nodes are unsupported by this torch build)
source scripts/decay_ablation/env.sh
nvidia-smi --query-gpu=name --format=csv,noheader
$PY scripts/ewls_calibration/clamp_alex.py --seed $1
