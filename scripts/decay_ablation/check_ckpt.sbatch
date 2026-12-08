#!/bin/bash
#SBATCH -p bebb
#SBATCH --gres=gpu:RTX_A4500:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --no-requeue
source /clusterfs/bebb/users/pghosh2/182_project/project182/scripts/decay_ablation/env.sh
echo "host=$(hostname) gpu=$CUDA_VISIBLE_DEVICES"
$PY src/forecast_decay_ablation.py check --checkpoint "$CKPT" --sha256 "$SHA" --out "$OUT"
