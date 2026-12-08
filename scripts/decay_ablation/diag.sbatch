#!/bin/bash
#SBATCH -p bebb
#SBATCH --gres=gpu:RTX_A4500:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --no-requeue
source /clusterfs/bebb/users/pghosh2/182_project/project182/scripts/decay_ablation/env.sh
echo "host=$(hostname) gpu=$CUDA_VISIBLE_DEVICES"
set -e
J=$($PY scripts/decay_ablation/make_diag_jobs.py "$KIND" "$SEED")
$PY src/forecast_decay_diagnostics.py "$CMD" --job "$J"
