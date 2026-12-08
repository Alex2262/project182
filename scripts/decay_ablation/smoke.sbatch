#!/bin/bash
#SBATCH -J decay_smoke
#SBATCH -p bebb
#SBATCH --gres=gpu:RTX_A4500:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:40:00
#SBATCH --no-requeue
source /global/home/users/pghosh2/Data/182_project/project182/scripts/decay_ablation/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY src/forecast_decay_ablation.py check || echo CHECK_FAILED
$PY src/forecast_decay_ablation.py bench --steps 20 --eval-batch 32 --eval-len 16384
