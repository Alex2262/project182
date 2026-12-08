#!/bin/bash
#SBATCH -J decay_check
#SBATCH -p bebb
#SBATCH --gres=gpu:RTX_A4500:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH --no-requeue
source /global/home/users/pghosh2/Data/182_project/project182/scripts/decay_ablation/env.sh
echo CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
$PY src/forecast_decay_ablation.py check --out /clusterfs/bebb/users/pghosh2/182_project/project182/results/2026-12-07-decay-ablations-full-scale/check_random_init.json
