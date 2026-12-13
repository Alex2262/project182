#!/bin/bash
#SBATCH -J ewls
#SBATCH -p bebb
#SBATCH --gres=gpu:0
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH --no-requeue
#SBATCH -D /clusterfs/bebb/users/pghosh2/182_project/project182
# Usage: sbatch run.sbatch <subcommand> [args]  ; for train, SEEDS env runs several seeds in turn.
source /global/home/users/pghosh2/Data/182_project/project182/scripts/decay_ablation/env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export CUDA_VISIBLE_DEVICES=
if [ "$1" = train ] && [ -n "$SEEDS" ]; then
  shift
  for s in ${SEEDS//,/ }; do $PY scripts/ewls_calibration/ewls.py train --seed $s "$@" || exit 1; done
else
  $PY scripts/ewls_calibration/ewls.py "$@"
fi
