#!/bin/bash
#SBATCH -J pkt_prep
#SBATCH -p bebb
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH --exclude=n0000.catscan0,n0001.catscan0
#SBATCH --no-requeue
#SBATCH -D /clusterfs/bebb/users/pghosh2/182_project/project182
# Build and hash-check the frozen packet inputs. Usage: sbatch final_schedule_packets_prep.sbatch <out_dir>
source scripts/decay_ablation/env.sh
export CUDA_VISIBLE_DEVICES=
$PY scripts/prepare_final_schedule_packets.py --out "$1"
