#!/bin/bash
#SBATCH -J pkt_eval
#SBATCH -p bebb
#SBATCH --gres=gpu:1
#SBATCH --exclude=n0000.catscan0,n0001.catscan0
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 01:30:00
#SBATCH --no-requeue
#SBATCH -D /clusterfs/bebb/users/pghosh2/182_project/project182
# Packet tests on the archived Berkeley checkpoints.
# Usage: sbatch final_schedule_packets.sbatch <arm> <seed> <weights> <inputs> <out> [batch]
source scripts/decay_ablation/env.sh
$PY scripts/eval_final_schedule_packets.py --arm "$1" --seed "$2" --weights "$3" --inputs "$4" --out "$5" --batch "${6:-32}"
