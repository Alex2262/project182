#!/bin/bash
# RLS arm + p-init sweep (128-step training) and 512-step training; see
# results/2026-12-02-local-beta-decay-pilot/README.md
set -e
cd "$(dirname "$0")/.."
run() { uv run --no-project --python 3.12 --with torch==2.10.0 --with numpy==2.2.6 --with scipy==1.16.3 \
          python -u scripts/local_beta_decay_pilot.py "$@"; }
D=results/2026-12-03-p-init-and-training
mkdir -p $D
run --out $D/len128 --arms rls,learned2,learned1 --seeds 0,1,2 > $D/len128.log 2>&1
run --out $D/len512 --arms base,learned2,learned05,learned1 --seeds 0,1,2 --train-len 512 --batch 16 > $D/len512.log 2>&1
