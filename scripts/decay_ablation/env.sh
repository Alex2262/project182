# Sourced by every decay-ablation job: pinned env (torch 2.10 cu128, FLA 0.6.0, triton 3.7.1).
export PY=/clusterfs/bebb/users/pghosh2/anaconda3/envs/p182_fla/bin/python
export FLA_CONV_BACKEND=triton TRITON_F32_DEFAULT=ieee HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TRITON_CACHE_DIR=/tmp/triton-p182-$USER
export PYTHONUNBUFFERED=1
cd /clusterfs/bebb/users/pghosh2/182_project/project182
