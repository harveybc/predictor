#!/bin/bash
# One champion forward plus one residual coefficient. The NVIDIA path lets this env import torch.
set -euo pipefail
NVIDIA=/home/harveybc/anaconda3/envs/trading-stack/lib/python3.12/site-packages/nvidia
export LD_LIBRARY_PATH="$(echo "$NVIDIA"/*/lib | tr ' ' ':')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1
cd /var/tmp/retsu-phase1-resid-scale
exec /var/tmp/discrete-sac-probe-venv/bin/python -u /var/tmp/retsu-phase1-resid-scale/train_resid_scale.py --plan /var/tmp/retsu-phase1-resid-scale/RESID_SCALE_PLAN.md
