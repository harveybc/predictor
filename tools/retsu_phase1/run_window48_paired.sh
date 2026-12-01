#!/bin/bash
# CPU ridge probe. The NVIDIA path is the one that lets this env import torch.
set -euo pipefail
NVIDIA=/home/harveybc/anaconda3/envs/trading-stack/lib/python3.12/site-packages/nvidia
export LD_LIBRARY_PATH="$(echo "$NVIDIA"/*/lib | tr ' ' ':')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1
cd /var/tmp/retsu-phase1-window48-paired
exec /var/tmp/discrete-sac-probe-venv/bin/python -u /var/tmp/retsu-phase1-window48-paired/train_window48_paired.py --plan /var/tmp/retsu-phase1-window48-paired/WINDOW48_PAIRED_PLAN.md
