#!/bin/bash
# CPU ridge probe. The NVIDIA path is the one that lets this env import torch.
set -euo pipefail
NVIDIA=/home/harveybc/anaconda3/envs/trading-stack/lib/python3.12/site-packages/nvidia
export LD_LIBRARY_PATH="$(echo "$NVIDIA"/*/lib | tr ' ' ':')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1
cd /var/tmp/retsu-phase1-intrabar-probe
exec /var/tmp/discrete-sac-probe-venv/bin/python -u /var/tmp/retsu-phase1-intrabar-probe/train_intrabar_probe.py --plan /var/tmp/retsu-phase1-intrabar-probe/INTRABAR_PROBE_PLAN.md
