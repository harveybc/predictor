#!/bin/bash
# One MAE coefficient on the lag-1 increment. CPU only.
set -euo pipefail
export OMP_NUM_THREADS=1
cd /var/tmp/retsu-phase1-lag-scale
exec /var/tmp/discrete-sac-probe-venv/bin/python -u /var/tmp/retsu-phase1-lag-scale/train_lag_scale.py --plan /var/tmp/retsu-phase1-lag-scale/LAG_SCALE_PLAN.md
