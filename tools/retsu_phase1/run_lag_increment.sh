#!/bin/bash
# Parameter-free lag-1 seasonal increment. CPU only.
set -euo pipefail
export OMP_NUM_THREADS=1
cd /var/tmp/retsu-phase1-lag-increment
exec /var/tmp/discrete-sac-probe-venv/bin/python -u /var/tmp/retsu-phase1-lag-increment/train_lag_increment.py --plan /var/tmp/retsu-phase1-lag-increment/LAG_INCREMENT_PLAN.md
