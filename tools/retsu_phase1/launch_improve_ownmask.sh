#!/bin/bash
# Launch the own-mask improvement on Dragon. Refuses a live pid, a finished marker, or a busy GPU.
set -u
DIR=/var/tmp/retsu-phase1-improve-ownmask
if [ -f "$DIR/IMPROVE_OWNMASK_DONE" ]; then
  echo IMPROVE_OWNMASK_DONE
  exit 0
fi
if [ -f "$DIR/pid" ] && kill -0 "$(cat "$DIR/pid")" 2>/dev/null; then
  echo ALREADY_RUNNING
  exit 0
fi
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^$/d' || true)
if [ -n "$apps" ]; then
  echo GPU_BUSY
  exit 1
fi
setsid -f /bin/bash -c 'echo $$ > /var/tmp/retsu-phase1-improve-ownmask/pid; exec /bin/bash /var/tmp/retsu-phase1-improve-ownmask/run_improve_ownmask.sh > /var/tmp/retsu-phase1-improve-ownmask/improve.log 2>&1'
echo LAUNCHED
