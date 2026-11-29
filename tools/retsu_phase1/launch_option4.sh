#!/bin/bash
# Launch the option-4 trend run on Dragon. Refuses a live pid, a finished marker, or a busy GPU.
set -u
DIR=/var/tmp/retsu-phase1-option4
if [ -f "$DIR/OPTION4_DONE" ]; then
  echo OPTION4_DONE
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
setsid -f /bin/bash -c 'echo $$ > /var/tmp/retsu-phase1-option4/pid; exec /bin/bash /var/tmp/retsu-phase1-option4/run_option4.sh > /var/tmp/retsu-phase1-option4/option4.log 2>&1'
echo LAUNCHED
