#!/usr/bin/env bash
# Quick progress check while run_all.sh is working (safe to run any time):
#   bash status.sh
# Shows finished steps, the newest log lines of each running log, GPU use and
# free disk space.
source "$(dirname "$0")/common.sh"
echo "== finished steps ($RUNS/_done):"
ls -1tr "$RUNS/_done" 2> /dev/null | sed 's/^/   /' || echo "   none yet"
echo "== logs changed in the last 30 minutes:"
find "$LOGS" -name '*.log' -mmin -30 2> /dev/null | while read -r f; do
  echo "-- $f"; tail -n 3 "$f" | sed 's/^/   /'
done
echo "== GPUs:"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader \
  | sed 's/^/   /'
echo "== disk ($WORK):"
df -h "$WORK" | tail -n 1 | sed 's/^/   /'
