#!/usr/bin/env bash
# Step 6 (MIST): after ALL folds of a run have finished, merge the out-of-fold
# predictions and compute the metrics -> $RUNS/<run>/results.csv
# Usage: bash 06_finalize.sh teacher      (or student-base, student-mae,
#                                          student-kd, student-mae-kd)
source "$(dirname "$0")/common.sh"
run=${1:?give the run name, e.g. teacher}
gpus=($GPUS)
log "finalizing $run (log: $LOGS/finalize_${run}.log)"
CUDA_VISIBLE_DEVICES=${gpus[0]} mist_finalize --results "$RUNS/$run" --num-workers-evaluate 4 \
  > "$LOGS/finalize_${run}.log" 2>&1
log "done: $RUNS/$run/results.csv"
