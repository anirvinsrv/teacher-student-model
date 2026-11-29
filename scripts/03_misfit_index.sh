#!/usr/bin/env bash
# Step 3 (MISFIT, CPU only): index the unlabeled scans used by BOTH MISFIT
# steps (04 teacher, 07 student). unlabeled.csv has a "path" column and an
# optional "group" column (e.g. patient ID).
# No LiTS scans in it: cross-validation evaluates every LiTS case, so any
# LiTS image here would be seen before its own evaluation.
source "$(dirname "$0")/common.sh"
misfit_index --input "$UNLABELED_CSV" --output "$WORK/data/unlabeled_index.parquet" \
             --num-workers-index "$CPU_WORKERS"
log "index written: $WORK/data/unlabeled_index.parquet"
