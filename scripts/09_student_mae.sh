#!/usr/bin/env bash
# Step 9 (MIST): S-MAE (control) = resenc-pocket started from the
# MISFIT-pretrained encoder (step 7), trained by plain MIST. No teacher.
# Usage: bash 09_student_mae.sh [folds...]   then: bash 06_finalize.sh student-mae$SUF
source "$(dirname "$0")/common.sh"
folds_from_args "$@"
# shellcheck disable=SC2086
run_folds "student-mae$SUF" \
  "${TRAIN_CMD[@]}" --numpy "$NUMPY" --model resenc-pocket --patch-size $PATCH \
    --pretrained-weights "$RUNS/misfit-student/models/encoder_weights.pt" \
    --pretrained-config "$RUNS/misfit-student/config.json"
