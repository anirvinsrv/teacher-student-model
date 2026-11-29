#!/usr/bin/env bash
# Step 8 (MIST): S-BASE (control) = resenc-pocket trained by plain MIST from
# random weights. No MISFIT, no teacher.
# Usage: bash 08_student_base.sh [folds...]   then: bash 06_finalize.sh student-base$SUF
source "$(dirname "$0")/common.sh"
folds_from_args "$@"
# shellcheck disable=SC2086
run_folds "student-base$SUF" \
  "${TRAIN_CMD[@]}" --numpy "$NUMPY" --model resenc-pocket --patch-size $PATCH
