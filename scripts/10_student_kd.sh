#!/usr/bin/env bash
# Step 10 (MIST + distillation): S-KD (control) = resenc-pocket from random
# weights, trained with the labels AND the frozen teacher of the same fold
# (and, with LABEL_FRACTION < 1, of the same label subset).
# Needs the finished teacher (step 5). Teacher and student share one GPU.
# Usage: bash 10_student_kd.sh [folds...]   then: bash 06_finalize.sh student-kd$SUF
source "$(dirname "$0")/common.sh"
folds_from_args "$@"
export MIST_KD_TEACHER_RESULTS="$RUNS/teacher$SUF"
export MIST_KD_LAMBDA="$KD_LAMBDA" MIST_KD_TAU="$KD_TAU" MIST_KD_FEATURE_WEIGHT="$KD_BETA"
# shellcheck disable=SC2086
run_folds "student-kd$SUF" \
  python -m mist_kd.train_distill --numpy "$NUMPY" --model resenc-pocket --patch-size $PATCH
