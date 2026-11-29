#!/usr/bin/env bash
# Step 11 (MIST + distillation): S-MAE-KD = THE FULL METHOD.
# resenc-pocket started from the MISFIT-pretrained encoder (step 7) AND
# trained with the labels and the frozen teacher of the same fold (step 5,
# itself started from the MISFIT-adapted nnFoundationCNN).
# With LABEL_FRACTION < 1, teacher and student use the same label subset.
# Usage: bash 11_student_mae_kd.sh [folds...]   then: bash 06_finalize.sh student-mae-kd$SUF
source "$(dirname "$0")/common.sh"
folds_from_args "$@"
export MIST_KD_TEACHER_RESULTS="$RUNS/teacher$SUF"
export MIST_KD_LAMBDA="$KD_LAMBDA" MIST_KD_TAU="$KD_TAU" MIST_KD_FEATURE_WEIGHT="$KD_BETA"
# shellcheck disable=SC2086
run_folds "student-mae-kd$SUF" \
  python -m mist_kd.train_distill --numpy "$NUMPY" --model resenc-pocket --patch-size $PATCH \
    --pretrained-weights "$RUNS/misfit-student/models/encoder_weights.pt" \
    --pretrained-config "$RUNS/misfit-student/config.json"
