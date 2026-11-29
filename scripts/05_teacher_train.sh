#!/usr/bin/env bash
# Step 5 (MIST): TEACHER = MIST resenc (~102M parameters) started from the
# MISFIT-adapted nnFoundationCNN encoder (step 4), trained on LiTS.
# One teacher per fold. Usage:
#   bash 05_teacher_train.sh          # all folds in FOLDS
#   bash 05_teacher_train.sh 2        # only fold 2 (e.g. one job per fold)
# With LABEL_FRACTION < 1 the teacher is trained on the same label subset as
# the students, in run folder teacher_f<percent>.
# Then run: bash 06_finalize.sh teacher$SUF
source "$(dirname "$0")/common.sh"
folds_from_args "$@"
# shellcheck disable=SC2086
run_folds "teacher$SUF" \
  "${TRAIN_CMD[@]}" --numpy "$NUMPY" --model resenc --patch-size $PATCH \
    --pretrained-weights "$RUNS/misfit-teacher/models/encoder_weights.pt" \
    --pretrained-config "$RUNS/misfit-teacher/config.json"
