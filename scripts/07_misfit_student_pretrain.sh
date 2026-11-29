#!/usr/bin/env bash
# Step 7 (MISFIT, all GPUs): masked-autoencoder pretraining of the STUDENT
# (resenc-pocket, built into MISFIT since 0.3.0-alpha) on the
# unlabeled scans, at the SAME spacing and patch as MIST. MISFIT's
# resenc-pocket is built from MIST's own network class, so the saved encoder
# has exactly the shapes MIST's resenc-pocket expects: a direct copy.
# Output: $RUNS/misfit-student/models/encoder_weights.pt (+ config.json)
# Does not need the teacher. Re-running continues from the last checkpoint.
source "$(dirname "$0")/common.sh"
# shellcheck disable=SC2086
run_misfit misfit-student \
  --model resenc-pocket --patch-size $PATCH --target-spacing $SPACING \
  --epochs "$STUDENT_PRE_EPOCHS" --steps-per-epoch "$STEPS_PER_EPOCH"
