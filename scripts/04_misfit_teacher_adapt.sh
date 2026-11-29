#!/usr/bin/env bash
# Step 4 (MISFIT, all GPUs): adapt the TEACHER to abdominal CT by continuing
# nnFoundationCNN's masked-autoencoder pretraining on the unlabeled scans
# (MISFIT docs, "Starting from nnFoundation"): resenc, patch >= 128^3,
# z_score_only, masked_mse, no --target-spacing.
# Output: $RUNS/misfit-teacher/models/encoder_weights.pt (+ config.json)
# Re-running continues from the last checkpoint.
source "$(dirname "$0")/common.sh"
# shellcheck disable=SC2086
run_misfit misfit-teacher \
  --model resenc --patch-size $PATCH \
  --normalization-policy z_score_only --loss masked_mse \
  --init-weights "$NNF" \
  --epochs "$TEACHER_ADAPT_EPOCHS" --steps-per-epoch "$STEPS_PER_EPOCH"
