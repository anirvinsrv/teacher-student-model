#!/usr/bin/env bash
# Step 2 (MIST, CPU only): plan once, preprocess once, and give the teacher
# and all four students IDENTICAL settings and folds.
#  - mist_analyze: CT window, folds -> $RUNS/base/config.json
#  - fix spacing, patch, batch, precision by hand (MIST 3.0 would otherwise
#    plan the patch at the first mist_train, separately for every run)
#  - mist_preprocess: arrays shared by every run
#  - copy config.json + *paths.csv into every run folder (same folds everywhere)
source "$(dirname "$0")/common.sh"

mist_analyze --data "$DATA_JSON" --results "$RUNS/base" --num-workers-analyze "$CPU_WORKERS"

python - "$RUNS/base/config.json" "$SPACING" "$PATCH" "$BATCH" <<'EOF'
import json, sys
path, spacing, patch, batch = sys.argv[1:5]
c = json.load(open(path))
c["spatial_config"]["target_spacing"] = [float(v) for v in spacing.split()]
c["spatial_config"]["patch_size"] = [int(v) for v in patch.split()]
c["training"]["batch_size_per_gpu"] = int(batch)
c["training"]["amp"] = True        # fixed, not "auto"
c["training"]["compile"] = False   # needed for the attention-transfer hooks
json.dump(c, open(path, "w"), indent=2)
print("config fixed:", c["spatial_config"])
EOF

mist_preprocess --results "$RUNS/base" --numpy "$NUMPY" --num-workers-preprocess "$CPU_WORKERS"

for d in teacher student-base student-mae student-kd student-mae-kd; do
  mkdir -p "$RUNS/$d"
  cp "$RUNS/base/config.json" "$RUNS"/base/*paths.csv "$RUNS/$d/"
done
log "planning done"
