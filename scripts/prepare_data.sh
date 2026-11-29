#!/usr/bin/env bash
# Data step (once, before 02): get the labelled and the unlabelled CT onto the
# GPU computer and put them in the form MIST and MISFIT expect.
#
#   1. Downloads the Medical Segmentation Decathlon (MSD) tasks (CC-BY-SA 4.0):
#        Task03_Liver        = the LiTS training set (131 CT with liver+tumor
#                              labels) + the 70 LiTS test CT (no labels)
#        UNLABELED_TASKS     = other abdominal CT used WITHOUT their labels
#                              (default: pancreas, hepatic vessel, colon)
#   2. Converts Task03_Liver to MIST format (mist_convert_msd) and fixes its
#      dataset.json: liver = labels {1,2} (liver incl. tumor), tumor = {2};
#      drops the unlabelled LiTS test CT from it (nothing to score them on).
#   3. Writes $UNLABELED_CSV (column "path") for misfit_index. LiTS scans are
#      NOT included: every LiTS training scan is a test scan in some fold.
#
# Usage:  bash prepare_data.sh
#         UNLABELED_TASKS="Task08_HepaticVessel" bash prepare_data.sh   # fewer downloads
#         INCLUDE_LITS_TEST=1 bash prepare_data.sh   # also use the 70 LiTS test CT
#                                                    # (never scored, so no leakage)
# Re-running skips what is already there. Plan for ~200 GB free disk (check: df -h).
source "$(dirname "$0")/common.sh"

MSD_URL=${MSD_URL:-https://msd-for-monai.s3-us-west-2.amazonaws.com}
UNLABELED_TASKS=${UNLABELED_TASKS:-"Task07_Pancreas Task08_HepaticVessel Task10_Colon"}
INCLUDE_LITS_TEST=${INCLUDE_LITS_TEST:-0}
RAW=$WORK/data/msd
mkdir -p "$RAW" "$(dirname "$DATA_JSON")"

fetch() {   # fetch TASK: download and unpack one MSD task (resumes a broken download)
  local task=$1
  if [[ -d "$RAW/$task/imagesTr" ]]; then log "have $task"; return 0; fi
  log "downloading $task (several GB; this can take a while)"
  curl -L --fail --retry 5 -C - -o "$RAW/$task.tar" "$MSD_URL/$task.tar"
  log "unpacking $task"
  tar -xf "$RAW/$task.tar" -C "$RAW"
  rm -f "$RAW/$task.tar"
}

fetch Task03_Liver
for t in $UNLABELED_TASKS; do fetch "$t"; done

if [[ ! -f "$DATA_JSON" ]]; then
  log "converting LiTS (Task03_Liver) to MIST format"
  mist_convert_msd --source "$RAW/Task03_Liver" --output "$(dirname "$DATA_JSON")" \
                   --num-workers-conversion "$CPU_WORKERS"
fi

python - "$DATA_JSON" <<'PY'
import json, sys
p = sys.argv[1]
d = json.load(open(p))
d["final_classes"] = {"liver": [1, 2], "tumor": [2]}   # LiTS convention
d.pop("test-data", None)                                # unlabelled; not scored
json.dump(d, open(p, "w"), indent=2)
print("dataset.json:", d)
PY

python - "$UNLABELED_CSV" "$RAW" "$INCLUDE_LITS_TEST" $UNLABELED_TASKS <<'PY'
import csv, sys
from pathlib import Path
out, raw, lits_test, tasks = sys.argv[1], Path(sys.argv[2]), sys.argv[3] == "1", sys.argv[4:]
dirs = [raw / t / sub for t in tasks for sub in ("imagesTr", "imagesTs")]
if lits_test:
    dirs.append(raw / "Task03_Liver" / "imagesTs")
rows = []
for d in dirs:
    # skip macOS "._" files that the MSD archives contain
    rows += [str(f.resolve()) for f in sorted(d.glob("*.nii.gz")) if not f.name.startswith("._")]
assert rows, "no unlabelled scans found"
assert not any("Task03_Liver/imagesTr" in r for r in rows), "LiTS training scans in the unlabelled set!"
Path(out).parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["path"]); w.writerows([r] for r in rows)
print(f"{out}: {len(rows)} unlabelled scans from {[str(d.relative_to(raw)) for d in dirs]}")
PY
log "data ready: $DATA_JSON  and  $UNLABELED_CSV"
