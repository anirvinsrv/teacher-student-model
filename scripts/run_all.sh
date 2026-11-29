#!/usr/bin/env bash
# Runs the whole MIST + MISFIT teacher-student pipeline on ONE GPU computer,
# step by step, in the right order. Plain bash: no cluster tools needed.
#
#   bash run_all.sh                 # full study
#   SMOKE=1 bash run_all.sh         # 2-epoch smoke test, results in runs_smoke/
#   LABEL_FRACTION=0.25 bash run_all.sh   # same study with 25% of each fold's labels
#                                   # (MIST runs in *_f25 folders; MISFIT reused)
#
# Long run? Start it so it survives closing the terminal:
#   nohup bash run_all.sh > run_all.log 2>&1 &      (watch: tail -f run_all.log)
#
# Each finished step leaves a marker in $RUNS/_done/, so running the script
# again skips finished steps and continues where it stopped (training steps
# also resume from their checkpoints). Delete a marker to redo that step.
source "$(dirname "$0")/common.sh"
DONE="$RUNS/_done"; mkdir -p "$DONE"

step() {   # step NAME script [args...]
  local name=$1; shift
  if [[ -f "$DONE/$name" ]]; then log "skip $name (already done)"; return 0; fi
  log "===== $name ====="
  bash "$SCRIPTS/$1" "${@:2}"
  touch "$DONE/$name"
}

step download   01_download_nnfoundation.sh
step plan       02_mist_plan.sh
step index      03_misfit_index.sh

# MISFIT steps use no labels: shared by every LABEL_FRACTION (run once).
# MIST steps carry the suffix $SUF ("" for 100% labels, "_f25" for 25%, ...).
[[ -n "$SUF" ]] && log "LABEL_FRACTION=$LABEL_FRACTION: MIST runs go to *$SUF folders"

# Teacher lane: MISFIT adapts nnFoundationCNN, then MIST trains one teacher per fold
step misfit-teacher       04_misfit_teacher_adapt.sh
step "teacher$SUF"        05_teacher_train.sh
step "finalize-teacher$SUF" 06_finalize.sh "teacher$SUF"

# Student lane: MISFIT pretrains the pocket student
step misfit-student   07_misfit_student_pretrain.sh

# Four students (S-BASE, S-MAE, S-KD, S-MAE-KD), each finalized
for arm in student-base:08_student_base.sh student-mae:09_student_mae.sh \
           student-kd:10_student_kd.sh student-mae-kd:11_student_mae_kd.sh; do
  run=${arm%%:*}$SUF; script=${arm#*:}
  step "$run"            "$script"
  step "finalize-$run"   06_finalize.sh "$run"
done

step "rank$SUF" 12_rank.sh
log "ALL DONE. Results: $RUNS/ranking$SUF/  (logs: $LOGS)"
