#!/usr/bin/env bash
# Step 12 (MIST, CPU): compare the teacher and the four students case by case,
# with pairwise Wilcoxon tests. Output: $RUNS/ranking/  (or ranking_f<percent>/
# for LABEL_FRACTION < 1).
source "$(dirname "$0")/common.sh"
runs=(teacher student-base student-mae student-kd student-mae-kd)
csvs=() names=()
for r in "${runs[@]}"; do csvs+=("$RUNS/$r$SUF/results.csv"); names+=("$r$SUF"); done
out="$RUNS/ranking$SUF"
mkdir -p "$out"
mist_rank --results "${csvs[@]}" --names "${names[@]}" \
          --output-csv "$out/summary.csv" \
          --output-detailed-csv "$out/per_metric.csv" \
          --significance-csv "$out/significance.csv"
log "ranking written to $out/"
