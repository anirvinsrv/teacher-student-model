# ===========================================================================
# common.sh -- shared helpers; every numbered script starts with
#   source "$(dirname "$0")/common.sh"
# Nothing here is specific to any cluster or scheduler: plain bash.
# ===========================================================================
set -euo pipefail
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPTS/config.sh"

export TMPDIR=/tmp                     # short, local temp dir (MIST needs this)
export TRITON_CACHE_DIR=/tmp/triton
export HF_HOME=${HF_HOME:-$WORK/hf_cache}

# Use the Python environment from 00_setup_env.sh if it exists
# (skip this when running inside the container image instead).
if [[ -f "$VENV/bin/activate" ]]; then source "$VENV/bin/activate"; fi

mkdir -p "$RUNS" "$LOGS"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# ---- Label fraction -> run-folder suffix and training command --------------
FRAC_PCT=$(awk -v f="$LABEL_FRACTION" 'BEGIN { if (f <= 0 || f > 1) exit 1; printf "%d", f * 100 + 0.5 }') \
  || { log "ERROR: LABEL_FRACTION must be in (0, 1], got '$LABEL_FRACTION'"; exit 1; }
if [[ $FRAC_PCT -eq 100 ]]; then SUF=""; else SUF="_f${FRAC_PCT}"; fi
SUBSET_CSV="$RUNS/base/label_subset${SUF}.csv"
# Plain (non-distilled) MIST training: mist_train itself for 100% labels,
# otherwise the same command with the label-subset trainer (mist_kd).
if [[ -z "$SUF" ]]; then TRAIN_CMD=(mist_train); else TRAIN_CMD=(python -m mist_kd.train_subset); fi

# prepare_run RUN: make the run folder from the shared plan (same config.json
# and folds as every other run) if it does not exist yet, and, for a label
# fraction, make the subset file once and point the trainers at it.
prepare_run() {
  local d="$RUNS/$1"
  if [[ ! -f "$d/config.json" ]]; then
    [[ -f "$RUNS/base/config.json" ]] || { log "ERROR: run 02_mist_plan.sh first"; exit 1; }
    mkdir -p "$d"
    cp "$RUNS/base/config.json" "$RUNS"/base/*paths.csv "$d/"
  fi
  if [[ -n "$SUF" ]]; then
    if [[ ! -f "$SUBSET_CSV" ]]; then
      python -m mist_kd.label_subset --paths "$RUNS/base/train_paths.csv" \
        --fraction "$LABEL_FRACTION" --seed "$SUBSET_SEED" --output "$SUBSET_CSV"
    fi
    export MIST_KD_LABEL_SUBSET="$SUBSET_CSV"
  else
    unset MIST_KD_LABEL_SUBSET
  fi
}

ngpus() { wc -w <<< "$GPUS" | tr -d ' '; }
gpu_list() { tr ' ' ',' <<< "$GPUS" | sed 's/,*$//'; }

# Folds given on the command line override FOLDS, e.g. "bash 05_teacher_train.sh 2"
folds_from_args() { if [[ $# -gt 0 ]]; then FOLDS="$*"; fi; }

wait_all() {
  local failed=0 p
  for p in "$@"; do wait "$p" || failed=1; done
  if [[ $failed -ne 0 ]]; then log "ERROR: at least one fold failed; read the logs in $LOGS"; exit 1; fi
}

# run_folds RUN COMMAND...
# Runs COMMAND once per fold, adding --results, --folds and --resume (if a
# checkpoint exists). Folds are spread over the GPUs in $GPUS: with one GPU
# they run one after another; with N GPUs, N run at the same time.
run_folds() {
  local run=$1; shift
  local -a gpus=($GPUS) pids=()
  local n=${#gpus[@]} i=0 j g resume logf
  prepare_run "$run"
  mkdir -p "$LOGS"
  for j in $FOLDS; do
    g=${gpus[$((i % n))]}
    resume=""
    if [[ -f "$RUNS/$run/checkpoints/fold_${j}_checkpoint.pt" ]]; then resume="--resume"; fi
    logf="$LOGS/${run}_fold${j}.log"
    log "$run: fold $j on GPU $g  (log: $logf)"
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$g "$@" --results "$RUNS/$run" --folds "$j" $resume $EXTRA_TRAIN_ARGS \
      > "$logf" 2>&1 &
    pids+=($!)
    i=$((i + 1))
    if [[ ${#pids[@]} -eq $n ]]; then wait_all "${pids[@]}"; pids=(); fi
  done
  if [[ ${#pids[@]} -gt 0 ]]; then wait_all "${pids[@]}"; fi
  log "$run: all folds finished"
}

# MISFIT pretraining on all GPUs of this computer (torchrun = PyTorch's launcher)
run_misfit() {
  local run=$1; shift
  local resume="" logf="$LOGS/${run}.log"
  if [[ -f "$RUNS/$run/checkpoints/checkpoint.pt" ]]; then resume="--resume"; fi
  log "$run: MISFIT on GPUs $GPUS  (log: $logf)"
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$(gpu_list) torchrun --standalone --nproc_per_node="$(ngpus)" \
    -m misfit.cli.train_entrypoint \
    --index "$WORK/data/unlabeled_index.parquet" --results "$RUNS/$run" \
    "$@" $resume > "$logf" 2>&1
  log "$run: finished"
}
