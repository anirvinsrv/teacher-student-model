# ===========================================================================
# config.sh -- the ONLY file you normally edit. Every numbered script reads it.
# Plain bash; works on any Linux GPU computer (or WSL2 / a container).
# Any value can also be overridden for one run, e.g.:  GPUS="0 1" bash 05_teacher_train.sh
# ===========================================================================

# ---- Where things live on the GPU computer --------------------------------
WORK=${WORK:-$HOME/mist_kd_work}                     # everything is written under here
DATA_JSON=${DATA_JSON:-$WORK/data/liver_mist/dataset.json}   # LiTS in MIST format
UNLABELED_CSV=${UNLABELED_CSV:-$WORK/data/unlabeled.csv}     # column "path" (+ optional "group"); NO LiTS scans
VENV=${VENV:-$WORK/venv}                             # Python environment made by 00_setup_env.sh
NNF=${NNF:-$WORK/models/nnFoundationCNN/checkpoint_final.pth}

# ---- Software versions (pinned for the whole study; checked 2026-11-26) ----
MIST_VERSION=${MIST_VERSION:-3.0.0}                  # first stable 3.0 (2026-11-22); has resenc-pocket
MISFIT_VERSION=${MISFIT_VERSION:-0.3.0a0}            # 0.3.0-alpha (2026-11-19); has resenc-pocket built in
TORCH_VERSION=${TORCH_VERSION:-2.9.1}                # same PyTorch as the official MIST 3.0.0 image
# PyTorch build for your NVIDIA driver: "nvidia-smi" shows "CUDA Version: X" in
# its top-right corner. X >= 12.8 -> cu128 (default); 12.6/12.7 -> cu126.
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}

# ---- GPUs and folds --------------------------------------------------------
GPUS=${GPUS:-"0"}            # GPU ids, e.g. "0 1 2 3". Folds run one per GPU, in parallel.
FOLDS=${FOLDS:-"0 1 2 3 4"}  # cross-validation folds to train
CPU_WORKERS=${CPU_WORKERS:-8}

# ---- Planning (shared by every network) ------------------------------------
PATCH=${PATCH:-"128 128 128"}   # >= 128 per axis for full nnFoundationCNN transfer
SPACING=${SPACING:-"1 1 1"}     # mm, isotropic, as nnFoundationCNN was trained
BATCH=${BATCH:-2}

# ---- MISFIT pretraining ----------------------------------------------------
TEACHER_ADAPT_EPOCHS=${TEACHER_ADAPT_EPOCHS:-100}    # TBD
STUDENT_PRE_EPOCHS=${STUDENT_PRE_EPOCHS:-1000}       # TBD
STEPS_PER_EPOCH=${STEPS_PER_EPOCH:-250}              # TBD

# ---- Distillation (TBD: choose on the cross-validation folds) -------------
KD_LAMBDA=${KD_LAMBDA:-0.5}
KD_TAU=${KD_TAU:-2.0}
KD_BETA=${KD_BETA:-0.0}        # >0 adds attention transfer (needs compile off; the plan step sets it)

# ---- Label efficiency: fraction of each fold's training labels -------------
# 1 = all labels (the main study, run folders "teacher", "student-base", ...).
# e.g. LABEL_FRACTION=0.25 bash run_all.sh  -> new folders "teacher_f25", ...
# Only the MIST runs (teacher + 4 students) are repeated; the MISFIT runs use
# no labels and are shared. Subsets are nested (10% inside 25% inside 50%)
# and the held-out cases of every fold are always all scored.
LABEL_FRACTION=${LABEL_FRACTION:-1}
SUBSET_SEED=${SUBSET_SEED:-42}

# ---- Extra flags added to every MIST training command ---------------------
EXTRA_TRAIN_ARGS=${EXTRA_TRAIN_ARGS:-""}

# ---- Smoke test: SMOKE=1 bash run_all.sh  (tiny, separate results folder) --
if [[ "${SMOKE:-0}" == 1 ]]; then
  FOLDS="0"
  EXTRA_TRAIN_ARGS="--epochs 2 --warmup-epochs 0"   # MIST requires warmup < epochs
  TEACHER_ADAPT_EPOCHS=2; STUDENT_PRE_EPOCHS=2; STEPS_PER_EPOCH=5
  RUNS_NAME=runs_smoke
fi

NUMPY=${NUMPY:-$WORK/numpy}
RUNS=${RUNS:-$WORK/${RUNS_NAME:-runs}}
LOGS=${LOGS:-$RUNS/_logs}
