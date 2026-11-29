#!/usr/bin/env bash
# make_teacher_student_files.sh -- recreates the MIST + MISFIT teacher-student
# code and scripts on a Linux VM, without any zip file.
#
#   bash make_teacher_student_files.sh              # writes ~/Teacher_Student
#   bash make_teacher_student_files.sh /data/TS     # or another folder
#
# It only CREATES files in that folder. It does not touch MIST or MISFIT:
# those are installed by pip (scripts/00_setup_env.sh), and mist_kd is a
# separate package that imports them.
set -euo pipefail
DEST=${1:-$HOME/Teacher_Student}
mkdir -p "$DEST/code/mist_kd/mist_kd" "$DEST/scripts"
cd "$DEST"

echo 'writing code/mist_kd/pyproject.toml'
cat > 'code/mist_kd/pyproject.toml' <<'KD_FILE_END_00'
[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project]
name = "mist-kd"
version = "0.1.0"
description = "Teacher-student knowledge distillation for MIST segmentation models."
requires-python = ">=3.10"
# MIST itself is installed separately (pinned in the Dockerfile).
dependencies = ["pandas", "numpy"]

[project.scripts]
mist_train_distill = "mist_kd.train_distill:main"
mist_train_subset = "mist_kd.train_subset:main"
mist_kd_label_subset = "mist_kd.label_subset:main"

[tool.setuptools.packages.find]
include = ["mist_kd*"]
KD_FILE_END_00

echo 'writing code/mist_kd/mist_kd/__init__.py'
cat > 'code/mist_kd/mist_kd/__init__.py' <<'KD_FILE_END_01'
"""Knowledge distillation (teacher-student) training for MIST."""

__version__ = "0.1.0"
KD_FILE_END_01

echo 'writing code/mist_kd/mist_kd/distill_trainer.py'
cat > 'code/mist_kd/mist_kd/distill_trainer.py' <<'KD_FILE_END_02'
"""Teacher-student (knowledge distillation) trainer for MIST.

A frozen, already fine-tuned MIST "teacher" (e.g. ``resenc`` initialized from
nnFoundationCNN) guides a small "student" (e.g. ``resenc-pocket``) during
MIST's normal supervised training. For every training patch, the loss is

    L = (1 - lambda) * L_seg(student, label)
        + lambda * tau^2 * KL(softmax(teacher / tau) || softmax(student / tau))
        + beta * L_AT(encoder features)

where L_seg is MIST's own loss (dice_ce by default), the KL term is voxel-wise
logit distillation (Hinton et al., 2015) and L_AT is optional, parameter-free
attention transfer between matching encoder stages (Zagoruyko & Komodakis,
2017). Only the student is updated; the teacher never receives gradients.

Written against MIST 3.0.0rc0 (commit 42500f2) and re-checked against MIST
3.0.0 (commit c3e14d8, no trainer changes): it overrides
``Patch3DTrainer.training_step`` and ``BaseTrainer.train_fold``. Re-check both
methods if you upgrade MIST.

Settings are read from environment variables, so MIST's own command-line
parser is reused unchanged:

    MIST_KD_TEACHER_RESULTS  (required) teacher's MIST results folder; it must
                             contain config.json and models/fold_<j>.pt
    MIST_KD_LAMBDA           weight of the distillation term   (default 0.5)
    MIST_KD_TAU              softmax temperature                (default 2.0)
    MIST_KD_FEATURE_WEIGHT   weight beta of attention transfer  (default 0.0)
"""

import os
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from mist.models import model_loader
from mist.training.trainers.patch_3d_trainer import Patch3DTrainer
from mist.training.trainers.trainer_constants import TrainerConstants as constants
from mist.utils import hardware, io

from mist_kd.label_subset import COPY_NAME, LabelSubsetMixin, same_subset


def _unwrap(module: torch.nn.Module) -> torch.nn.Module:
    """Return the plain model inside DDP and torch.compile wrappers."""
    while True:
        if hasattr(module, "module"):  # DistributedDataParallel
            module = module.module
        elif hasattr(module, "_orig_mod"):  # torch.compile
            module = module._orig_mod
        else:
            return module


def _check_same_setup(teacher_dir: Path, teacher_cfg: dict, student_cfg: dict,
                      student_dir: Path) -> None:
    """Fail early if teacher and student would not see identical inputs or folds."""
    for key in ("patch_size", "target_spacing"):
        t = teacher_cfg["spatial_config"][key]
        s = student_cfg["spatial_config"][key]
        if t != s:
            raise ValueError(
                f"Teacher and student spatial_config.{key} differ ({t} vs {s}). "
                "Both must be trained on the same preprocessed data and patch "
                "size; set --patch-size explicitly for both."
            )
    if teacher_cfg["training"]["nfolds"] != student_cfg["training"]["nfolds"]:
        raise ValueError("Teacher and student use a different number of folds.")

    # The teacher of fold j must never have trained on fold j's held-out cases.
    t_csv, s_csv = teacher_dir / "train_paths.csv", student_dir / "train_paths.csv"
    if t_csv.exists() and s_csv.exists():
        t_folds = pd.read_csv(t_csv).set_index("id")["fold"]
        s_folds = pd.read_csv(s_csv).set_index("id")["fold"]
        common = t_folds.index.intersection(s_folds.index)
        if len(common) != len(s_folds) or (t_folds[common] != s_folds[common]).any():
            raise ValueError(
                "Teacher and student fold assignments differ (train_paths.csv). "
                "Copy the same analysis results into both results folders."
            )


def _attention_map(feature: torch.Tensor) -> torch.Tensor:
    """Channel-averaged squared activation, flattened and L2-normalized."""
    a = feature.float().pow(2).mean(dim=1).flatten(start_dim=1)
    return F.normalize(a, dim=1)


class DistillTrainer(LabelSubsetMixin, Patch3DTrainer):
    """MIST's patch trainer with an added teacher-student distillation term.

    With MIST_KD_LABEL_SUBSET set, it also trains on a fixed fraction of each
    fold's labels (see label_subset.py), and requires that the teacher was
    trained on exactly the same subset.
    """

    def __init__(self, mist_args):
        super().__init__(mist_args)
        teacher_dir = os.environ.get("MIST_KD_TEACHER_RESULTS")
        if not teacher_dir:
            raise ValueError("Set MIST_KD_TEACHER_RESULTS to the teacher's results folder.")
        self.kd_teacher_dir = Path(teacher_dir)
        self.kd_lambda = float(os.environ.get("MIST_KD_LAMBDA", "0.5"))
        self.kd_tau = float(os.environ.get("MIST_KD_TAU", "2.0"))
        self.kd_beta = float(os.environ.get("MIST_KD_FEATURE_WEIGHT", "0.0"))
        if not 0.0 <= self.kd_lambda <= 1.0 or self.kd_tau <= 0 or self.kd_beta < 0:
            raise ValueError("Need 0 <= MIST_KD_LAMBDA <= 1, MIST_KD_TAU > 0, "
                             "MIST_KD_FEATURE_WEIGHT >= 0.")
        self.kd_teacher_config = io.read_json_file(str(self.kd_teacher_dir / "config.json"))
        _check_same_setup(self.kd_teacher_dir, self.kd_teacher_config, self.config,
                          Path(mist_args.results))
        # A teacher trained on more labels than its student would leak them.
        if not same_subset(self.kd_teacher_dir / COPY_NAME, Path(mist_args.results) / COPY_NAME):
            raise ValueError(
                f"Teacher ({self.kd_teacher_dir}) and student ({mist_args.results}) were "
                f"trained on different label subsets ({COPY_NAME}). Train the teacher "
                "with the same LABEL_FRACTION first."
            )
        if self.kd_beta > 0 and self.config["training"].get("compile", False):
            raise ValueError("Attention transfer uses forward hooks; set "
                             "training.compile to false in config.json.")
        self._kd_fold = None
        self._kd_teacher = None  # loaded lazily inside each training process

    def train_fold(self, fold: int, rank: int, world_size: int) -> None:
        self._kd_fold = fold
        self._kd_teacher = None
        return super().train_fold(fold, rank, world_size)

    def _teacher(self, device: torch.device) -> torch.nn.Module:
        """Load the frozen teacher trained on this fold, on this process's device."""
        if self._kd_teacher is None:
            weights = self.kd_teacher_dir / "models" / f"fold_{self._kd_fold}.pt"
            if not weights.exists():
                raise FileNotFoundError(f"No teacher model for fold {self._kd_fold}: {weights}")
            teacher = model_loader.load_model_from_config(str(weights), self.kd_teacher_config)
            teacher = teacher.to(device).eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
            self._kd_teacher = teacher
        return self._kd_teacher

    def training_step(self, **kwargs) -> torch.Tensor:
        state = kwargs["state"]
        batch = kwargs["data"]
        model = state["model"]
        optimizer = state["optimizer"]
        criterion = state["loss_function"]
        alpha = state["alpha"]

        image = batch["image"]
        label = batch["label"]
        dtm = batch.get("dtm", None)

        max_norm = self.config["training"].get("grad_clip_norm", constants.GRAD_CLIP_VALUE)
        amp_enabled = self.config["training"]["amp"]
        teacher = self._teacher(image.device)

        features = {}
        hooks = []
        if self.kd_beta > 0:
            hooks.append(_unwrap(model).encoder.register_forward_hook(
                lambda _m, _i, out: features.__setitem__("student", out)))
            hooks.append(teacher.encoder.register_forward_hook(
                lambda _m, _i, out: features.__setitem__("teacher", out)))

        optimizer.zero_grad()
        try:
            with hardware.autocast_context(amp_enabled):
                output = model(image)
                with torch.no_grad():
                    teacher_out = teacher(image)
        finally:
            for hook in hooks:
                hook.remove()

        teacher_logits = teacher_out["prediction"] if isinstance(teacher_out, dict) else teacher_out
        student_logits = output["prediction"].float()
        deep_sup = output.get("deep_supervision", None)
        if deep_sup is not None:
            deep_sup = tuple(extra.float() for extra in deep_sup)

        # 1) MIST's own supervised loss, computed in FP32.
        seg_loss = criterion(
            y_true=label, y_pred=student_logits, y_supervision=deep_sup, alpha=alpha, dtm=dtm
        )

        # 2) Voxel-wise logit distillation: tau^2 * KL(p_teacher || p_student).
        tau = self.kd_tau
        log_p_student = F.log_softmax(student_logits / tau, dim=1)
        log_p_teacher = F.log_softmax(teacher_logits.float() / tau, dim=1)
        kd_loss = F.kl_div(log_p_student, log_p_teacher, log_target=True,
                           reduction="none").sum(dim=1).mean() * tau**2

        loss = (1.0 - self.kd_lambda) * seg_loss + self.kd_lambda * kd_loss

        # 3) Optional attention transfer between matching encoder stages.
        if self.kd_beta > 0:
            s_feats, t_feats = features.get("student"), features.get("teacher")
            if not isinstance(s_feats, (list, tuple)) or not isinstance(t_feats, (list, tuple)):
                raise RuntimeError("Encoder hooks did not return per-stage feature lists.")
            at_loss = sum(
                (_attention_map(s) - _attention_map(t)).pow(2).sum(dim=1).mean()
                for s, t in zip(s_feats, t_feats, strict=True)
            ) / len(s_feats)
            loss = loss + self.kd_beta * at_loss

        scaler = state["grad_scaler"]
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
        scaler.step(optimizer)
        scaler.update()
        return loss
KD_FILE_END_02

echo 'writing code/mist_kd/mist_kd/train_distill.py'
cat > 'code/mist_kd/mist_kd/train_distill.py' <<'KD_FILE_END_03'
"""Command-line entry point: ``mist_train`` with teacher-student distillation.

Accepts exactly the same flags as ``mist_train`` (it reuses MIST's parser,
fold handling and finalization) and swaps in ``DistillTrainer``. Configure the
teacher with the MIST_KD_* environment variables described in
``distill_trainer.py``.

    MIST_KD_TEACHER_RESULTS=/work/runs/teacher \
    python -m mist_kd.train_distill --numpy /work/numpy \
        --results /work/runs/student_kd --model resenc-pocket \
        --patch-size 128 128 128 --folds 0
"""

from mist.cli import train_entrypoint

from mist_kd.distill_trainer import DistillTrainer


def main(argv: list[str] | None = None) -> None:
    train_entrypoint.Patch3DTrainer = DistillTrainer
    train_entrypoint.train_entry(argv)


if __name__ == "__main__":
    main()
KD_FILE_END_03

echo 'writing code/mist_kd/mist_kd/label_subset.py'
cat > 'code/mist_kd/mist_kd/label_subset.py' <<'KD_FILE_END_04'
"""Label-efficiency experiments: train on a fixed fraction of each fold's labels.

For a fraction f, the training cases of fold j (every case whose fold is not
j) are put in a random order once, with a fixed seed, and the first
ceil(f * n) of them are kept. The held-out cases of fold j are NOT touched, so
every case is still predicted and scored exactly as in a 100% run.

Subsets are nested: the order of each fold does not depend on f, so the 10%
subset of a fold lies inside its 25% subset, which lies inside its 50% subset.
That makes the fractions directly comparable.

1. Make the subset file once per fraction (02_mist_plan.sh / common.sh do it):

       python -m mist_kd.label_subset --paths RESULTS/train_paths.csv \\
           --fraction 0.25 --seed 42 --output label_subset_f25.csv

2. Point any MIST training run at it with the environment variable
   MIST_KD_LABEL_SUBSET. ``LabelSubsetMixin`` then drops the other training
   cases of each fold right after MIST has built its fold lists. The plain arms
   use ``python -m mist_kd.train_subset`` (= mist_train + this mixin); the
   distilled arms use ``python -m mist_kd.train_distill``, whose trainer
   includes the mixin too.

Fairness: the subset is copied into every results folder as
``label_subset.csv``. A folder can only ever hold one subset, and
DistillTrainer refuses a teacher trained on a different subset than its
student (the teacher must not have seen labels the student may not use).
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

ENV_VAR = "MIST_KD_LABEL_SUBSET"
COPY_NAME = "label_subset.csv"


def make_label_subset(paths: pd.DataFrame, fraction: float, seed: int = 42) -> pd.DataFrame:
    """Return the kept training cases of every fold, as columns (fold, id)."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    rows = []
    for fold in sorted(int(f) for f in paths["fold"].unique()):
        train_ids = sorted(paths.loc[paths["fold"] != fold, "id"].astype(str))
        order = np.random.default_rng(seed + fold).permutation(len(train_ids))
        n_keep = max(1, math.ceil(fraction * len(train_ids)))
        rows += [{"fold": fold, "id": train_ids[i]} for i in sorted(order[:n_keep])]
    return pd.DataFrame(rows, columns=["fold", "id"])


def read_label_subset(path: str | Path) -> dict[int, set[str]]:
    """Read a subset file into {fold: set of kept training ids}."""
    df = pd.read_csv(path, dtype={"id": str})
    if list(df.columns) != ["fold", "id"]:
        raise ValueError(f"{path}: expected columns fold,id, got {list(df.columns)}")
    return {int(f): set(g["id"]) for f, g in df.groupby("fold")}


def same_subset(a: str | Path | None, b: str | Path | None) -> bool:
    """True if both files are absent, or both exist with the same contents."""
    a_exists = a is not None and Path(a).is_file()
    b_exists = b is not None and Path(b).is_file()
    if not a_exists and not b_exists:
        return True
    if a_exists != b_exists:
        return False
    return read_label_subset(a) == read_label_subset(b)


def _npy_id(path: str) -> str:
    name = Path(path).name
    return name[: -len(".npy")] if name.endswith(".npy") else name


class LabelSubsetMixin:
    """Keep only the listed training cases of each fold (MIST BaseTrainer mixin).

    Put it before the MIST trainer class: ``class T(LabelSubsetMixin, Patch3DTrainer)``.
    Without MIST_KD_LABEL_SUBSET the trainer behaves exactly like MIST's.
    """

    def _setup_folds(self) -> None:  # called once by BaseTrainer.__init__
        super()._setup_folds()
        results_dir = Path(self.mist_args.results)
        copy = results_dir / COPY_NAME
        subset_path = os.environ.get(ENV_VAR)

        if not subset_path:
            if copy.exists():
                raise ValueError(
                    f"{copy} exists, so this results folder was trained on a label "
                    f"subset, but {ENV_VAR} is not set. Use a fresh results folder."
                )
            return
        if not same_subset(subset_path, copy) and copy.exists():
            raise ValueError(
                f"{copy} differs from {subset_path}: this results folder was trained "
                "on another label subset. Use a fresh results folder."
            )
        if self.config["training"].get("val_percent", 0.0) > 0.0:
            raise ValueError("Label subsets need training.val_percent = 0 (MIST's default).")

        keep = read_label_subset(subset_path)
        min_steps = self.config["training"]["min_steps_per_epoch"]
        summary = []
        for fold, data in self.folds.items():
            if fold not in keep:
                raise ValueError(f"{subset_path} has no cases for fold {fold}.")
            ids = keep[fold]
            mask = [_npy_id(p) in ids for p in data["train_images"]]
            found = {_npy_id(p) for p, m in zip(data["train_images"], mask) if m}
            if found != ids:
                bad = sorted(ids - found)[:5]
                raise ValueError(f"{subset_path}: not training cases of fold {fold}: {bad}")
            for key in ("train_images", "train_labels", "train_dtms"):
                if data.get(key) is not None:
                    data[key] = [p for p, m in zip(data[key], mask) if m]
            assert [_npy_id(p) for p in data["train_images"]] == [
                _npy_id(p) for p in data["train_labels"]
            ]
            data["steps_per_epoch"] = max(
                min_steps, math.ceil(len(data["train_images"]) / max(1, self.batch_size))
            )
            summary.append(f"fold {fold}: {len(data['train_images'])}")

        if not copy.exists():  # several fold processes may race here: write atomically
            tmp = copy.with_name(f".{COPY_NAME}.{os.getpid()}")
            pd.read_csv(subset_path, dtype={"id": str}).to_csv(tmp, index=False)
            os.replace(tmp, copy)
        print(f"Label subset {subset_path}: training cases " + ", ".join(summary), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--paths", required=True, help="MIST train_paths.csv (columns id, fold, ...)")
    parser.add_argument("--fraction", required=True, type=float, help="e.g. 0.25")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    ns = parser.parse_args(argv)
    paths = pd.read_csv(ns.paths, dtype={"id": str})
    subset = make_label_subset(paths, ns.fraction, ns.seed)
    Path(ns.output).parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(ns.output, index=False)
    counts = subset.groupby("fold").size().to_dict()
    print(f"{ns.output}: fraction {ns.fraction}, kept training cases per fold {counts}")


if __name__ == "__main__":
    main()
KD_FILE_END_04

echo 'writing code/mist_kd/mist_kd/train_subset.py'
cat > 'code/mist_kd/mist_kd/train_subset.py' <<'KD_FILE_END_05'
"""Command-line entry point: ``mist_train`` restricted to a label subset.

Accepts exactly the same flags as ``mist_train`` and swaps in a trainer that
keeps only the training cases listed in MIST_KD_LABEL_SUBSET (see
``label_subset.py``). Used for the teacher and the non-distilled students of a
label-efficiency run; without MIST_KD_LABEL_SUBSET it is plain mist_train.

    MIST_KD_LABEL_SUBSET=/work/runs/base/label_subset_f25.csv \\
    python -m mist_kd.train_subset --numpy /work/numpy \\
        --results /work/runs/student-base_f25 --model resenc-pocket \\
        --patch-size 128 128 128 --folds 0
"""

from mist.cli import train_entrypoint
from mist.training.trainers.patch_3d_trainer import Patch3DTrainer

from mist_kd.label_subset import LabelSubsetMixin


class SubsetTrainer(LabelSubsetMixin, Patch3DTrainer):
    """MIST's patch trainer, trained on a fixed subset of each fold's labels."""


def main(argv: list[str] | None = None) -> None:
    train_entrypoint.Patch3DTrainer = SubsetTrainer
    train_entrypoint.train_entry(argv)


if __name__ == "__main__":
    main()
KD_FILE_END_05

echo 'writing scripts/config.sh'
cat > 'scripts/config.sh' <<'KD_FILE_END_06'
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
KD_FILE_END_06

echo 'writing scripts/common.sh'
cat > 'scripts/common.sh' <<'KD_FILE_END_07'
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
KD_FILE_END_07

echo 'writing scripts/00_setup_env.sh'
cat > 'scripts/00_setup_env.sh' <<'KD_FILE_END_08'
#!/usr/bin/env bash
# Step 0 (once per computer): make a Python environment with PyTorch (CUDA),
# MIST, MISFIT and the distillation code (mist_kd), then check that the GPU,
# the compiler and every command work.
# Skip this step if you run everything inside the container image
# (docker/Dockerfile) -- that image already contains all of it.
#
# Needs: Linux with an NVIDIA driver ("nvidia-smi" works), Python >= 3.10 with
# venv, and gcc (torch.compile needs a C compiler). On Ubuntu/Debian:
#   sudo apt-get update && sudo apt-get install -y python3-venv python3-dev build-essential
# Then:  bash 00_setup_env.sh
source "$(dirname "$0")/common.sh"
CODE="$SCRIPTS/../code"

command -v nvidia-smi > /dev/null || { log "ERROR: nvidia-smi not found: no NVIDIA driver on this computer"; exit 1; }
command -v gcc > /dev/null || { log "ERROR: gcc not found; install it (Ubuntu: sudo apt-get install -y build-essential)"; exit 1; }
python3 -c 'import sys; assert sys.version_info >= (3, 10), sys.version' \
  || { log "ERROR: Python 3.10 or newer is needed"; exit 1; }

if [[ ! -f "$VENV/bin/activate" ]]; then
  log "creating Python environment in $VENV"
  python3 -m venv "$VENV"
  source "$VENV/bin/activate"
fi
python -m pip install --upgrade pip

log "installing PyTorch $TORCH_VERSION from $TORCH_INDEX"
python -m pip install "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"

log "installing MIST $MIST_VERSION and MISFIT $MISFIT_VERSION"
python -m pip install "mist-medical==$MIST_VERSION"
python -m pip install "misfit-medical==$MISFIT_VERSION" huggingface_hub
# PyTorch 2.9 pins cuDNN 9.10, which runs 3D BF16/FP16 convolutions ~3x too
# slowly (MIST docs). Upgrade it AFTER installing MISFIT, which puts 9.10 back.
# pip will warn that torch wants an older cuDNN: that is expected.
python -m pip install -U "nvidia-cudnn-cu12>=9.15"

# MISFIT >= 0.3.0 has resenc-pocket built in; older versions get our patch.
if ! python -c 'from misfit.models.model_registry import list_registered_models as m; assert "resenc-pocket" in m()' 2> /dev/null; then
  log "this MISFIT has no resenc-pocket: adding it with add_misfit_resenc_pocket.py"
  python "$CODE/add_misfit_resenc_pocket.py"
fi
log "installing mist_kd (teacher-student distillation)"
python -m pip install --no-deps "$CODE/mist_kd"

log "checking the installation"
python - <<'PY'
import torch, mist, misfit, mist_kd.distill_trainer
from importlib.metadata import version
from misfit.models.model_registry import list_registered_models as m
assert "resenc-pocket" in m(), m()
print("torch", torch.__version__, "| mist-medical", version("mist-medical"),
      "| misfit-medical", version("misfit-medical"))
print("CUDA available:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
assert torch.cuda.is_available(), "PyTorch cannot see a GPU: check TORCH_INDEX against nvidia-smi"
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}: {p.name}, {p.total_memory / 2**30:.0f} GB, BF16: {torch.cuda.is_bf16_supported()}")
c = torch.backends.cudnn.version()
print("cuDNN", c, "(OK)" if c and c >= 91500 else "(TOO OLD: mixed precision will be slow)")
print("environment OK")
PY
for c in mist_convert_msd mist_analyze mist_preprocess mist_train mist_finalize mist_rank misfit_index torchrun; do
  command -v "$c" > /dev/null || { log "ERROR: command $c not found"; exit 1; }
done
log "setup done"
KD_FILE_END_08

echo 'writing scripts/prepare_data.sh'
cat > 'scripts/prepare_data.sh' <<'KD_FILE_END_09'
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
KD_FILE_END_09

echo 'writing scripts/01_download_nnfoundation.sh'
cat > 'scripts/01_download_nnfoundation.sh' <<'KD_FILE_END_10'
#!/usr/bin/env bash
# Step 1: download the public nnFoundationCNN weights (CC-BY-SA-4.0, ~410 MB).
# TBD: confirm the file name on https://huggingface.co/MIC-DKFZ/nnFoundationCNN
# If the download ever needs a login, set HF_TOKEN before running.
source "$(dirname "$0")/common.sh"
if [[ -f "$NNF" ]]; then log "already downloaded: $NNF"; exit 0; fi
mkdir -p "$(dirname "$NNF")"
python - "$(dirname "$NNF")" <<'EOF'
import sys
from huggingface_hub import hf_hub_download
p = hf_hub_download(repo_id="MIC-DKFZ/nnFoundationCNN",
                    filename="checkpoint_final.pth", local_dir=sys.argv[1])
print("saved", p)
EOF
KD_FILE_END_10

echo 'writing scripts/02_mist_plan.sh'
cat > 'scripts/02_mist_plan.sh' <<'KD_FILE_END_11'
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
KD_FILE_END_11

echo 'writing scripts/03_misfit_index.sh'
cat > 'scripts/03_misfit_index.sh' <<'KD_FILE_END_12'
#!/usr/bin/env bash
# Step 3 (MISFIT, CPU only): index the unlabeled scans used by BOTH MISFIT
# steps (04 teacher, 07 student). unlabeled.csv has a "path" column and an
# optional "group" column (e.g. patient ID).
# No LiTS scans in it: cross-validation evaluates every LiTS case, so any
# LiTS image here would be seen before its own evaluation.
source "$(dirname "$0")/common.sh"
misfit_index --input "$UNLABELED_CSV" --output "$WORK/data/unlabeled_index.parquet" \
             --num-workers-index "$CPU_WORKERS"
log "index written: $WORK/data/unlabeled_index.parquet"
KD_FILE_END_12

echo 'writing scripts/04_misfit_teacher_adapt.sh'
cat > 'scripts/04_misfit_teacher_adapt.sh' <<'KD_FILE_END_13'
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
KD_FILE_END_13

echo 'writing scripts/05_teacher_train.sh'
cat > 'scripts/05_teacher_train.sh' <<'KD_FILE_END_14'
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
KD_FILE_END_14

echo 'writing scripts/06_finalize.sh'
cat > 'scripts/06_finalize.sh' <<'KD_FILE_END_15'
#!/usr/bin/env bash
# Step 6 (MIST): after ALL folds of a run have finished, merge the out-of-fold
# predictions and compute the metrics -> $RUNS/<run>/results.csv
# Usage: bash 06_finalize.sh teacher      (or student-base, student-mae,
#                                          student-kd, student-mae-kd)
source "$(dirname "$0")/common.sh"
run=${1:?give the run name, e.g. teacher}
gpus=($GPUS)
log "finalizing $run (log: $LOGS/finalize_${run}.log)"
CUDA_VISIBLE_DEVICES=${gpus[0]} mist_finalize --results "$RUNS/$run" --num-workers-evaluate 4 \
  > "$LOGS/finalize_${run}.log" 2>&1
log "done: $RUNS/$run/results.csv"
KD_FILE_END_15

echo 'writing scripts/07_misfit_student_pretrain.sh'
cat > 'scripts/07_misfit_student_pretrain.sh' <<'KD_FILE_END_16'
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
KD_FILE_END_16

echo 'writing scripts/08_student_base.sh'
cat > 'scripts/08_student_base.sh' <<'KD_FILE_END_17'
#!/usr/bin/env bash
# Step 8 (MIST): S-BASE (control) = resenc-pocket trained by plain MIST from
# random weights. No MISFIT, no teacher.
# Usage: bash 08_student_base.sh [folds...]   then: bash 06_finalize.sh student-base$SUF
source "$(dirname "$0")/common.sh"
folds_from_args "$@"
# shellcheck disable=SC2086
run_folds "student-base$SUF" \
  "${TRAIN_CMD[@]}" --numpy "$NUMPY" --model resenc-pocket --patch-size $PATCH
KD_FILE_END_17

echo 'writing scripts/09_student_mae.sh'
cat > 'scripts/09_student_mae.sh' <<'KD_FILE_END_18'
#!/usr/bin/env bash
# Step 9 (MIST): S-MAE (control) = resenc-pocket started from the
# MISFIT-pretrained encoder (step 7), trained by plain MIST. No teacher.
# Usage: bash 09_student_mae.sh [folds...]   then: bash 06_finalize.sh student-mae$SUF
source "$(dirname "$0")/common.sh"
folds_from_args "$@"
# shellcheck disable=SC2086
run_folds "student-mae$SUF" \
  "${TRAIN_CMD[@]}" --numpy "$NUMPY" --model resenc-pocket --patch-size $PATCH \
    --pretrained-weights "$RUNS/misfit-student/models/encoder_weights.pt" \
    --pretrained-config "$RUNS/misfit-student/config.json"
KD_FILE_END_18

echo 'writing scripts/10_student_kd.sh'
cat > 'scripts/10_student_kd.sh' <<'KD_FILE_END_19'
#!/usr/bin/env bash
# Step 10 (MIST + distillation): S-KD (control) = resenc-pocket from random
# weights, trained with the labels AND the frozen teacher of the same fold
# (and, with LABEL_FRACTION < 1, of the same label subset).
# Needs the finished teacher (step 5). Teacher and student share one GPU.
# Usage: bash 10_student_kd.sh [folds...]   then: bash 06_finalize.sh student-kd$SUF
source "$(dirname "$0")/common.sh"
folds_from_args "$@"
export MIST_KD_TEACHER_RESULTS="$RUNS/teacher$SUF"
export MIST_KD_LAMBDA="$KD_LAMBDA" MIST_KD_TAU="$KD_TAU" MIST_KD_FEATURE_WEIGHT="$KD_BETA"
# shellcheck disable=SC2086
run_folds "student-kd$SUF" \
  python -m mist_kd.train_distill --numpy "$NUMPY" --model resenc-pocket --patch-size $PATCH
KD_FILE_END_19

echo 'writing scripts/11_student_mae_kd.sh'
cat > 'scripts/11_student_mae_kd.sh' <<'KD_FILE_END_20'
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
KD_FILE_END_20

echo 'writing scripts/12_rank.sh'
cat > 'scripts/12_rank.sh' <<'KD_FILE_END_21'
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
KD_FILE_END_21

echo 'writing scripts/run_all.sh'
cat > 'scripts/run_all.sh' <<'KD_FILE_END_22'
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
KD_FILE_END_22

echo 'writing scripts/status.sh'
cat > 'scripts/status.sh' <<'KD_FILE_END_23'
#!/usr/bin/env bash
# Quick progress check while run_all.sh is working (safe to run any time):
#   bash status.sh
# Shows finished steps, the newest log lines of each running log, GPU use and
# free disk space.
source "$(dirname "$0")/common.sh"
echo "== finished steps ($RUNS/_done):"
ls -1tr "$RUNS/_done" 2> /dev/null | sed 's/^/   /' || echo "   none yet"
echo "== logs changed in the last 30 minutes:"
find "$LOGS" -name '*.log' -mmin -30 2> /dev/null | while read -r f; do
  echo "-- $f"; tail -n 3 "$f" | sed 's/^/   /'
done
echo "== GPUs:"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader \
  | sed 's/^/   /'
echo "== disk ($WORK):"
df -h "$WORK" | tail -n 1 | sed 's/^/   /'
KD_FILE_END_23

chmod +x scripts/*.sh
echo "Done: $(find . -type f | wc -l) files in $DEST"
echo "Checking syntax..."
for f in scripts/*.sh; do bash -n "$f" || echo "SYNTAX ERROR in $f"; done
python3 -m py_compile code/mist_kd/mist_kd/*.py && echo "Python files OK"
rm -rf code/mist_kd/mist_kd/__pycache__
echo "Next: nano $DEST/scripts/config.sh   then   bash $DEST/scripts/00_setup_env.sh"
