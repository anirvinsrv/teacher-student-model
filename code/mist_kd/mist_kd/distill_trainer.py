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
