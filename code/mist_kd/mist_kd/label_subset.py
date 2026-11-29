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
