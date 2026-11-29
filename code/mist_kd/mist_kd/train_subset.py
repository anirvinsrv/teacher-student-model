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
