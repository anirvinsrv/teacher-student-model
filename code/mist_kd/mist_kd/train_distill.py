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
