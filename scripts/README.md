# Running the MIST + MISFIT teacher–student pipeline on a GPU VM

Plain bash scripts for a Linux computer (or Linux VM) with NVIDIA GPUs. No
Kubernetes or other cluster tools are needed. Each script is one step, so a
job system can also run them one at a time (e.g. `bash 05_teacher_train.sh 2`
= teacher, fold 2). **The full walk-through, with every command to type, is in
`Stage_Guide_and_Action_Plan.pdf` (Part 3).**

Versions (pinned in `config.sh`, checked 2026-11-26): MIST 3.0.0, MISFIT
0.3.0-alpha (has `resenc-pocket` built in), PyTorch 2.9.1 + CUDA 12.8,
cuDNN ≥ 9.15.

## Quick start (on the VM)

    sudo apt-get update && sudo apt-get install -y python3-venv python3-dev build-essential git tmux
    cd ~/Teacher_Student/scripts
    nano config.sh                        # set WORK and GPUS (see nvidia-smi)
    bash 00_setup_env.sh                  # once: PyTorch, MIST, MISFIT, mist_kd, checks
    bash prepare_data.sh                  # once: LiTS + unlabelled CT, dataset.json, unlabeled.csv
    tmux new -s kd                        # a session that survives SSH disconnects
    SMOKE=1 bash run_all.sh               # 2-epoch test of every step, fold 0 only
    bash run_all.sh 2>&1 | tee -a ~/run_all.log   # the real study
    # detach: Ctrl+B then D     re-attach later: tmux attach -t kd
    bash status.sh                        # progress, GPU use, disk

Results: `$WORK/runs/ranking/`. Logs: `$WORK/runs/_logs/`.
Run `run_all.sh` again after any interruption: finished steps are skipped and
training resumes from checkpoints.

## The steps

| Script | Tool | What it does | Needs |
|---|---|---|---|
| 00_setup_env.sh | — | venv, PyTorch, MIST, MISFIT, cuDNN fix, mist_kd, checks | NVIDIA driver, gcc |
| prepare_data.sh | MIST | download MSD Task03 (=LiTS) + unlabelled CT, convert, fix classes, unlabeled.csv | internet, disk |
| 01_download_nnfoundation.sh | — | nnFoundationCNN weights | internet |
| 02_mist_plan.sh | MIST | analyze, fix 1 mm / 128³, preprocess, copy config to all runs | LiTS |
| 03_misfit_index.sh | MISFIT | index unlabelled scans | unlabeled.csv |
| 04_misfit_teacher_adapt.sh | MISFIT | continue nnFoundationCNN's MAE on your CT | 01, 03 |
| 05_teacher_train.sh [folds] | MIST | teacher `resenc`, one per fold | 02, 04 |
| 06_finalize.sh RUN | MIST | merge folds → results.csv | all folds of RUN |
| 07_misfit_student_pretrain.sh | MISFIT | MAE pretraining of `resenc-pocket` | 03 |
| 08_student_base.sh [folds] | MIST | S-BASE (control) | 02 |
| 09_student_mae.sh [folds] | MIST | S-MAE (control) | 02, 07 |
| 10_student_kd.sh [folds] | MIST+KD | S-KD (control) | 05 |
| 11_student_mae_kd.sh [folds] | MIST+KD | **S-MAE-KD (full method)** | 05, 07 |
| 12_rank.sh | MIST | compare all five, Wilcoxon tests | all finalized |
| status.sh | — | progress check, any time | — |

## Label efficiency (10/25/50% of the labels)

After the 100% study:

    LABEL_FRACTION=0.25 bash run_all.sh 2>&1 | tee -a ~/run_all_f25.log

MISFIT steps are reused (they use no labels). The teacher and the four
students are retrained on a fixed, nested subset of each fold's training cases
(`runs/base/label_subset_f25.csv`, seed `SUBSET_SEED`), in folders
`teacher_f25`, `student-base_f25`, ...; results in `runs/ranking_f25/`.
Held-out cases are never removed. Code: `code/mist_kd/mist_kd/label_subset.py`
(plain arms run `python -m mist_kd.train_subset`, i.e. mist_train + subset).

`code/add_misfit_resenc_pocket.py` is only for MISFIT 0.2.0-alpha; setup runs
it only if the installed MISFIT lacks `resenc-pocket`.

## GPUs
- `GPUS="0"`: one GPU; folds run one after another.
- `GPUS="0 1 2 3"`: folds run four at a time, one per GPU; MISFIT uses all four.
- Check your GPUs with `nvidia-smi`. BF16 (fast mixed precision) needs an
  Ampere-or-newer GPU (A100, A10, L4, L40S, H100, RTX 30xx/40xx); on older
  ones (V100, T4) MIST falls back to FP32, which is slower.
