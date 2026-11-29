# Teacher–student pocket model: MIST + MISFIT pipeline

Code for a liver-tumor segmentation study on LiTS: a large teacher
(MIST `resenc`, started from nnFoundationCNN and adapted by MISFIT) distils
into a 57x smaller pocket student (MIST `resenc-pocket`, MAE-pretrained by
MISFIT). Versions: MIST 3.0.0, MISFIT 0.3.0-alpha, PyTorch 2.9.1 (CUDA 12.8).

MIST and MISFIT are **not** modified. They are installed from PyPI by
`scripts/00_setup_env.sh`; the teacher–student code is the separate package
`code/mist_kd`, which imports them.

## Contents

| Path | What it is |
|---|---|
| `code/mist_kd/` | teacher–student package: `distill_trainer.py` (KD loss), `train_distill.py`, `label_subset.py`, `train_subset.py` |
| `scripts/` | the pipeline, one script per step; `config.sh` is the only file to edit; `run_all.sh` runs everything |
| `docker/Dockerfile` | optional, only for container systems |
| `code/add_misfit_resenc_pocket.py` | only for the old MISFIT 0.2.0; not used with 0.3.0 |
| `archive_kubernetes/` | old Kubernetes version, not used |

## Quick start on a Linux GPU VM

    git clone https://github.com/YOURNAME/teacher-student-model.git ~/Teacher_Student
    sudo apt-get update && sudo apt-get install -y python3-venv python3-dev build-essential tmux curl
    cd ~/Teacher_Student/scripts
    nano config.sh                       # set WORK (big disk) and GPUS (see nvidia-smi)
    bash 00_setup_env.sh                 # PyTorch, MIST, MISFIT, mist_kd + checks
    tmux new -s kd                       # survives SSH disconnects (detach: Ctrl+B, D)
    bash prepare_data.sh                 # LiTS + unlabelled CT (downloads)
    bash 01_download_nnfoundation.sh     # nnFoundationCNN weights
    SMOKE=1 bash run_all.sh              # 2-epoch test of every step
    bash run_all.sh 2>&1 | tee -a ~/run_all.log            # the real study
    LABEL_FRACTION=0.25 bash run_all.sh 2>&1 | tee -a ~/run_all_f25.log   # optional

Progress: `bash status.sh`. Results: `$WORK/runs/ranking/`.
Updating after a change on GitHub: `cd ~/Teacher_Student && git pull`, then
`pip install --no-deps --force-reinstall ~/Teacher_Student/code/mist_kd`
(inside the environment: `source $WORK/venv/bin/activate`) if `code/mist_kd` changed.

Data, results and model weights are **not** stored in this repository (see
`.gitignore`); the scripts download or create them on the VM.
