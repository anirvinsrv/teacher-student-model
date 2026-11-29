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
