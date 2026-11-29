# OPTIONAL. Only if your GPU system runs jobs in containers (Docker, Podman,
# Apptainer/Singularity, or a container-based job system). Without containers,
# use scripts/00_setup_env.sh instead.
# One image for every pipeline step: MIST + MISFIT + the teacher-student code
# + the scripts (in /opt/kd/scripts). Build from the Teacher_Student folder:
#   docker build -f docker/Dockerfile -t mist-misfit-kd:0.1 .
# Run a step with your work folder and GPUs mounted, e.g.:
#   docker run --gpus all --shm-size=16g -v /path/to/work:/work -e WORK=/work \
#     mist-misfit-kd:0.1 bash /opt/kd/scripts/run_all.sh
#
# Base: the official MIST image (PyTorch 2.9.1, CUDA 12.8, cuDNN >= 9.15, C
# compiler for torch.compile, numeric-UID friendly). Pinned to MIST 3.0.0, the
# version used for the whole study (scripts/config.sh).
ARG MIST_IMAGE=mistmedical/mist:3.0.0
FROM ${MIST_IMAGE}

USER root

# MISFIT 0.3.0-alpha (has resenc-pocket built in). Installing it puts back the
# cuDNN 9.10 that PyTorch 2.9 pins, so upgrade cuDNN again afterwards, as
# MISFIT's own image does.
RUN pip install --no-cache-dir "misfit-medical==0.3.0a0" huggingface_hub \
 && pip install --no-cache-dir -U "nvidia-cudnn-cu12>=9.15"

# The distillation package and the step scripts.
COPY code/mist_kd /opt/kd/mist_kd
COPY scripts /opt/kd/scripts
RUN pip install --no-cache-dir --no-deps /opt/kd/mist_kd

# Fail the build early if anything is missing or incompatible.
RUN python -c "import torch, mist, misfit, mist_kd.distill_trainer; \
from misfit.models.model_registry import list_registered_models as m; \
assert 'resenc-pocket' in m(), m(); c = torch.backends.cudnn.version(); \
assert c and c >= 91500, c; print('image OK, cuDNN', c)"

# Short, local, executable temp dirs (see MIST docs, Docker section).
ENV TMPDIR=/tmp TRITON_CACHE_DIR=/tmp/triton
WORKDIR /work
