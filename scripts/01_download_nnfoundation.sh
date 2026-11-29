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
