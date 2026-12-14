#!/bin/bash
# 2D wave with the 11 April 2022 configuration (commit 9e7d792 of train_2d_wave.py).
# Copy this file, patch_0411.py and check_ref_accum.py to a detached checkout of 9e7d792;
# run `python patch_0411.py` there, then submit from that checkout:
#   sbatch wave2d_0411.sbatch 2       # smoke test: 2 epochs, prints peak memory per GPU
#   sbatch wave2d_0411.sbatch         # full run: 5000 epochs
#   SEED=1 sbatch wave2d_0411.sbatch  # another seed
# VENV is the virtual environment of the main checkout (numpy<2, torch with CUDA).
# One GPU: DataParallel then passes the batch through unchanged.
# Interactive (no SLURM): bash wave2d_0411.sbatch 2
#SBATCH -J dafx22-wave2d-0411
#SBATCH -o %x.o%j
#SBATCH -A pilot_andrena
#SBATCH -p andrena
#SBATCH -n 12                  # 12 cores per GPU
#SBATCH --cpus-per-gpu=12
#SBATCH -t 96:0:0
#SBATCH --mem-per-cpu=7500M
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL

set -euo pipefail

# No cd: sbatch starts in the submission folder, and `bash` in the current folder.
# (SLURM_SUBMIT_DIR is wrong inside an interactive allocation: it is where salloc ran.)
source "${VENV:-../DAFX22_FNO/.venv}/bin/activate"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Width-16 REF needs 41.5 GiB at batch 400: train it in exact micro-batches of 200
export REF_MICRO_BATCH=${REF_MICRO_BATCH:-200}

# Stop at once if this is not the patched 9e7d792 checkout
[ "$(git rev-parse --short=7 HEAD)" = 9e7d792 ] || { echo "ERROR: HEAD is not 9e7d792: wrong folder"; exit 1; }
grep -q REF_MICRO_BATCH train_2d_wave.py || { echo "ERROR: run python patch_0411.py first"; exit 1; }

EPOCHS=${1:-5000}
SEED=${SEED:-0}
echo "commit=$(git rev-parse --short HEAD) epochs=$EPOCHS seed=$SEED host=$(hostname)"
git diff --stat
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# The 11 April script sets no seed: seed numpy (data) and torch (weights) first.
python - "$EPOCHS" "$SEED" <<'EOF'
import random
import runpy
import sys

import numpy as np
import torch

epochs, seed = sys.argv[1], int(sys.argv[2])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
sys.argv = ["train_2d_wave.py", epochs]
sys.path.insert(0, ".")  # import dafx22_fno of this checkout (9e7d792)
try:
    runpy.run_path("train_2d_wave.py", run_name="__main__")
finally:
    for i in range(torch.cuda.device_count()):
        peak = torch.cuda.max_memory_allocated(i) / 2**30
        print(f"\ncuda:{i} peak allocated {peak:.1f} GiB")
EOF
