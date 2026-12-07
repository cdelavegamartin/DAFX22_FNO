#!/bin/bash
# 2D wave, original vs full-spectrum FourierConv2d (issue #2): one array task per line
# of analysis/spectral_truncation/wave2d_sweep_runs.txt:
#   lines 1-6:   {original, full} x seeds 0-2 at width 8 (the paper)
#   lines 7-15:  width control for the parameter count, seeds 0-2 each:
#                original width 11 (7-9), original width 12 (10-12), full width 6 (13-15)
# Every task trains FGRU, FRNN and REF together with joint clipping, as in the paper;
# the width applies to FGRU and FRNN, REF stays at width 8.
# Submit from the repository root, after `uv sync --extra cu126` and
# `uv run --extra cu126 python generate_dataset.py wave2d --steps 67`
# (output/datasets/wave2d-n_1024-steps_67-seed_0.npy, 66 output steps):
#   sbatch analysis/spectral_truncation/wave2d_sweep.sbatch           # all 15 runs
#   sbatch -a 7-15 analysis/spectral_truncation/wave2d_sweep.sbatch   # width control only
#   sbatch -a 1 analysis/spectral_truncation/wave2d_sweep.sbatch      # one line
# Arguments after the script name go to wave2d_sweep.py. A smoke test MUST write
# elsewhere, or --merge mixes it with the real runs, and each task to its own directory;
# run one per new configuration first to check GPU memory and the time per epoch:
#   for i in 7 10 13; do
#     sbatch -a $i analysis/spectral_truncation/wave2d_sweep.sbatch --epochs 1 --out-dir output/smoke/line_$i
#   done
#SBATCH -J dafx22-wave2d
#SBATCH -o %x.o%A_%a           # jobname.o<job id>_<array index>
#SBATCH -A pilot_andrena
#SBATCH -p andrena
#SBATCH -n 12                  # 12 cores
#SBATCH --cpus-per-gpu=12      # Andrena: 12 cores per GPU
#SBATCH -t 96:0:0              # 96 hour runtime (width-8 runs took less than 10 h)
#SBATCH --mem-per-cpu=7500M    # 12 * 7.5G = 90G total system RAM
#SBATCH --gres=gpu:1           # 1 GPU of any type
#SBATCH --mail-type=END,FAIL
#SBATCH --constraint="ampere|hopper"
#SBATCH -a 1-15

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
# Lets PyTorch grow its GPU memory blocks instead of leaving free gaps between them:
# more headroom near the 40 GB limit, same results (the width-8 runs ran without it)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN=$(sed -n "${SLURM_ARRAY_TASK_ID}p" analysis/spectral_truncation/wave2d_sweep_runs.txt)
echo "task=$SLURM_ARRAY_TASK_ID arguments: $RUN host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# shellcheck disable=SC2086
python analysis/spectral_truncation/wave2d_sweep.py $RUN --device cuda "$@"
