#!/bin/bash
# Linear string with the FourierConv1d initialisation of commit 10b0eb8 (randn), with
# analysis/gradient_clipping/clip_test_1d.py --init randn. One array task per seed:
#   task 1: seed 0    task 2: seed 1    task 3: seed 2
# Each: published configuration (joint clipping at 1), dataset seed 0, as the reference
# runs in analysis/gradient_clipping/results/ except the FourierConv1d weights of FGRU
# and FRNN.
# Submit from the root of a checkout of this branch that has .venv and the dataset
# (output/datasets/string-n_1024-seed_0.npy):
#   sbatch analysis/init_randn/init_randn_1d.sbatch
# Interactive smoke test (task number first; MUST write elsewhere):
#   bash analysis/init_randn/init_randn_1d.sbatch 1 --epochs 2 --out-dir output/smoke/init_randn
# Results: output/init_randn/string/max_norm_1/seed_<seed>/joint.json
# Summary:
#   uv run python analysis/gradient_clipping/clip_test_1d.py --merge --out-dir output/init_randn
#SBATCH -J dafx22-init-randn
#SBATCH -o %x.o%A_%a           # jobname.o<job id>_<array index>
#SBATCH -A pilot_andrena
#SBATCH -p andrena
#SBATCH -n 12                  # 12 cores
#SBATCH --cpus-per-gpu=12      # Andrena: 12 cores per GPU
#SBATCH -t 24:0:0              # about 4 s per epoch on an A100: 5-6 h for 5000 epochs
#SBATCH --mem-per-cpu=7500M    # 12 * 7.5G = 90G total system RAM
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH -a 1-3

set -euo pipefail

# No cd: sbatch starts in the submission folder, and `bash` in the current folder.
source .venv/bin/activate

SCRIPT=analysis/gradient_clipping/clip_test_1d.py
grep -q -- "--init" "$SCRIPT" || { echo "ERROR: $SCRIPT has no --init: check out feat/init-randn-1d"; exit 1; }

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    TASK=$SLURM_ARRAY_TASK_ID
else
    TASK=${1:?give the task number (1-3) as the first argument}
    shift
fi
[[ "$TASK" =~ ^[1-3]$ ]] || { echo "ERROR: task must be 1 to 3, not $TASK"; exit 1; }
SEED=$((TASK - 1))
DATASET=output/datasets/string-n_1024-seed_0.npy
[ -f "$DATASET" ] || { echo "ERROR: $DATASET is missing: run generate_dataset.py string, or link it"; exit 1; }

echo "task=$TASK seed=$SEED commit=$(git rev-parse --short HEAD) host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python "$SCRIPT" --system string --condition joint --max-norm 1 --seed "$SEED" --init randn \
    --data "$DATASET" --out-dir "output/init_randn/string/max_norm_1/seed_${SEED}" \
    --device cuda "$@"
