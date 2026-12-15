#!/bin/bash
# REF with all spatial frequency bins on the 1D strings, with
# analysis/gradient_clipping/clip_test_1d.py --ref-modes 34. One array task per run:
#   task 1: string (linear), seed 0
#   task 2: nonlinear_string (tension-modulated), seed 0
#   task 3: nonlinear_string, seed 1
#   task 4: nonlinear_string, seed 2
# Each: separate clipping at 1, dataset seed 0, as the reference runs
# in analysis/gradient_clipping/results/ except REF's bins.
# Submit from the root of a checkout of this branch that has .venv and both datasets
# (output/datasets/<system>-n_1024-seed_0.npy):
#   sbatch analysis/ref_modes/ref_modes_1d.sbatch          # all tasks
#   sbatch -a 3-4 analysis/ref_modes/ref_modes_1d.sbatch   # seeds 1 and 2 only
# Interactive smoke test (task number first; MUST write elsewhere):
#   bash analysis/ref_modes/ref_modes_1d.sbatch 1 --epochs 2 --out-dir output/smoke/ref_modes/string
# Results: output/ref_modes/<system>/max_norm_1/seed_<seed>/separate.json
# Summary:
#   uv run python analysis/gradient_clipping/clip_test_1d.py --merge --out-dir output/ref_modes
#SBATCH -J dafx22-ref-modes
#SBATCH -o %x.o%A_%a           # jobname.o<job id>_<array index>
#SBATCH -A pilot_andrena
#SBATCH -p andrena
#SBATCH -n 12                  # 12 cores
#SBATCH --cpus-per-gpu=12      # Andrena: 12 cores per GPU
#SBATCH -t 24:0:0              # about 4 s per epoch on an A100: 5-6 h for 5000 epochs
#SBATCH --mem-per-cpu=7500M    # 12 * 7.5G = 90G total system RAM
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH -a 1-4

set -euo pipefail

# No cd: sbatch starts in the submission folder, and `bash` in the current folder.
source .venv/bin/activate

SCRIPT=analysis/gradient_clipping/clip_test_1d.py
grep -q -- "--ref-modes" "$SCRIPT" || { echo "ERROR: $SCRIPT has no --ref-modes: check out feat/ref-modes-1d"; exit 1; }

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    TASK=$SLURM_ARRAY_TASK_ID
else
    TASK=${1:?give the task number (1-4) as the first argument}
    shift
fi
RUNS=("string 0" "nonlinear_string 0" "nonlinear_string 1" "nonlinear_string 2")
read -r SYSTEM SEED <<< "${RUNS[$((TASK - 1))]}"
DATASET=output/datasets/${SYSTEM}-n_1024-seed_0.npy
[ -f "$DATASET" ] || { echo "ERROR: $DATASET is missing: run generate_dataset.py $SYSTEM, or link it"; exit 1; }

echo "task=$TASK system=$SYSTEM seed=$SEED commit=$(git rev-parse --short HEAD) host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python "$SCRIPT" --system "$SYSTEM" --condition separate --max-norm 1 --seed "$SEED" --ref-modes 34 \
    --data "$DATASET" --out-dir "output/ref_modes/${SYSTEM}/max_norm_1/seed_${SEED}" \
    --device cuda "$@"
