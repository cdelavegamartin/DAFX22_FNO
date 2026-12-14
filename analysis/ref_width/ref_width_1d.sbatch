#!/bin/bash
# REF width test on the 1D strings: does REF's result with all spectral bins depend on
# the model width? analysis/gradient_clipping/clip_test_1d.py with --width and
# --ref-modes. One array task per run (system, width, REF bins):
#   task 1: string (linear), width 32, 20 bins (reference at width 32)
#   task 2: string, width 32, 34 bins
#   task 3: nonlinear_string (tension-modulated), width 16, 20 bins (optional mirror)
#   task 4: nonlinear_string, width 16, 34 bins (optional mirror)
# Each: seed 0, separate clipping at 1, dataset seed 0. The width applies to all three
# models; FGRU and FRNN start from the same weights in tasks 1-2 and in tasks 3-4.
# Submit from the root of a checkout of this branch that has .venv and both datasets
# (output/datasets/<system>-n_1024-seed_0.npy):
#   sbatch analysis/ref_width/ref_width_1d.sbatch          # all tasks
#   sbatch -a 1-2 analysis/ref_width/ref_width_1d.sbatch   # linear string only
# Interactive smoke test (task number first; MUST write elsewhere):
#   bash analysis/ref_width/ref_width_1d.sbatch 2 --epochs 2 --out-dir output/smoke/ref_width
# Results: output/ref_width/width_<w>/ref_modes_<m>/<system>/max_norm_1/seed_0/separate.json
# Summary, per width and bins:
#   uv run python analysis/gradient_clipping/clip_test_1d.py --merge --out-dir output/ref_width/width_32/ref_modes_34
#SBATCH -J dafx22-ref-width
#SBATCH -o %x.o%A_%a           # jobname.o<job id>_<array index>
#SBATCH -A pilot_andrena
#SBATCH -p andrena
#SBATCH -n 12                  # 12 cores
#SBATCH --cpus-per-gpu=12      # Andrena: 12 cores per GPU
#SBATCH -t 24:0:0              # 5-6 h for 5000 epochs on an A100 (ref_modes runs)
#SBATCH --mem-per-cpu=7500M    # 12 * 7.5G = 90G total system RAM
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH -a 1-4

set -euo pipefail

# No cd: sbatch starts in the submission folder, and `bash` in the current folder.
source .venv/bin/activate

SCRIPT=analysis/gradient_clipping/clip_test_1d.py
grep -q -- "--width" "$SCRIPT" || { echo "ERROR: $SCRIPT has no --width: check out feat/ref-width-1d"; exit 1; }

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    TASK=$SLURM_ARRAY_TASK_ID
else
    TASK=${1:?give the task number (1-4) as the first argument}
    shift
fi
RUNS=("string 32 20" "string 32 34" "nonlinear_string 16 20" "nonlinear_string 16 34")
read -r SYSTEM WIDTH MODES <<< "${RUNS[$((TASK - 1))]}"
DATASET=output/datasets/${SYSTEM}-n_1024-seed_0.npy
[ -f "$DATASET" ] || { echo "ERROR: $DATASET is missing: run generate_dataset.py $SYSTEM, or link it"; exit 1; }

echo "task=$TASK system=$SYSTEM width=$WIDTH ref_modes=$MODES commit=$(git rev-parse --short HEAD) host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python "$SCRIPT" --system "$SYSTEM" --condition separate --max-norm 1 --seed 0 \
    --width "$WIDTH" --ref-modes "$MODES" --data "$DATASET" \
    --out-dir "output/ref_width/width_${WIDTH}/ref_modes_${MODES}/${SYSTEM}/max_norm_1/seed_0" \
    --device cuda "$@"
