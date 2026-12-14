#!/bin/bash
# Task 3: effect of the dataset on the linear string, published configuration
# (joint clip at 1), with analysis/gradient_clipping/clip_test_1d.py. No code changes.
# The existing runs use dataset seed 0 with training seeds 0-2. One array task per run:
#   task 1: training seed 0, dataset seed 1     task 2: training seed 0, dataset seed 2
#   task 3: training seed 1, dataset seed 1     task 4: training seed 1, dataset seed 2
#   task 5: training seed 2, dataset seed 1     task 6: training seed 2, dataset seed 2
# Submit from the root of the main clone, after making the two datasets:
#   uv run python generate_dataset.py string --seed 1
#   uv run python generate_dataset.py string --seed 2
#   sbatch -a 1-2 analysis/dataset_effect/dataset_effect_1d.sbatch    # the plan: training seed 0
#   sbatch -a 3-6 analysis/dataset_effect/dataset_effect_1d.sbatch    # optional: full 3 x 3 with the existing runs
# Interactive smoke test (task number first; MUST write elsewhere):
#   bash analysis/dataset_effect/dataset_effect_1d.sbatch 1 --epochs 1 --out-dir output/smoke/dataset_effect
# Results: output/dataset_effect/data_seed_<d>/string/max_norm_1/seed_<s>/joint.json
# Summary for one dataset:
#   uv run python analysis/gradient_clipping/clip_test_1d.py --merge --out-dir output/dataset_effect/data_seed_<d>
#SBATCH -J dafx22-dataset-effect
#SBATCH -o %x.o%A_%a           # jobname.o<job id>_<array index>
#SBATCH -A pilot_andrena
#SBATCH -p andrena
#SBATCH -n 12                  # 12 cores
#SBATCH --cpus-per-gpu=12      # Andrena: 12 cores per GPU
#SBATCH -t 240:0:0             # as clip_sweep.sbatch
#SBATCH --mem-per-cpu=7500M    # 12 * 7.5G = 90G total system RAM
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH -a 1-2

set -euo pipefail

# No cd: sbatch starts in the submission folder, and `bash` in the current folder.
source .venv/bin/activate

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    TASK=$SLURM_ARRAY_TASK_ID
else
    TASK=${1:?give the task number (1-6) as the first argument}
    shift
fi
RUNS=("0 1" "0 2" "1 1" "1 2" "2 1" "2 2")  # "training seed, dataset seed" per task
read -r SEED DATA <<< "${RUNS[$((TASK - 1))]}"
DATASET=output/datasets/string-n_1024-seed_${DATA}.npy
[ -f "$DATASET" ] || { echo "ERROR: $DATASET is missing: run generate_dataset.py string --seed $DATA"; exit 1; }

echo "task=$TASK training seed=$SEED dataset=$DATASET commit=$(git rev-parse --short HEAD) host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python analysis/gradient_clipping/clip_test_1d.py --system string --condition joint --max-norm 1 \
    --seed "$SEED" --data "$DATASET" \
    --out-dir "output/dataset_effect/data_seed_${DATA}/string/max_norm_1/seed_${SEED}" \
    --device cuda "$@"
