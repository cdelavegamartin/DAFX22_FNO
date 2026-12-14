# Joint vs separate gradient clipping (1D string)

`train_1d_string.py` (commit `e08b4b0`, Parker et al. 2022) trains FGRU, FRNN and REF with one AdamW over all their parameters and clips the norm of their concatenated gradients to 1.
The loss is log10(MSE), whose gradient is grad(MSE) / (MSE ln 10), so the model with the lowest loss tends to dominate the joint norm, and the clip then shrinks the steps of the others.
This may explain why REF performs poorly on the 1D string in the paper (validation MSE 0.350 vs 7.79e-3 for FGRU).

`clip_test_1d.py` trains the three models under two conditions that differ only in clipping:

- `joint`: one AdamW and one OneCycleLR over all parameters, joint clipping (the paper).
- `separate`: one AdamW and one OneCycleLR per model, each model clipped on its own.

Both conditions use the paper's data (1024 trajectories, half plucks, half random; 119 output steps on 65 points), widths, learning rates and batch size, the same initial weights and the same batch order.
AdamW and OneCycleLR act per parameter, so clipping is the only difference.
Per epoch, the script logs each model's training MSE, its gradient norm before clipping, and the factor by which clipping scales its gradient.

## Run

`--system` selects the linear (`string`, width 16) or the tension-modulated string (`nonlinear_string`, width 32); the other settings are the same for both, as in the paper.
`--seed` sets the initial weights and the batch order, and `--max-norm` the clipping threshold (`inf` disables clipping); the dataset stays the seed-0 one.
Each condition needs about 8 GB of memory (autograd over 119 steps at batch 512); the paper's 5000 epochs need a GPU.

```bash
uv sync --extra cu126
uv run python generate_dataset.py string             # output/datasets/string-n_1024-seed_0.npy
uv run python generate_dataset.py nonlinear_string   # output/datasets/nonlinear_string-n_1024-seed_0.npy
uv run python analysis/gradient_clipping/clip_test_1d.py --system string --condition joint --seed 1 --max-norm 10 --device cuda
uv run python analysis/gradient_clipping/clip_test_1d.py --merge
```

Each run writes `results/<system>/max_norm_<m>/seed_<s>/<condition>.json` (configuration, validation MSE per model and per step, training logs) and `<condition>-models.pt` (state dicts and normalisation multipliers).
git does not track these per-run files; it tracks the output of `--merge`.
`--merge` reads every run and writes:

- `results/summary.json`: validation MSE per seed, geometric mean, min and max, per system, max norm, condition and model.
- `results/validation.png`: validation MSE per seed and geometric mean, against max norm.
- `results/<system>/clipping-max_norm_<m>.png`: training MSE, gradient norm and clipping scale per epoch; rows are conditions with shared y-axes, the line is the mean over seeds (geometric on log axes) and the band covers min to max, after a 25-epoch rolling median.

`--data` and `--out-dir` override the default paths.

`--ref-modes` sets the number of `rfft` bins in each spectral layer of REF.
The default, 20, is the value of `FNO_Markov_1d` and keeps all existing runs and their directories.
The maximum is the number of bins of the padded grid: 34 for 65 points and a padding of 2.
The bins that REF has by default keep their initial weights, and the new bins come from a separate random generator, seeded with `--seed`.
So all other initial weights are the same as in the reference runs.
A value other than the default MUST be used with `--out-dir`, and the script refuses it without one.
`../ref_modes/check_ref_modes.py` checks the initial weights (CPU, seconds).
The runs with all bins (`../ref_modes/ref_modes_1d.sbatch`, separate clipping at 1; tasks 1–2: both strings, seed 0; tasks 3–4: tension-modulated string, seeds 1 and 2) write to `output/ref_modes/`; to summarise them:

```bash
uv run python analysis/gradient_clipping/clip_test_1d.py --merge --out-dir output/ref_modes
```

`--width` sets the width of all three models.
The default is the width of the published script of the system: 16 for `string` and 32 for `nonlinear_string`.
A value other than the default MUST be used with `--out-dir`, and the script refuses it without one.
The REF width test (`../ref_width/ref_width_1d.sbatch`, seed 0, separate clipping at 1; tasks 1–2: linear string at width 32 with 20 and 34 bins; tasks 3–4: tension-modulated string at width 16 with 20 and 34 bins) writes to `output/ref_width/width_<w>/ref_modes_<m>/`; to summarise one of them:

```bash
uv run python analysis/gradient_clipping/clip_test_1d.py --merge --out-dir output/ref_width/width_32/ref_modes_34
```

`--init` sets the initialisation of the `FourierConv1d` layers of FGRU and FRNN.
The default, `rand`, is that of commit `e08b4b0` and keeps all existing runs and their directories.
`randn` draws the weights and biases from a normal distribution with the same scales, as at commit `10b0eb8` (12 April 2022), the only training difference of that commit from `e08b4b0`.
The new values come from a separate random generator, seeded with `--seed`, so REF and all other initial weights are the same as in the reference runs.
A value other than the default MUST be used with `--out-dir`, and the script refuses it without one.
`../init_randn/check_init.py` checks the initial weights (CPU, seconds).
The runs with `randn` (`../init_randn/init_randn_1d.sbatch`, linear string, joint clipping at 1, seeds 0–2) write to `output/init_randn/`; to summarise them:

```bash
uv run python analysis/gradient_clipping/clip_test_1d.py --merge --out-dir output/init_randn
```

### SLURM

`clip_sweep.sbatch` runs one array task per line of `sweep_runs.txt`, one GPU each.
`make_sweep_runs.py` writes that list: 2 systems x seeds 0–2 x max norm {1, 10, 100, inf} x {joint, separate}, without the 4 runs already in `results/` (seed 0, max norm 1), so 44 lines.
From the repository root, after `uv sync --extra cu126` and generating both datasets:

```bash
sbatch analysis/gradient_clipping/clip_sweep.sbatch              # all 44 runs
sbatch -a 1-44%20 analysis/gradient_clipping/clip_sweep.sbatch   # at most 20 at a time
# afterwards, on any node:
uv run python analysis/gradient_clipping/clip_test_1d.py --merge
```

Arguments after the script name go to `clip_test_1d.py`, e.g. a one-epoch check: `sbatch -a 1 analysis/gradient_clipping/clip_sweep.sbatch --epochs 1 --out-dir output/smoke`.
A check MUST use `--out-dir`, or `--merge` mixes it with the real runs.
Account, partition, runtime and resources are in the `#SBATCH` lines.

## Results

The sweep is complete (seeds 0–2, max norm 1, 10, 100 and inf); see `../results.md`.
In brief, joint clipping does not explain the poor results of REF, which stays 12x to 370x worse than FGRU in all conditions.

## Expected signature

If joint clipping explains the poor REF results, under `joint` REF's clipping scale stays well below 1 while FGRU's gradient norm dominates the joint norm, and REF's training and validation MSE improve under `separate`.
