# Linear string: effect of the dataset, and the gap to the paper

Part of the search for the configuration that made the MSE values of Parker et al. (2022) (thesis issue cdelavegamartin/phd-thesis#95).

## Summary

- The dataset changes the validation MSE less than the training seed does.
- In 9 runs of the published configuration (3 training seeds x 3 datasets), no FGRU run comes within 2x of the paper: the best is 3.3x.
  So variation of the seed and the data does not explain the gap of FGRU on the linear string.
- FRNN's best run is 2.1x the paper and REF's best is 1.6x.
- With the other results (gradient clipping, validation calculation, script history), no tested cause explains the gap.
  One configuration candidate remains: the `randn` initialisation of commit `10b0eb8`, which is running (December 2026).

## Question

All earlier runs use the dataset of seed 0.
The original scripts did not seed NumPy, so the data of the paper cannot be made again.
Does a different dataset change the MSE as much as the training seed, so that the combined spread can explain the paper's FGRU value (7.79e-3)?

## Configuration

Published linear-string configuration (`e08b4b0`) with `analysis/gradient_clipping/clip_test_1d.py --condition joint --max-norm 1`: 65 points, 119 output steps, width 16, batch 512, learning rate 2e-4 (OneCycleLR to 1e-3, AdamW, weight decay 1e-4), log10(MSE) loss, joint clipping at 1, 5000 epochs.
Datasets: `generate_dataset.py string --seed <d>` for d = 1, 2 (921 training and 103 validation trajectories).
A new dataset seed also changes the validation set, so the comparison includes it.
The runs of dataset 0 are the existing runs of the clipping sweep (`../gradient_clipping/results/summary.json`).

Job: `dataset_effect_1d.sbatch`, 6 array tasks (training seeds 0–2 x datasets 1, 2), Andrena, one A100 each, submitted 8 December 2026, about 3.8 s per epoch.
Summaries: `results/data_seed_<d>/summary.json` and `validation.png`.

## Results

Validation MSE (rows: training seed; columns: dataset seed):

| Model | Training seed | Dataset 0 | Dataset 1 | Dataset 2 |
|---|---|---|---|---|
| FGRU | 0 | 5.52e-2 | 6.86e-2 | 2.82e-2 |
| | 1 | 2.55e-2 | 8.37e-2 | 5.07e-2 |
| | 2 | 1.25e-1 | 1.05e-1 | 1.03e-1 |
| FRNN | 0 | 4.54e-2 | 4.12e-2 | 3.05e-2 |
| | 1 | 4.83e-2 | 6.72e-2 | 5.73e-2 |
| | 2 | 1.05e-1 | 1.37e-1 | 1.12e-1 |
| REF | 0 | 0.646 | 0.596 | 0.596 |
| | 1 | 0.611 | 0.601 | 0.599 |
| | 2 | 0.564 | 0.585 | 0.569 |

Spread (standard deviation of log10 MSE, mean over the rows or the columns) and the comparison with the paper:

| Model | Over datasets | Over training seeds | Best of 9 | Best / paper | Geometric mean of 9 / paper | Paper |
|---|---|---|---|---|---|---|
| FGRU | 0.14 | 0.20 | 2.55e-2 | 3.3x | 8.1x | 7.79e-3 |
| FRNN | 0.06 | 0.20 | 3.05e-2 | 2.1x | 4.5x | 1.43e-2 |
| REF | 0.01 | 0.01 | 0.564 | 1.6x | 1.7x | 0.350 |

- For FGRU and FRNN, the training seed changes the MSE more than the dataset.
  Training seed 2 is the worst on all three datasets.
- REF hardly changes; all 9 runs are between 0.56 and 0.65.

## The gap on the linear string: all evidence

The gap with the published configuration (geometric mean over training seeds 0–2, dataset 0): FGRU 7.2x, FRNN 4.3x, REF 1.7x.
The factor is different for each model, so one common scale factor (for example a different normalisation) cannot explain it alone.

| Possible cause | Test | Result |
|---|---|---|
| Training seed | 3 seeds (clipping sweep) | FGRU changes by 5x between seeds, FRNN by 2.3x, REF by 1.15x. |
| Dataset | This report | Smaller effect than the training seed; best of 9 runs: FGRU 3.3x, FRNN 2.1x, REF 1.6x the paper. |
| Gradient clipping | Clipping sweep (`../gradient_clipping/`) | Seed by seed (same initial weights and batches), FGRU without clipping is better than with the joint clip at 1 for all 3 seeds (0.83, 0.37 and 0.80 times the error); the geometric mean improves 1.6x, to 4.5x the paper. Only seed 1 comes near the paper (9.5e-3). FRNN and REF show no consistent effect. |
| Validation calculation | Code reading: `train_1d_string.py` at `e08b4b0` against `load_normalised` and `validate` | The same: per-channel standard deviation of all output steps of all 1024 trajectories, the last 103 trajectories validate, MSE over all 119 steps, points and channels; the same solver settings and training loop. The only difference is that our data is seeded. |
| Spectral limit of REF | REF with all 34 bins (`../ref_modes/report.md`) | No effect on the linear string (0.483 against 0.493). |
| Script history | `git log` of `train_1d_string.py` (read only) | The published training configuration is unchanged from 12 April 2022, 12:10. Before it: `10b0eb8` (published settings with `randn` initialisation of FGRU and FRNN, from 11:16 to 12:10), versions that cannot finish (REF error, 10–12 April), and versions up to `5e3f674` (different grid, batch 350, clip 0.5). |

Interpretation:

1. Variation of the seed and the data is not enough for FGRU in the published configuration.
   The paper's value is possible only as a rare run, or as the best of many runs if the authors selected one; we cannot test this.
2. Less clipping makes FGRU better, but not enough to explain the gap, and no version of the script clips above 1.
3. FRNN does not reach the paper's value in any run (best 2.1x).
4. REF is 1.6–1.7x worse, and its spectral limit does not explain it on this system.
5. Our validation MSE is calculated as in the published script, and the same code is close to the paper on the tension-modulated string (1.2–3.1x), so an error in our pipeline is unlikely.
6. One configuration candidate remains: `10b0eb8`, whose only training difference from `e08b4b0` is the `randn` initialisation of `FourierConv1d` (FGRU and FRNN).
   On the 2D wave, `randn` (with width 16 and the square grid) did not improve FGRU or FRNN (`../wave2d_0411/report.md`), so this candidate is not likely, but it is cheap.
   It runs with 3 seeds (`clip_test_1d.py --init randn`, branch `feat/init-randn-1d`).

## Conclusion

The dataset does not explain the gap on the linear string: its effect is smaller than that of the training seed, and the best FGRU run of 9 is still 3.3x the paper.
The gap is not explained by any tested cause; the `randn` initialisation of `10b0eb8` is the last configuration candidate in the scripts.

## How to reproduce

From the root of a checkout with `.venv`:

```bash
uv run python generate_dataset.py string --seed 1
uv run python generate_dataset.py string --seed 2
sbatch -a 1-6 analysis/dataset_effect/dataset_effect_1d.sbatch
uv run python analysis/gradient_clipping/clip_test_1d.py --merge --out-dir output/dataset_effect/data_seed_1
uv run python analysis/gradient_clipping/clip_test_1d.py --merge --out-dir output/dataset_effect/data_seed_2
```
