# Results of the reproduction sweeps (November and December 2026)

This document combines the results of the runs that test the conclusions of Parker et al. (2022):

- The 2D wave sweep (issue #2): FGRU, FRNN and REF with the original `FourierConv2d` and with `FourierConv2dFullSpectrum`, 3 seeds.
- The 1D clipping sweep: joint and separate gradient clipping at 4 clipping thresholds on the linear and the tension-modulated string, 3 seeds.
- The search for the configuration of the paper (December 2026): runs that test causes of the gap between our values and the paper, and of the failure of REF on the 1D strings.

All values are validation MSE on normalised data.
The tables give the geometric mean over seeds 0–2 and, in brackets, the minimum and the maximum.

## Summary

- On the 2D wave equation, the truncated spectrum of `FourierConv2d` explains the ranking of the paper.
  With the original layer, REF is about 70x better than FGRU and FRNN, as in the paper.
  With the full-spectrum layer, FRNN is about 9x better than REF, and FGRU is equal to REF.
  This result is the same for all 3 seeds and at all 66 validation steps, which is 2x the training horizon.
- On the 1D strings, joint clipping does not explain the poor results of REF.
  REF is 12x to 370x worse than FGRU at all clipping thresholds and in both conditions.
- On the tension-modulated string, the main cause of the failure of REF is its spectral limit: `FNO_Markov_1d` keeps 20 of the 34 spatial frequency bins.
  With all bins, REF improves 5.0x in all 3 seeds (0.560 to 0.113, separate clipping at 1).
  On the linear string, neither all bins nor a larger width changes REF (about 0.5), and the cause of its failure there is not known.
- Joint clipping at 1, as in the paper, scales the gradients of all models by 0.08 to 0.18 on average over the training.
  The model with the largest gradient sets this scale: FRNN on the 1D strings and on the full-spectrum 2D wave, REF on the original 2D wave.
- The best 1D results come from FGRU without clipping, or with a threshold of 100: 3.5e-2 on the string and 2.7e-3 on the tension-modulated string.
- The absolute values do not agree with the paper.
  On the 2D wave with the original layer, FGRU and FRNN are about 10x worse and REF is about 20x worse than in the paper.
  The 11 April 2022 configuration of the 2D wave, the variation of the data on the linear string and the `randn` initialisation of `10b0eb8` do not explain this (see "Search for the configuration of the paper").
  No configuration in the history of the scripts explains the gap on the linear string.

## Common set-up

The set-up is that of the training scripts at commit `e08b4b0` (Parker et al., 2022):

- Data from `generate_dataset.py`: 1024 trajectories, half plucks or impulses at random positions, half random initial conditions; the last 103 trajectories validate.
- One AdamW and one OneCycleLR (maximum learning rate 1e-3, weight decay 1e-4), log10(MSE) loss, 5000 epochs.
- The seed sets the initial weights and the batch order; all runs use the dataset of seed 0.

## 2D wave: original and full-spectrum layer

Set-up: 40 x 38 grid, width 8, batch 400, learning rate 1e-4, joint clipping at 1 over the three models, 33 training steps.
The validation set has 66 steps.
`--layer full` replaces the `FourierConv2d` layers of FGRU and FRNN by `FourierConv2dFullSpectrum`, with the same initial weights for kx >= 0.
REF has no `FourierConv2d` and starts from the same weights with both layers.

Validation MSE over the 33 training steps (the metric of the paper):

| Model | Paper | Original layer | Full-spectrum layer |
|---|---|---|---|
| FGRU | 1.86e-02 | 1.77e-01 [1.7e-01, 1.8e-01] | 2.74e-03 [2.3e-03, 3.7e-03] |
| FRNN | 1.54e-02 | 1.68e-01 [1.7e-01, 1.7e-01] | 3.09e-04 [2.1e-04, 5.7e-04] |
| REF | 1.12e-04 | 2.42e-03 [1.8e-03, 3.1e-03] | 2.74e-03 [2.0e-03, 4.0e-03] |

Validation MSE per step (geometric mean over seeds):

| Model | Layer | Step 1 | Step 33 | Step 66 |
|---|---|---|---|---|
| FGRU | original | 6.3e-02 | 2.0e-01 | 3.2e-01 |
| FRNN | original | 5.6e-02 | 2.0e-01 | 2.5e-01 |
| REF | original | 6.8e-04 | 3.6e-03 | 6.4e-03 |
| FGRU | full spectrum | 3.7e-03 | 3.6e-03 | 9.3e-03 |
| FRNN | full spectrum | 7.1e-04 | 3.4e-04 | 6.9e-04 |
| REF | full spectrum | 7.6e-04 | 4.1e-03 | 7.4e-03 |

Observations:

- The full-spectrum layer decreases the error of FGRU by 65x and the error of FRNN by 540x.
  REF does not change (2.42e-3 and 2.74e-3, with overlapping ranges), although joint clipping couples its training to the other two models.
- With the full-spectrum layer, the geometric mean of the FRNN error stays below 1e-3 up to step 66.
  The error of REF increases by 10x from step 1 to step 66.
- With the original layer, the training MSE of FGRU and FRNN decreases slowly after epoch 1000 and ends at 0.28 and 0.15 (`wave2d_sweep/training.png`).
- During training, the model with the lowest loss has the largest gradient norm and sets the joint clipping scale: REF with the original layer (91% of the squared joint norm), FRNN with the full-spectrum layer (86%).
  The clipping scale is less than 0.1 from epoch 1000 to epoch 4000 with both layers.

Width control for the parameter count (3 seeds per arm; REF stays at width 8), validation MSE over 33 steps:

| Model | Original, width 8 (657k) | Original, width 11 (1.20M) | Original, width 12 (1.42M) | Full spectrum, width 6 (766k) | Full spectrum, width 8 (1.31M) |
|---|---|---|---|---|---|
| FGRU | 1.77e-01 | 1.62e-01 | 1.60e-01 | 5.57e-03 | 2.74e-03 |
| FRNN | 1.68e-01 | 1.63e-01 | 1.52e-01 | 5.21e-04 | 3.09e-04 |

- More parameters with the original layer close at most 2% of the log-gap to the full-spectrum layer at width 8; the full-spectrum layer at width 6 closes 83% (FGRU) and 92% (FRNN).
  By the decision rule set before the runs, the parameter count does not explain the gain; the restored negative-$k_x$ half does.
- The full-spectrum layer at width 6, with 17% more parameters than the original layer at width 8, decreases the error of FGRU by 32x and of FRNN by 320x.

Details: "Width control" in `spectral_truncation/report.md`.

Figures: `spectral_truncation/wave2d_sweep/validation.png`, `validation_vs_parameters.png`, `validation_per_step.png`, `training.png`.

## 1D strings: joint and separate clipping

Set-up: 65 points, 119 training steps, batch 512, learning rate 2e-4, width 16 (string) or 32 (tension-modulated string).
`joint` uses one optimiser and one clip over the three models, as in the paper; `separate` uses one optimiser and one clip for each model.
The sweep uses the thresholds (max norm) 1 (the paper), 10, 100 and inf (no clipping).
The paper gives a validation MSE of 7.79e-3 for FGRU and 0.350 for REF on the string.

Linear string:

| Max norm | Condition | FGRU | FRNN | REF |
|---|---|---|---|---|
| 1 | joint | 5.61e-02 [2.5e-02, 1.3e-01] | 6.13e-02 [4.5e-02, 1.1e-01] | 6.06e-01 [5.6e-01, 6.5e-01] |
| 1 | separate | 4.49e-02 [1.6e-02, 1.1e-01] | 4.97e-02 [4.2e-02, 6.8e-02] | 5.30e-01 [4.9e-01, 5.5e-01] |
| 10 | joint | 5.07e-02 [1.8e-02, 1.1e-01] | 6.57e-02 [4.3e-02, 1.1e-01] | 5.90e-01 [5.7e-01, 6.1e-01] |
| 10 | separate | 3.63e-02 [1.0e-02, 1.0e-01] | 6.95e-02 [4.9e-02, 1.2e-01] | 5.60e-01 [5.3e-01, 5.9e-01] |
| 100 | joint | 3.52e-02 [9.5e-03, 1.0e-01] | 6.98e-02 [3.8e-02, 1.7e-01] | 6.11e-01 [6.1e-01, 6.1e-01] |
| 100 | separate | 3.52e-02 [9.5e-03, 1.0e-01] | 6.54e-02 [3.9e-02, 1.3e-01] | 6.03e-01 [5.9e-01, 6.2e-01] |
| inf | joint | 3.52e-02 [9.5e-03, 1.0e-01] | 6.32e-02 [3.7e-02, 1.3e-01] | 6.12e-01 [6.0e-01, 6.2e-01] |
| inf | separate | 3.52e-02 [9.5e-03, 1.0e-01] | 6.32e-02 [3.7e-02, 1.3e-01] | 6.12e-01 [6.0e-01, 6.2e-01] |

Tension-modulated string:

| Max norm | Condition | FGRU | FRNN | REF |
|---|---|---|---|---|
| 1 | joint | 7.05e-03 [3.0e-03, 3.0e-02] | 3.08e-02 [2.9e-02, 3.2e-02] | 9.92e-01 [8.7e-01, 1.1e+00] |
| 1 | separate | 4.13e-03 [2.5e-03, 8.7e-03] | 3.06e-02 [3.0e-02, 3.1e-02] | 5.60e-01 [5.2e-01, 5.9e-01] |
| 10 | joint | 6.43e-03 [2.5e-03, 3.7e-02] | 2.64e-02 [2.6e-02, 2.7e-02] | 9.80e-01 [9.3e-01, 1.0e+00] |
| 10 | separate | 3.72e-03 [2.2e-03, 8.2e-03] | 2.75e-02 [2.6e-02, 2.9e-02] | 7.52e-01 [7.3e-01, 7.7e-01] |
| 100 | joint | 2.80e-03 [1.7e-03, 6.2e-03] | 5.65e-02 [3.0e-02, 1.9e-01] | 9.55e-01 [8.9e-01, 1.0e+00] |
| 100 | separate | 2.75e-03 [1.6e-03, 6.2e-03] | 2.95e-02 [2.8e-02, 3.2e-02] | 8.86e-01 [7.7e-01, 1.1e+00] |
| inf | joint | 2.75e-03 [1.6e-03, 6.2e-03] | 3.70e-02 [2.5e-02, 7.2e-02] | 1.01e+00 [9.7e-01, 1.0e+00] |
| inf | separate | 2.75e-03 [1.6e-03, 6.2e-03] | 3.70e-02 [2.5e-02, 7.2e-02] | 1.01e+00 [9.7e-01, 1.0e+00] |

Observations:

- REF stays between 0.53 and 1.01 at all thresholds; a value near 1 is the error of a zero prediction on normalised data.
  Its best result is with separate clipping at 1 on both strings (0.53 and 0.56).
  With separate clipping, REF trains to a lower training MSE than without clipping (0.24 against 0.64 on the string, 0.27 against 0.69 on the tension-modulated string), so clipping helps REF when REF has its own clip.
- FRNN has the largest gradient norm and gets 86% to 88% of the squared joint norm at thresholds 1 and 10.
  At threshold 1, joint clipping scales the gradients of all models by 0.13 (string) and 0.08 (tension-modulated string) on average.
- FGRU improves when its own gradient is clipped less: separate clipping or a higher threshold.
  On the tension-modulated string, the error decreases from 7.05e-3 (joint, 1) to 2.75e-3 (no clipping).
  The ranges overlap at all thresholds, because the error of FGRU changes by up to 10x between seeds.
- The seed-0 result of the first test, a 3.4x improvement of FGRU with separate clipping on the tension-modulated string, was mostly from that seed.
- Without clipping, `joint` and `separate` give identical results, because no part of the update then couples the models.
  This agreement is a check of the sweep code.
  For the same reason, FGRU gets the same results at threshold 100 as without clipping: its gradient norm stays below 100.

Figures: `gradient_clipping/results/validation.png` and `gradient_clipping/results/<system>/clipping-max_norm_<m>.png`.

## Search for the configuration of the paper (December 2026)

These runs test whether another configuration, or variation, explains the absolute values of the paper (thesis issue cdelavegamartin/phd-thesis#95).

### 2D wave with the 11 April 2022 configuration

Commit `9e7d792` of `train_2d_wave.py`: width 16 for all models, square 40 x 40 grid, `randn` initialisation of `FourierConv2d`; one seed.

| Model | Paper | Published code | 11 April | 11 April / paper |
|---|---|---|---|---|
| FGRU | 1.86e-2 | 1.77e-1 | 1.64e-1 | 8.8x |
| FRNN | 1.54e-2 | 1.68e-1 | 1.54e-1 | 10.0x |
| REF | 1.12e-4 | 2.42e-3 | 1.01e-3 | 9.0x |

This configuration does not explain the values of the paper.
FGRU and FRNN do not change; REF is 2.4x better, but still 9x worse than the paper.
Report: `wave2d_0411/report.md`.

### Linear string: effect of the dataset

3 training seeds x 3 datasets, published configuration (joint clipping at 1).

| Model | Paper | Best of 9 | Best / paper | Geometric mean of 9 / paper |
|---|---|---|---|---|
| FGRU | 7.79e-3 | 2.55e-2 | 3.3x | 8.1x |
| FRNN | 1.43e-2 | 3.05e-2 | 2.1x | 4.5x |
| REF | 0.350 | 0.564 | 1.6x | 1.7x |

The dataset changes the MSE less than the training seed, and no FGRU run comes within 2x of the paper.
So variation does not explain the gap on the linear string.
With the other evidence (clipping, validation calculation, script history), no tested cause explains it; the `randn` initialisation of `10b0eb8`, the last configuration candidate, does not explain it either (see below).
Report: `dataset_effect/report.md`.

### Linear string with the `randn` initialisation of `10b0eb8`

`10b0eb8` is the only earlier version of `train_1d_string.py` with the published training settings; it draws the `FourierConv1d` weights of FGRU and FRNN with `torch.randn`.
Joint clipping at 1, dataset 0, seeds 0–2 (geometric mean).

| Model | Paper | Published (`rand`) | `randn` | `randn` / paper |
|---|---|---|---|---|
| FGRU | 7.79e-3 | 5.61e-2 | 1.19e-1 | 15x |
| FRNN | 1.43e-2 | 6.13e-2 | 3.55e-2 | 2.5x |

`randn` makes FGRU about 2x worse in all seeds and FRNN 1.7x better, but FRNN stays 2.5x above the paper (best seed 1.9x).
So `10b0eb8` is not the configuration of the paper, and no configuration in the scripts explains the gap on the linear string.
Report: `init_randn/report.md`.

### REF with all spectral bins on the 1D strings

`FNO_Markov_1d` keeps 20 of the 34 `rfft` bins of the padded string grid.
REF with all 34 bins (`--ref-modes 34`), separate clipping at 1; seeds 0–2 on the tension-modulated string, seed 0 on the linear string.

| System | REF, 20 bins | REF, 34 bins | Gain |
|---|---|---|---|
| Linear string (seed 0) | 0.493 | 0.483 | 1.0x |
| Tension-modulated string (geometric mean of seeds 0–2) | 0.560 | 0.113 | 5.0x (4.8x to 5.2x per seed) |

The spectral limit is the main cause of the failure of REF on the tension-modulated string, and not a cause on the linear string.
This is not a configuration of the paper: the published model has 20 bins.
FGRU and FRNN give the values of the reference runs to 3 digits.

Width test (seed 0): the linear string at width 32 and the tension-modulated string at width 16 (the published widths are 16 and 32).

| System | Width | REF, 20 bins | REF, 34 bins |
|---|---|---|---|
| Linear string | 32 | 0.547 | 0.553 |
| Tension-modulated string | 16 | 0.630 | 0.198 |

The width does not change the conclusion: the bins are the main factor on the tension-modulated string, and the cause of the failure on the linear string is elsewhere.
At width 32, FGRU and FRNN on the linear string are 3.9x and 1.5x better than seed 0 at width 16 (1.31e-2 and 2.84e-2; 1.7x and 2.0x above the paper), with separate clipping and one seed; the published script uses width 16.
Against the seed spread at width 16, only the FRNN improvement is probably real (see "Limitations").
Report: `ref_modes/report.md`.

## Limitations

- 3 seeds give a coarse estimate of the spread; on the 1D strings, one seed in three can change a geometric mean by 2x.
- Some results of the configuration search have one seed: the 11 April 2022 configuration of the 2D wave, REF with all bins on the linear string, and the whole width test.
  This includes FGRU and FRNN on the linear string at width 32 (separate clipping at 1), against seeds 0–2 at width 16 with the same clipping:
  FGRU (1.31e-2) is just below the best width-16 seed (1.62e-2), and its seed spread at width 16 is 6.7x, so this result is inside the seed noise.
  FRNN (2.84e-2) is 1.5x below the best width-16 seed (4.20e-2), and its seed spread is only 1.6x, so the improvement is probably real, but more seeds are necessary to measure its size.
- All sweep runs use the dataset of seed 0; `dataset_effect/report.md` measures the effect of the data on the linear string.
- The validation set is the last 10% of the trajectories, which are all random initial conditions, as in the paper.
  The validation MSE does not include plucks or impulses, and it can be lower than the training MSE.
- The absolute values do not agree with the paper, so the comparison with the paper is valid only for the ranking of the models.
  The original scripts did not seed numpy, so their datasets cannot be regenerated.
- The full-spectrum 2D runs use about 35 GB of the 40 GB A100; each log has one CUDA out-of-memory warning at the first epoch, after which PyTorch freed its cache and the run continued.

## Data and reproducibility

The repository keeps the data that is necessary to repeat the sweeps and to read their results:

- The code, the run lists (`sweep_runs.txt`, `wave2d_sweep_runs.txt`) and the SLURM scripts.
- The dataset metadata in `output/datasets/*.json` (settings, seed, shape, statistics of the training split); `generate_dataset.py` makes the arrays again.
- For each sweep, `summary.json` (validation MSE per seed; for the 2D wave also per step) and the figures.

The repository does not keep:

- The per-run logs (`analysis/gradient_clipping/results/<system>/max_norm_<m>/seed_<s>/*.json`, `analysis/spectral_truncation/wave2d_sweep/layer_<l>-width_<w>/seed_<s>/run.json`, 230 MB in total with the models).
- The trained models (`*.pt`), which are necessary to draw the extrapolation figures of the paper.
- The dataset arrays (`*.npy`, 2 GB).

Keep a copy of these files outside git, for example in the project storage of the cluster.
`--merge` makes the figures and `summary.json` from the per-run logs.
