# 2D wave with the 11 April 2022 configuration (commit `9e7d792`)

Part of the search for the configuration that made the MSE values of Parker et al. (2022) (thesis issue cdelavegamartin/phd-thesis#95).

## Summary

- The 11 April 2022 configuration does not explain the values of the paper.
  With one seed, all three models stay about 9–10x worse than the paper.
- FGRU and FRNN do not change: 0.93x and 0.92x of the values of the published code.
  So width 16, the square 40 x 40 grid and the `randn` initialisation of `FourierConv2d`, together, have no effect on them.
- REF is 2.4x better than with the published code, but it is still 9x worse than the paper.
  So width and grid explain a part of the difference of REF, but not all of it.

## Why this configuration

The published `train_2d_wave.py` (`ddc4308`, the same as `e08b4b0`) is from 14 April 2022.
At `e08b4b0`, the script stops with a `NameError` (`aspect_ratio`) after it writes `validation.txt` and before it draws the example figure, so at least Fig. 8 of the paper came from an earlier version.
The version before it, `9e7d792` (11 April 2022), is different in these settings:

| Setting | `9e7d792` (this run) | `e08b4b0` (published) |
|---|---|---|
| Width of FGRU, FRNN and REF | 16 | 8 |
| Domain and grid | `lx = ly = 1`, 40 x 40 | `ly = 0.95`, 40 x 38 |
| `FourierConv2d` initialisation (FGRU, FRNN) | `torch.randn` | `torch.rand` |

REF uses its own `SpectralConv2d`, with `torch.rand` at both commits, so this run tests only width and grid for REF.
FGRU and FRNN test width, grid and initialisation together.

## Configuration

All as at `9e7d792` (checked against `git show 9e7d792:train_2d_wave.py` and `9e7d792:dafx22_fno/`):
25 modes, `dur = 0.0007` (33 output steps), 1024 trajectories (half impulses, half random initial states), batch 400, AdamW, OneCycleLR (learning rate 1e-4, maximum 1e-3, weight decay 1e-4), log10(MSE) loss per model, joint clipping at 1 over the three models, 5000 epochs, FRNN and REF depth 3.
The last 10% of the trajectories (103) validate; each channel is scaled by the standard deviation of all outputs.

Changes to the script (`patch_0411.py`), none of which changes the training:

- `np.int` to `int` (NumPy 1.24 and later) and LaTeX off (no LaTeX on the cluster).
- REF trains in micro-batches of 200 with the exact gradient of the full batch of 400, because width-16 REF needs 41.5 GiB at batch 400, and the A100 has 40 GB.
  Each micro-batch adds the gradient of its squared error divided by the number of elements of the full batch; then the REF gradients are multiplied by 1 / (ln 10 · MSE of the full batch), which is the derivative of log10(MSE).
  The joint clip then acts on the gradient of the full batch, as in the original.
  `check_ref_accum.py` compares this with one batch of 400 on an 80 GB A100: the same loss (0.00135880) and a relative gradient difference of 1.2e-7.

The original script sets no seed.
`wave2d_0411.sbatch` seeds `random`, NumPy and torch with 0 before it runs the script.
The script makes its own data, so the data is not the same as the data of the published-code runs (`output/datasets/`).

Run: Andrena (Apocrita), one A100 40 GB, submitted 8 December 2026.
The smoke test (2 epochs, A100 80 GB) used 33.2 GiB of peak allocated memory and about 7.3 s per epoch.
Result folder on the cluster: `DAFX22_FNO-9e7d792/2d_wave_07_07_43/`.

## Results

Validation MSE over the 33 output steps and the 103 validation trajectories (`results/validation.txt`):

| Model | Paper | Published code (`e08b4b0`, 3 seeds) | 11 April, seed 0 | 11 April / paper | 11 April / published code |
|---|---|---|---|---|---|
| FGRU | 1.86e-2 | 1.77e-1 [1.7e-1, 1.8e-1] | 1.64e-1 | 8.8x | 0.93x |
| FRNN | 1.54e-2 | 1.68e-1 [1.7e-1, 1.7e-1] | 1.54e-1 | 10.0x | 0.92x |
| REF | 1.12e-4 | 2.42e-3 [1.8e-3, 3.1e-3] | 1.01e-3 | 9.0x | 0.42x |

The published-code values are the geometric mean over seeds 0–2, with the minimum and the maximum in brackets (`../results.md`, original layer).
Training loss: `results/loss_history.pdf`.

## Discussion

- One seed is enough for FGRU and FRNN: with the published code, the 3 seeds are all between 1.7e-1 and 1.8e-1, and this run is only 7–8% below their geometric mean.
- REF of this run (1.01e-3) is below all 3 published-code seeds (1.8e-3 to 3.1e-3), so the improvement is probably real, but one seed cannot give its size.
- The data of this run is different (seeded in the script), but on the 1D string the effect of the data is smaller than the effect of the training seed (`../dataset_effect/report.md`).
- The `randn` initialisation had no effect on FGRU and FRNN here; this also makes it less likely that the same change explains the gap on the linear string (`10b0eb8`; see `../dataset_effect/report.md`).

## Conclusion

The 11 April configuration does not explain the values of the paper for any of the three models.
The cause of the gap of FGRU and FRNN is not width, grid or initialisation.
For REF, width and grid explain about 2.4x of the 22x gap.

Earlier versions of the script remain: clipping at 0.5 (10 April, `77e5cfc`), then batch 128 (up to `5e3f674`).
They are not run; each needs one GPU job of about 10 h.

## How to reproduce

On the cluster, next to the main clone (which has the virtual environment):

```bash
git worktree add --detach ../DAFX22_FNO-9e7d792 9e7d792
cp analysis/wave2d_0411/{patch_0411.py,wave2d_0411.sbatch,check_ref_accum.py} ../DAFX22_FNO-9e7d792/
cd ../DAFX22_FNO-9e7d792 && python patch_0411.py
sbatch wave2d_0411.sbatch 2      # smoke test: 2 epochs
sbatch -t 24:0:0 wave2d_0411.sbatch
```

`SEED=<s> sbatch wave2d_0411.sbatch` runs another seed.
