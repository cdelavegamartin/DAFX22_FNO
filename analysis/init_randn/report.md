# Linear string with the `randn` initialisation of `10b0eb8`

Part of the search for the configuration that made the MSE values of Parker et al. (2022) (thesis issue cdelavegamartin/phd-thesis#95).

## Summary

- With the `randn` initialisation of `FourierConv1d`, FRNN improves in all 3 seeds (geometric mean 6.13e-2 to 3.55e-2), but stays 2.5x above the paper (best seed 1.9x).
- FGRU becomes about 2x worse in all 3 seeds (geometric mean 5.61e-2 to 1.19e-1, 15x the paper).
- So `10b0eb8` is not the configuration of the paper: the paper has both models better than the published code, and `randn` makes FGRU worse.
  No configuration candidate in the scripts is left, and the gap on the linear string stays unexplained by configuration.

## Question

The script history of `train_1d_string.py` (`../dataset_effect/report.md`) has one version with the published training settings before `e08b4b0`: `10b0eb8` (12 April 2022, 11:16 to 12:10).
Its only training difference is in `dafx22_fno/modules/layers.py`: `FourierConv1d` draws its weights and biases with `torch.randn` instead of `torch.rand`, with the same scale.
Only FGRU and FRNN use `FourierConv1d`.
Does this initialisation give the paper's values (FGRU 7.79e-3, FRNN 1.43e-2)?

## Configuration

Published linear-string configuration with `analysis/gradient_clipping/clip_test_1d.py --condition joint --max-norm 1 --init randn`, dataset seed 0, training seeds 0–2 (width 16, batch 512, 5000 epochs).
`--init randn` builds the models as for the reference run, then draws new weights and biases of each `FourierConv1d` of FGRU and FRNN with `torch.randn` (same scale, complex) from a separate generator seeded with `--seed`.
So REF, all other initial weights and the batch order are the same as in the reference run (`check_init.py`, CPU).
With joint clipping, the three models share one clipping scale, so REF can change too: it is not a reproducibility check here.

Reference: the runs of the clipping sweep with the same seeds and `--condition joint --max-norm 1` (`../gradient_clipping/results/summary.json`).

Job: `init_randn_1d.sbatch`, 3 array tasks (seeds 0–2), Andrena, one A100 each, submitted 14 December 2026.
Summary: `results/summary.json` and `results/validation.png`.

## Results

Validation MSE:

| Model | Seed | Reference (`rand`) | `randn` | `randn` / reference |
|---|---|---|---|---|
| FGRU | 0 | 5.52e-2 | 1.31e-1 | 2.4x |
| | 1 | 2.55e-2 | 5.24e-2 | 2.1x |
| | 2 | 1.25e-1 | 2.45e-1 | 2.0x |
| | Geometric mean | 5.61e-2 | 1.19e-1 | 2.1x |
| FRNN | 0 | 4.54e-2 | 2.78e-2 | 0.61x |
| | 1 | 4.83e-2 | 3.76e-2 | 0.78x |
| | 2 | 1.05e-1 | 4.27e-2 | 0.41x |
| | Geometric mean | 6.13e-2 | 3.55e-2 | 0.58x |
| REF | 0 | 0.646 | 0.593 | |
| | 1 | 0.611 | 0.652 | |
| | 2 | 0.564 | 0.579 | |

Training MSE at the last epoch with `randn`: FGRU 5.62e-2, 2.12e-2, 9.18e-2; FRNN 8.28e-3, 1.36e-2, 1.07e-2 (seeds 0–2).

Comparison with the paper:

| Model | Paper | `randn`, geometric mean / paper | `randn`, best seed / paper |
|---|---|---|---|
| FGRU | 7.79e-3 | 15x | 6.7x |
| FRNN | 1.43e-2 | 2.5x | 1.9x |

## Discussion

- The plan's criterion for a candidate was: FGRU or FRNN improves in all 3 seeds and comes within about 2x of the paper.
  FRNN improves in all 3 seeds and its spread becomes smaller, but its geometric mean stays 2.5x above the paper; only the best seed is just within 2x.
  FGRU becomes worse in all 3 seeds, so with `randn` the gap of FGRU becomes about 15x.
- The paper has FGRU better than FRNN (7.79e-3 against 1.43e-2); with `randn`, FGRU is 3.4x worse than FRNN.
  So `randn` does not give the ranking of the paper either.
- On the 2D wave, the 11 April configuration (also with `randn`) did not improve FGRU or FRNN (`../wave2d_0411/report.md`).
- REF changes by at most 8% per seed, through the joint clip.

## Conclusion

The `randn` initialisation of `10b0eb8` does not explain the values of the paper on the linear string: it makes FGRU about 2x worse and leaves FRNN 2.5x above the paper.
It was the last configuration candidate in the history of `train_1d_string.py`, so no configuration in the scripts explains the gap on the linear string.

## How to reproduce

From the root of a checkout of this branch with `.venv` and the dataset of seed 0:

```bash
uv run python analysis/init_randn/check_init.py
sbatch analysis/init_randn/init_randn_1d.sbatch
uv run python analysis/gradient_clipping/clip_test_1d.py --merge --out-dir output/init_randn
```
