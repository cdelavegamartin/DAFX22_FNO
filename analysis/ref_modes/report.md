# REF with all spatial frequency bins on the 1D strings

Part of the search for the configuration that made the MSE values of Parker et al. (2022) (thesis issue cdelavegamartin/phd-thesis#95).

Seeds 0–2 on the tension-modulated string, seed 0 on the linear string.

## Summary

- On the tension-modulated string, REF with all 34 bins has a validation MSE of 0.113 (geometric mean of seeds 0–2), against 0.560 with the 20 bins of the published model (5.0x better).
  The gain is 4.8x to 5.2x in each seed, so the spectral limit of REF is the main cause of its failure on this system.
- On the linear string, all bins have no effect (0.483 against 0.493).
  There, the cause of REF's failure is elsewhere.
- FGRU and FRNN give the values of the reference runs to 3 digits in all seeds, so the runs are the same as the reference except for REF's bins.

## Question

On both 1D strings, REF has a validation MSE of 0.53 to 1.01 with all clipping settings (`../results.md`); a value near 1 is the error of a zero prediction.
On the 2D wave, REF is the best model.
`FNO_Markov_1d` uses `SpectralConv1d(width, width, modes1=20)`: with 65 points and a padding of 2, `rfft` gives 34 bins, so REF drops bins 20 to 33 in each spectral layer.
FGRU and FRNN use `FourierConv1d`, which keeps all bins but the Nyquist bin.
Does this limit explain why REF fails on the strings?

## Pre-check of the data

`ref_bins_energy.py` (CPU; dataset seed 0, normalised as for training, padded to 67 points):

| Data | Energy in bins 20–33: deflection / velocity |
|---|---|
| Linear string, validation (all random initial conditions) | 15.1% / 0.5% |
| Tension-modulated string, validation | 6.3% / 40.7% |
| Training plucks (both strings) | 0.0–0.9% |

The string solver has 50 modes, and mode ν falls near bin ν/2.
If REF could not carry bins 20–33 at all, the floor of its MSE would be about (15.1 + 0.5) / 2 ≈ 0.08 on the linear string and (6.3 + 40.7) / 2 ≈ 0.24 on the tension-modulated string.
This is not a strict bound, because the 1x1 convolution path and GELU can make energy above bin 19.
So the pre-check expects a small effect on the linear string and possibly a large one on the tension-modulated string.

## Configuration

`analysis/gradient_clipping/clip_test_1d.py --condition separate --max-norm 1 --ref-modes 34`, dataset seed 0, published settings for each string (width 16 for the linear string, 32 for the tension-modulated string; batch 512, 5000 epochs).
Separate clipping at 1 is the best setting of REF (`../results.md`), and with separate clipping REF does not depend on FGRU and FRNN.

`--ref-modes 34` builds the models as for the reference run and then widens each `SpectralConv1d` of REF: bins 0–19 keep their initial weights, and bins 20–33 are drawn from the same distribution (scale · `torch.rand`, complex) with a separate generator.
So all initial weights except the new bins, and the batch order, are the same as in the reference run (`check_ref_modes.py`, CPU).

Reference: the runs of the clipping sweep with the same seed and `--condition separate --max-norm 1` (`../gradient_clipping/results/summary.json`).

Job: `ref_modes_1d.sbatch`, tasks 1–2 (seed 0, both strings), Andrena, one A100 each, submitted 8 December 2026.
Tasks 3–4 (tension-modulated string, seeds 1 and 2) were submitted on 14 December 2026.

## Results

Validation MSE, seed 0:

| System | Model | Reference (20 bins) | All 34 bins |
|---|---|---|---|
| Linear string | FGRU | 5.16e-2 | 5.16e-2 |
| | FRNN | 4.32e-2 | 4.32e-2 |
| | REF | 0.493 | 0.483 |
| Tension-modulated string | FGRU | 8.67e-3 | 8.67e-3 |
| | FRNN | 2.98e-2 | 2.98e-2 |
| | REF | 0.569 | **0.117** |

Training MSE of REF at the last epoch:

| System | Reference (20 bins) | All 34 bins |
|---|---|---|
| Linear string | about 0.25 (seeds 1, 2: 0.245, 0.256) | 0.203 |
| Tension-modulated string | about 0.27 (seeds 1, 2: 0.286, 0.256) | 0.089 |

The training MSE of the seed-0 reference runs is not in this checkout; the values of seeds 1 and 2 show its level.

Tension-modulated string, all seeds (validation MSE; training MSE of REF at the last epoch):

| Seed | FGRU, 20 / 34 bins | FRNN, 20 / 34 bins | REF, 20 bins | REF, 34 bins | Gain of REF | REF training, 20 / 34 bins |
|---|---|---|---|---|---|---|
| 0 | 8.67e-3 / 8.67e-3 | 2.98e-2 / 2.98e-2 | 0.569 | 0.117 | 4.9x | — / 0.089 |
| 1 | 3.29e-3 / 3.29e-3 | 3.10e-2 / 3.10e-2 | 0.588 | 0.122 | 4.8x | 0.286 / 0.079 |
| 2 | 2.46e-3 / 2.46e-3 | 3.10e-2 / 3.10e-2 | 0.524 | 0.101 | 5.2x | 0.256 / 0.098 |
| Geometric mean | | | 0.560 | 0.113 | 5.0x | |

## Discussion

- Tension-modulated string: the validation MSE falls 5.0x (4.8x to 5.2x in each seed), well below the limit of 0.2 that the plan set for a large effect, and below the floor of about 0.24 that the pre-check gives for a REF that cannot carry bins 20–33.
  The training MSE falls too (about 0.27 to 0.08–0.10), and the gap between training and validation becomes small (for example 0.089 against 0.117 in seed 0).
  So the limit is the main cause of the failure of REF on this system.
  REF is still worse than FGRU (2.5e-3 to 8.7e-3) and FRNN (about 3.0e-2).
  The paper gives 1.06 for REF on this system.
- Linear string: neither the validation MSE nor the gap between training (0.203) and validation (0.483) changes much.
  This agrees with the pre-check: the energy above bin 19 can explain at most a small part (a floor of about 0.08) of REF's error.
  A possible cause is the shift between training and validation: half of the training trajectories are plucks, which have almost no energy above bin 19, and the validation set has only random initial conditions.
  This report does not test it.

## Conclusion

The spectral limit of `FNO_Markov_1d` (20 of 34 bins) is the main cause of the failure of REF on the tension-modulated string: with all bins, REF improves 5.0x in all three seeds.
It is not a cause on the linear string (one seed).

## How to reproduce

From the root of a checkout of this branch with `.venv` and the datasets of seed 0:

```bash
uv run python analysis/ref_modes/ref_bins_energy.py output/datasets/nonlinear_string-n_1024-seed_0.npy
uv run python analysis/ref_modes/check_ref_modes.py
sbatch analysis/ref_modes/ref_modes_1d.sbatch
uv run python analysis/gradient_clipping/clip_test_1d.py --merge --out-dir output/ref_modes
```
