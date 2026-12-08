"""Share of the spatial energy of the 1D string data that REF's spectral layers drop.

FNO_Markov_1d (dafx22_fno/modules/fno_ref.py) pads x by 2 points (65 -> 67) and its
SpectralConv1d keeps only rfft bins 0 to 19 of the 34 bins of the padded grid.
This script normalises a dataset as dafx22_fno.datasets.load_normalised (per-channel
std of all output steps), pads x by 2 zeros, and prints the share of energy in
bins 20 and above, per channel, for the training plucks, the training random initial
conditions and the validation set (the last ceil(10%) trajectories, all random).
It also prints the cumulative energy share of the validation set at some bins.

The data spectrum is a proxy: REF's spectral layers act on the lifted features
(fc0 of the data and the grid), and its 1x1 Conv1d path and GELU can make energy
above bin 19.

Usage (CPU, seconds):
  uv run python generate_dataset.py string
  uv run python analysis/ref_modes/ref_bins_energy.py output/datasets/string-n_1024-seed_0.npy
"""

import argparse
from pathlib import Path

import numpy as np

REF_MODES = 20  # modes1 of SpectralConv1d in FNO_Markov_1d
REF_PADDING = 2  # padding of FNO_Markov_1d
CHANNELS = ("deflection", "velocity")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dataset", type=Path, help="array from generate_dataset.py")
    parser.add_argument("--val-split", type=float, default=0.1)
    args = parser.parse_args()

    data = np.load(args.dataset)  # (trajectories, steps, x, channels)
    data = data / data[:, 1:].std(axis=(0, 1, 2), ddof=1)  # as load_normalised
    n, steps, _, channels = data.shape
    num_val = int(np.ceil(args.val_split * n))
    padded = np.concatenate([data, np.zeros((n, steps, REF_PADDING, channels), data.dtype)], axis=2)
    energy = np.abs(np.fft.rfft(padded, axis=2)) ** 2  # (n, steps, bins, channels)
    bins = energy.shape[2]
    print(
        f"{args.dataset}: {data.shape}, padded x = {padded.shape[2]}, "
        f"rfft bins = {bins}, validation = last {num_val}"
    )
    groups = {
        "training, plucks": slice(0, n // 2),
        "training, random": slice(n // 2, n - num_val),
        "validation (random)": slice(n - num_val, n),
    }
    for name, rows in groups.items():
        per_bin = energy[rows].sum(axis=(0, 1))  # (bins, channels)
        shares = ", ".join(
            f"{CHANNELS[c]} {100 * per_bin[REF_MODES:, c].sum() / per_bin[:, c].sum():.1f}%"
            for c in range(channels)
        )
        print(f"  energy in bins {REF_MODES}-{bins - 1} | {name:22s} | {shares}")
    per_bin = energy[n - num_val :].sum(axis=(0, 1, 3))
    cumulative = np.cumsum(per_bin) / per_bin.sum()
    marks = sorted({10, 15, REF_MODES - 1, 25, bins - 1})
    print(
        "  validation, both channels: cumulative energy share at bin "
        + ", ".join(f"{b}: {100 * cumulative[b]:.1f}%" for b in marks)
    )


if __name__ == "__main__":
    main()
