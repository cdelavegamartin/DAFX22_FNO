"""Joint vs separate gradient clipping for the 1D string models of Parker et al. (2022).

train_1d_string.py (commit e08b4b0) trains FGRU, FRNN and REF with one AdamW over all
their parameters and clips the norm of their concatenated gradients to 1.
The loss is log10(MSE), whose gradient is grad(MSE) / (MSE ln 10), so the model with
the lowest loss dominates the joint norm and the clip shrinks the steps of the others.

This script trains the three models under two conditions that differ only in clipping:
  joint     one AdamW and one OneCycleLR over all parameters, joint clipping (paper)
  separate  one AdamW and one OneCycleLR per model, each model clipped on its own
Both start from the same initial weights and see the same batches.
AdamW and OneCycleLR act per parameter, so the optimisers are equivalent across conditions.

Usage (system: string or nonlinear_string):
  uv run python generate_dataset.py string
  uv run python analysis/gradient_clipping/clip_test_1d.py --system string --condition joint
  uv run python analysis/gradient_clipping/clip_test_1d.py --system string --condition separate
  uv run python analysis/gradient_clipping/clip_test_1d.py --merge
--ref-modes sets the number of rfft bins of REF's spectral layers (default 20, as
e08b4b0; at most the bins of the padded grid); see with_ref_modes.
--width sets the width of all three models (default: WIDTHS of the system).
--init randn draws the FourierConv1d weights of FGRU and FRNN from a normal
distribution, as at commit 10b0eb8 (default rand, as e08b4b0); see with_init.
Each run writes <condition>.json and <condition>-models.pt (state dicts and
normalisation multipliers) to results/<system>/max_norm_<m>/seed_<s>; --merge reads
every run and writes results/summary.json (validation MSE per seed, geometric mean,
min, max), results/validation.png and results/<system>/clipping-max_norm_<m>.png.
"""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from dafx22_fno.datasets import load_normalised  # noqa: E402
from dafx22_fno.modules.fno_gru import FNO_GRU_1d  # noqa: E402
from dafx22_fno.modules.fno_ref import FNO_Markov_1d  # noqa: E402
from dafx22_fno.modules.fno_rnn import FNO_RNN_1d  # noqa: E402
from dafx22_fno.modules.layers import FourierConv1d  # noqa: E402
from dafx22_fno.sweep_plots import MODEL_LABELS, plot_training, plot_validation  # noqa: E402
from dafx22_fno.training import (  # noqa: E402
    CONDITIONS,
    Hyperparameters,
    save_models,
    to_lists,
    train,
    validate,
)

# Model width of train_1d_string.py and train_1d_nonlinear_string.py at commit
# e08b4b0; the other settings are the same for both
WIDTHS = {"string": 16, "nonlinear_string": 32}
HYPERPARAMETERS = Hyperparameters(lr=2e-4, max_lr=1e-3, weight_decay=1e-4, max_norm=1.0)
NAMES = ("gru", "rnn", "ref")
REF_MODES = 20  # modes1 of SpectralConv1d in FNO_Markov_1d
INITS = ("rand", "randn")  # FourierConv1d initialisation: e08b4b0, 10b0eb8
LABELS = MODEL_LABELS


def build_models(size, seed, width):
    """FGRU, FRNN, REF in the order and seeding of e08b4b0."""
    torch.manual_seed(seed)
    return {
        "gru": FNO_GRU_1d(2, 2, size, width=width),
        "rnn": FNO_RNN_1d(2, 2, size, depth=3, width=width),
        "ref": FNO_Markov_1d(2, 2, size, depth=3, width=width),
    }


def with_ref_modes(ref, modes, seed):
    """REF with `modes` rfft bins in each spectral layer, in place.

    Bins that REF already has keep their weights. New bins are drawn as in
    SpectralConv1d (scale * rand, complex), from a generator seeded with `seed`, so the
    global random state and all other weights stay as build_models made them.
    (Building REF with more modes would draw more random numbers and change all its
    weights.)
    """
    max_modes = (ref.spatial_size + ref.padding) // 2 + 1
    if not 1 <= modes <= max_modes:
        raise ValueError(f"REF modes must be 1 to {max_modes}, not {modes}")
    generator = torch.Generator().manual_seed(seed)
    for layer in ref.fourier_conv_layers:
        kept = layer.weights1.data[:, :, :modes]  # (in, out, modes, real/imaginary)
        new = layer.scale * torch.rand(
            layer.in_channels,
            layer.out_channels,
            modes - kept.shape[2],
            dtype=torch.cfloat,
            generator=generator,
        )
        layer.weights1 = torch.nn.Parameter(torch.cat([kept, torch.view_as_real(new)], dim=2))
        layer.modes1 = modes
    return ref


def with_init(models, init, seed):
    """FGRU and FRNN with the FourierConv1d initialisation `init`, in place.

    rand keeps the weights of build_models (e08b4b0). randn draws new weights and
    biases of each FourierConv1d as at commit 10b0eb8 (same scales, torch.randn instead
    of torch.rand), from a generator seeded with `seed`, so the global random state and
    all other weights stay as build_models made them.
    """
    if init not in INITS:
        raise ValueError(f"init must be one of {INITS}, not {init!r}")
    if init == "rand":
        return models
    generator = torch.Generator().manual_seed(seed)
    for name in ("gru", "rnn"):
        for layer in models[name].modules():
            if not isinstance(layer, FourierConv1d):
                continue
            c_in, c_out, size = layer.in_channels, layer.out_channels, layer.size
            for param, shape, scale in (
                (layer.weights, (c_in, c_out, size), 1 / (c_in * c_out)),
                (layer.biases, (c_out, size), 1 / c_out),
            ):
                new = scale * torch.randn(*shape, dtype=torch.cfloat, generator=generator)
                param.data.copy_(torch.view_as_real(new))
    return models


def load_runs(results_dir):
    """{system: {max norm: {condition: [run per seed]}}} from results/<system>/max_norm_*/seed_*/."""
    runs = {}
    for path in sorted(results_dir.glob("*/max_norm_*/seed_*/*.json")):
        run = json.loads(path.read_text())
        config = run["config"]
        max_norm = float(config.get("max_norm", 1.0))  # the first runs predate --max-norm
        by_condition = runs.setdefault(config["system"], {}).setdefault(max_norm, {})
        by_condition.setdefault(config["condition"], []).append(run)
    return {
        system: dict(sorted(by_norm.items())) for system, by_norm in sorted(runs.items())
    }


def merge(results_dir):
    """Figures and summary.json over seeds of every run in results_dir."""
    runs = load_runs(results_dir)
    summary, validation = {}, {}
    for system, by_norm in runs.items():
        validation[system] = {}
        for max_norm, by_condition in by_norm.items():
            rows = [
                (condition, [run["log"] for run in by_condition[condition]], condition == "joint")
                for condition in CONDITIONS
                if condition in by_condition
            ]
            plot_training(
                rows,
                results_dir / system / f"clipping-max_norm_{max_norm:g}.png",
                f"{system}, max norm {max_norm:g}",
            )
            validation[system][f"{max_norm:g}"] = {
                condition: {
                    name: [run["validation"][name]["val_mse"] for run in by_condition[condition]]
                    for name in NAMES
                }
                for condition in CONDITIONS
                if condition in by_condition
            }
            summary.setdefault(system, {})[f"{max_norm:g}"] = {
                condition: {
                    "seeds": [run["config"]["seed"] for run in by_condition[condition]],
                    **{
                        name: {
                            "val_mse": values,
                            "geometric_mean": float(np.exp(np.mean(np.log(values)))),
                            "min": min(values),
                            "max": max(values),
                        }
                        for name, values in by_model.items()
                    },
                }
                for condition, by_model in validation[system][f"{max_norm:g}"].items()
            }
    plot_validation(validation, results_dir / "validation.png", "max norm")
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for system, by_norm in summary.items():
        for max_norm, by_condition in by_norm.items():
            for condition, res in by_condition.items():
                line = ", ".join(
                    f"{LABELS[n]} {res[n]['geometric_mean']:.3e} "
                    f"[{res[n]['min']:.1e}, {res[n]['max']:.1e}]"
                    for n in NAMES
                )
                print(f"{system}, max norm {max_norm}, {condition} "
                      f"(seeds {res['seeds']}): {line}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--system", choices=sorted(WIDTHS), default="string")
    parser.add_argument("--condition", choices=("joint", "separate"))
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-norm",
        type=float,
        default=HYPERPARAMETERS.max_norm,
        help="gradient clipping threshold; inf disables clipping",
    )
    parser.add_argument(
        "--ref-modes",
        type=int,
        default=REF_MODES,
        help=f"rfft bins of REF's spectral layers (default {REF_MODES}; at most the bins "
        "of the padded grid); other values need --out-dir",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="width of FGRU, FRNN and REF (default: 16 for string, 32 for "
        "nonlinear_string, as e08b4b0); other values need --out-dir",
    )
    parser.add_argument(
        "--init",
        choices=INITS,
        default=INITS[0],
        help="FourierConv1d initialisation of FGRU and FRNN: rand (default, e08b4b0) or "
        "randn (10b0eb8); randn needs --out-dir",
    )
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="dataset from generate_dataset.py "
        "(default: output/datasets/<system>-n_1024-seed_0.npy)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="default: analysis/gradient_clipping/results/<system>/"
        "max_norm_<max norm>/seed_<seed>",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="figures and summary over all runs in --out-dir (default: results/)",
    )
    args = parser.parse_args()
    if args.merge:
        merge(args.out_dir or HERE / "results")
        return
    if args.ref_modes != REF_MODES and args.out_dir is None:
        parser.error("--ref-modes other than the default needs --out-dir")
    width = args.width or WIDTHS[args.system]
    if width != WIDTHS[args.system] and args.out_dir is None:
        parser.error("--width other than the default needs --out-dir")
    if args.init != INITS[0] and args.out_dir is None:
        parser.error("--init other than the default needs --out-dir")
    data_path = args.data or Path(f"output/datasets/{args.system}-n_1024-seed_0.npy")
    out_dir = args.out_dir or (
        HERE / "results" / args.system / f"max_norm_{args.max_norm:g}" / f"seed_{args.seed}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.condition is None:
        parser.error("--condition is required unless --merge is given")
    if args.threads:
        torch.set_num_threads(args.threads)

    x_train, y_train, x_val, y_val, norms = load_normalised(data_path)
    print(f"data: train {tuple(y_train.shape)}, validation {tuple(y_val.shape)}")
    models = build_models(x_train.shape[2], args.seed, width)
    with_ref_modes(models["ref"], args.ref_modes, args.seed)
    with_init(models, args.init, args.seed)
    models = {n: m.to(args.device) for n, m in models.items()}
    log = train(
        models,
        (x_train, y_train),
        args.condition,
        dataclasses.replace(HYPERPARAMETERS, max_norm=args.max_norm),
        args.epochs,
        args.batch_size,
        args.seed,
        args.device,
    )
    result = {
        "config": {
            "system": args.system,
            "condition": args.condition,
            "data": str(data_path),
            "width": width,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "max_norm": args.max_norm,
            "ref_modes": args.ref_modes,
            "init": args.init,
        },
        "validation": validate(models, x_val, y_val, args.device),
        "log": to_lists(log),
    }
    (out_dir / f"{args.condition}.json").write_text(json.dumps(result, indent=2) + "\n")
    save_models(models, norms, out_dir / f"{args.condition}-models.pt")


if __name__ == "__main__":
    main()
