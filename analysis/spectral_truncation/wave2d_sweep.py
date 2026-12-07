"""Full-scale 2D wave training with the original or the full-spectrum FourierConv2d (issue #2).

Follows train_2d_wave.py at commit e08b4b0 (Parker et al., 2022): FGRU, FRNN and REF at
width 8, one AdamW (lr 1e-4, weight decay 1e-4) and one OneCycleLR (max 1e-3) over all
their parameters, joint gradient clipping at 1, log10(MSE) loss, batch 400, 5000 epochs,
33 output steps.
`--layer full` replaces the FourierConv2d layers of FGRU and FRNN by
FourierConv2dFullSpectrum, keeping the original initial weights for kx >= 0; REF has no
FourierConv2d and starts from the same weights in both layers.
`--width` sets the width of FGRU and FRNN (default 8, as in the paper), as a control for
the parameter count of the full-spectrum layer; REF stays at width 8. The models share one
seeded random stream, so REF starts from other weights when the width is not 8.
The models train on the first 33 output steps of a longer dataset and validate on its
last 10% of trajectories, over 33 steps (the paper's metric) and per step over all steps.

Usage:
  uv run python generate_dataset.py wave2d --steps 67   # 66 output steps
  uv run python analysis/spectral_truncation/wave2d_sweep.py --layer original --width 8 --seed 0 --device cuda
  uv run python analysis/spectral_truncation/wave2d_sweep.py --merge
Each run writes run.json and models.pt (state dicts and normalisation multipliers) to
wave2d_sweep/layer_<layer>-width_<width>/seed_<seed>; --merge reads every run and writes
wave2d_sweep/summary.json (validation MSE per seed, also per step, and the closure of each arm),
validation.png, validation_vs_parameters.png, validation_per_step.png and training.png.
An arm is one (layer, width) pair; its closure is the fraction of the log gap in
validation MSE between the original and the full-spectrum layer at width 8 that it closes.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from dafx22_fno.datasets import load_normalised  # noqa: E402
from dafx22_fno.modules.fno_gru import FNO_GRU_2d  # noqa: E402
from dafx22_fno.modules.fno_ref import FNO_Markov_2d  # noqa: E402
from dafx22_fno.modules.fno_rnn import FNO_RNN_2d  # noqa: E402
from dafx22_fno.sweep_plots import (  # noqa: E402
    MODEL_LABELS,
    plot_per_step,
    plot_training,
    plot_validation,
    plot_validation_vs_parameters,
)
from dafx22_fno.training import (  # noqa: E402
    Hyperparameters,
    save_models,
    to_lists,
    train,
    validate,
)
from full_spectrum import use_full_spectrum  # noqa: E402

WIDTH = 8  # paper; also the width of REF in every run
TRAIN_STEPS = 33
HYPERPARAMETERS = Hyperparameters(lr=1e-4, max_lr=1e-3, weight_decay=1e-4, max_norm=1.0)
LAYERS = ("original", "full")
LAYER_LABELS = {"original": "original layer", "full": "full-spectrum layer"}
ARM_LABELS = {"original": "original", "full": "full spectrum"}  # short, for tick labels
NAMES = ("gru", "rnn", "ref")
# Validation MSE of Parker et al. (2022), table of the 2D wave equation
PAPER_VAL_MSE = {"gru": 1.86e-2, "rnn": 1.54e-2, "ref": 1.12e-4}
RESULTS = HERE / "wave2d_sweep"


def with_full_spectrum(model):
    """Copy of `model` with full-spectrum layers and the same weights for kx >= 0."""
    full = use_full_spectrum(copy.deepcopy(model))
    missing, unexpected = full.load_state_dict(model.state_dict(), strict=False)
    assert not unexpected and all(k.endswith(("_neg")) for k in missing), (missing, unexpected)
    return full


def build_models(nx, ny, seed, layer, width):
    """FGRU and FRNN at `width`, REF at WIDTH, in the order of e08b4b0, seeded.

    FGRU and FRNN are converted for `full`.
    """
    torch.manual_seed(seed)
    models = {
        "gru": FNO_GRU_2d(3, 3, nx, ny, width=width),
        "rnn": FNO_RNN_2d(3, 3, nx, ny, depth=3, width=width),
        "ref": FNO_Markov_2d(3, 3, nx, ny, depth=3, width=WIDTH),
    }
    if layer == "full":
        models["gru"] = with_full_spectrum(models["gru"])
        models["rnn"] = with_full_spectrum(models["rnn"])
    return models


def run(args):
    out_dir = args.out_dir or RESULTS / f"layer_{args.layer}-width_{args.width}" / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train, x_val, y_val, norms = load_normalised(args.data, train_steps=TRAIN_STEPS)
    print(f"data: train {tuple(y_train.shape)}, validation {tuple(y_val.shape)}")
    models = build_models(x_train.shape[2], x_train.shape[3], args.seed, args.layer, args.width)
    models = {n: m.to(args.device) for n, m in models.items()}
    log = train(
        models,
        (x_train, y_train),
        "joint",
        HYPERPARAMETERS,
        args.epochs,
        args.batch_size,
        args.seed,
        args.device,
    )
    # Allocated: what the tensors need; reserved: what the caching allocator held, which
    # is larger on a GPU with more memory than necessary (smoke tests)
    peak_memory_gib = (
        {
            "allocated": torch.cuda.max_memory_allocated() / 2**30,
            "reserved": torch.cuda.max_memory_reserved() / 2**30,
        }
        if args.device.startswith("cuda")
        else None
    )
    print(f"peak GPU memory (GiB): {peak_memory_gib}")
    result = {
        "peak_gpu_memory_gib": peak_memory_gib,
        "config": {
            "layer": args.layer,
            "data": str(args.data),
            "width": args.width,
            "train_steps": TRAIN_STEPS,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "parameters": {n: sum(p.numel() for p in m.parameters()) for n, m in models.items()},
        },
        "validation": validate(models, x_val, y_val, args.device, train_steps=TRAIN_STEPS),
        "log": to_lists(log),
    }
    (out_dir / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    save_models(models, norms, out_dir / "models.pt")


def arm_key(layer, width):
    return f"{layer}-width_{width}"


def arm_label(layer, width):
    return f"{ARM_LABELS[layer]}\nwidth {width}"


def closure(val_mse):
    """Fraction of the log gap between original and full-spectrum at WIDTH that each arm closes.

    Geometric means over seeds; 0 is the original layer at WIDTH, 1 the full-spectrum layer.
    Only FGRU and FRNN, the models whose width changes.
    """
    a, b = arm_key("original", WIDTH), arm_key("full", WIDTH)
    if a not in val_mse or b not in val_mse:
        return {}
    log_mean = {k: {n: np.mean(np.log(v)) for n, v in by_model.items()} for k, by_model in val_mse.items()}
    return {
        k: {n: float((log_mean[a][n] - log_mean[k][n]) / (log_mean[a][n] - log_mean[b][n])) for n in ("gru", "rnn")}
        for k in val_mse
        if k not in (a, b)
    }


def merge(results_dir):
    """Figures and summary.json over seeds of every run in results_dir, per (layer, width) arm."""
    by_arm = {}
    for path in sorted(results_dir.glob("layer_*/seed_*/run.json")):
        result = json.loads(path.read_text())
        by_arm.setdefault((result["config"]["layer"], result["config"]["width"]), []).append(result)
    arms = sorted(by_arm, key=lambda arm: (LAYERS.index(arm[0]), arm[1]))
    runs = {arm_key(*arm): by_arm[arm] for arm in arms}
    labels = {arm_key(*arm): arm_label(*arm) for arm in arms}
    val_mse = {k: {n: [r["validation"][n]["val_mse"] for r in rs] for n in NAMES} for k, rs in runs.items()}
    summary = {
        "paper": PAPER_VAL_MSE,
        **{
            k: {
                "layer": rs[0]["config"]["layer"],
                "width": rs[0]["config"]["width"],
                "parameters": rs[0]["config"]["parameters"],
                "seeds": [r["config"]["seed"] for r in rs],
                **{
                    n: {
                        "val_mse": values,
                        "geometric_mean": float(np.exp(np.mean(np.log(values)))),
                        "min": min(values),
                        "max": max(values),
                        # Per seed, so the extrapolation results survive without the raw runs
                        "val_mse_per_step": [r["validation"][n]["val_mse_per_step"] for r in rs],
                    }
                    for n, values in val_mse[k].items()
                },
            }
            for k, rs in runs.items()
        },
        "closure": closure(val_mse),
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_validation(
        {f"2D wave, validation MSE over {TRAIN_STEPS} steps": {
            labels[k]: {"joint clipping": by_model} for k, by_model in val_mse.items()
        }},
        results_dir / "validation.png",
        "FourierConv2d",
    )
    plot_validation_vs_parameters(
        {
            n: [
                (LAYER_LABELS[summary[k]["layer"]], summary[k]["parameters"][n], val_mse[k][n],
                 f"width {summary[k]['width']}")
                for k in runs
            ]
            for n in ("gru", "rnn")
        },
        results_dir / "validation_vs_parameters.png",
        f"2D wave, validation MSE over {TRAIN_STEPS} steps",
    )
    plot_per_step(
        {
            labels[k]: {n: [r["validation"][n]["val_mse_per_step"] for r in rs] for n in NAMES}
            for k, rs in runs.items()
        },
        results_dir / "validation_per_step.png",
        TRAIN_STEPS,
    )
    plot_training(
        [(labels[k].replace("\n", ", "), [r["log"] for r in rs], True) for k, rs in runs.items()],
        results_dir / "training.png",
        "2D wave, joint clipping at 1",
    )
    print("| model | paper | " + " | ".join(labels[k].replace("\n", ", ") for k in runs) + " |")
    print("|---|---|" + "---|" * len(runs))
    for n in NAMES:
        cells = [
            f"{summary[k][n]['geometric_mean']:.2e} [{summary[k][n]['min']:.1e}, {summary[k][n]['max']:.1e}]"
            for k in runs
        ]
        print(f"| {MODEL_LABELS[n]} | {PAPER_VAL_MSE[n]:.2e} | " + " | ".join(cells) + " |")
    for k, by_model in summary["closure"].items():
        print(f"closure {k}: " + ", ".join(f"{MODEL_LABELS[n]} {c:.2f}" for n, c in by_model.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--layer", choices=LAYERS)
    parser.add_argument("--width", type=int, default=WIDTH, help="width of FGRU and FRNN")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=400)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("output/datasets/wave2d-n_1024-steps_67-seed_0.npy"),
        help="dataset from generate_dataset.py with at least 34 time steps",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="run: default wave2d_sweep/layer_<layer>-width_<width>/seed_<seed>; "
        "--merge: default wave2d_sweep/",
    )
    parser.add_argument("--merge", action="store_true", help="figures and summary over all runs")
    args = parser.parse_args()
    if args.merge:
        merge(args.out_dir or RESULTS)
    elif args.layer is None:
        parser.error("--layer is required unless --merge is given")
    else:
        run(args)


if __name__ == "__main__":
    main()
