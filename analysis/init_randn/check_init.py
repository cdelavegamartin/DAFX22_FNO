"""Check of --init in clip_test_1d.py: only the FourierConv1d weights of FGRU and FRNN change.

With rand (the default), the models are bit-identical to build_models.
With randn, the weights and biases of each FourierConv1d of FGRU and FRNN are new and
have negative values (torch.rand gives none), and all other parameters are bit-identical.

Usage (CPU, seconds):
  uv run python analysis/init_randn/check_init.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gradient_clipping"))

from clip_test_1d import WIDTHS, build_models, with_init  # noqa: E402

SIZE = 65  # points of the string data
SEED = 0


def check(width):
    reference = build_models(SIZE, SEED, width)
    for init in ("rand", "randn"):
        models = with_init(build_models(SIZE, SEED, width), init, SEED)
        for name, model in models.items():
            expected = reference[name].state_dict()
            for key, value in model.state_dict().items():
                tested = name in ("gru", "rnn") and key.endswith(("weights", "biases"))
                if init == "randn" and tested:
                    assert value.shape == expected[key].shape, (name, key)
                    assert value.min() < 0, (name, key)
                else:
                    assert torch.equal(value, expected[key]), (init, name, key)


def main():
    for system, width in WIDTHS.items():
        check(width)
        print(f"{system} (width {width}): pass")


if __name__ == "__main__":
    main()
