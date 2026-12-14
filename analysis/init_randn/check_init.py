"""Check of --init in clip_test_1d.py: only the tested initial weights change.

For both string widths, with the 65 points of the string data:
- with rand (the default), the models are bit-identical to build_models;
- with randn, the weights and biases of each FourierConv1d of FGRU and FRNN are new,
  and all other parameters of FGRU, FRNN and REF are bit-identical;
- the new values are normal at the scales of FourierConv1d (real and imaginary parts
  have mean near 0, negative values, and the std of a cfloat randn times the scale);
- the same seed gives the same weights, another seed other weights;
- an unknown initialisation is refused.

Usage (CPU, seconds):
  uv run python analysis/init_randn/check_init.py
"""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gradient_clipping"))

from clip_test_1d import WIDTHS, build_models, with_init  # noqa: E402

SIZE = 65  # points of the string data
SEED = 0
TESTED = ("weights", "biases")  # parameter names of FourierConv1d


def is_tested(name, key):
    return name in ("gru", "rnn") and key.rsplit(".", 1)[-1] in TESTED


def check(width):
    reference = build_models(SIZE, SEED, width)

    same = with_init(build_models(SIZE, SEED, width), "rand", SEED)
    for name, model in same.items():
        expected = reference[name].state_dict()
        for key, value in model.state_dict().items():
            assert torch.equal(value, expected[key]), (name, key)

    normal = with_init(build_models(SIZE, SEED, width), "randn", SEED)
    tested = 0
    for name, model in normal.items():
        expected = reference[name].state_dict()
        for key, value in model.state_dict().items():
            if not is_tested(name, key):
                assert torch.equal(value, expected[key]), (name, key)
                continue
            tested += 1
            assert value.shape == expected[key].shape, (name, key)
            # Scale of FourierConv1d: weights (in, out, size, 2) 1 / (in * out),
            # biases (out, size, 2) 1 / out
            dims = value.shape[:2] if key.endswith("weights") else value.shape[:1]
            scale = 1 / math.prod(dims)
            assert expected[key].min() >= 0 and expected[key].max() < scale, (name, key)
            parts = value / scale  # real and imaginary parts, std 1 / sqrt(2) each
            assert parts.min() < 0, (name, key)
            assert abs(parts.mean()) < 0.1, (name, key)
            assert abs(parts.std() - 1 / math.sqrt(2)) < 0.1, (name, key, parts.std())
    assert tested == 2 * (3 + 3), tested  # FGRU: 3 layers, FRNN: 3 layers

    again = with_init(build_models(SIZE, SEED, width), "randn", SEED)
    other = with_init(build_models(SIZE, SEED, width), "randn", SEED + 1)
    for name in ("gru", "rnn"):
        a, b, c = (m[name].state_dict() for m in (normal, again, other))
        for key in a:
            if is_tested(name, key):
                assert torch.equal(a[key], b[key]), (name, key)
                assert not torch.equal(a[key], c[key]), (name, key)

    try:
        with_init(build_models(SIZE, SEED, width), "uniform", SEED)
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown initialisation was accepted")


def main():
    for system, width in WIDTHS.items():
        check(width)
        print(f"{system} (width {width}): pass")


if __name__ == "__main__":
    main()
