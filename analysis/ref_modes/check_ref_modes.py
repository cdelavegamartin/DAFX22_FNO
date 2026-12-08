"""Check of --ref-modes in clip_test_1d.py: REF's initial weights stay as the reference.

For both string widths, with the 65 points of the string data:
- with the default bins, the models are bit-identical to build_models;
- with all bins, FGRU, FRNN and all REF parameters except the spectral weights are
  bit-identical, the spectral weights of the default bins are bit-identical, and only
  the new bins are new; REF runs and its output depends on a new bin;
- more bins than the padded grid has are refused.

Usage (CPU, seconds):
  uv run python analysis/ref_modes/check_ref_modes.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gradient_clipping"))

from clip_test_1d import REF_MODES, WIDTHS, build_models, with_ref_modes  # noqa: E402

SIZE = 65  # points of the string data
MAX_MODES = (SIZE + 2) // 2 + 1  # padding 2: 34 bins
SEED = 0


def check(width):
    reference = build_models(SIZE, SEED, width)

    same = build_models(SIZE, SEED, width)
    with_ref_modes(same["ref"], REF_MODES, SEED)
    for name, model in same.items():
        expected = reference[name].state_dict()
        for key, value in model.state_dict().items():
            assert torch.equal(value, expected[key]), (name, key)

    full = build_models(SIZE, SEED, width)
    with_ref_modes(full["ref"], MAX_MODES, SEED)
    for name, model in full.items():
        expected = reference[name].state_dict()
        for key, value in model.state_dict().items():
            if name == "ref" and key.endswith("weights1"):
                assert value.shape[2] == MAX_MODES, key
                assert torch.equal(value[:, :, :REF_MODES], expected[key]), key
                new = value[:, :, REF_MODES:]
                scale = 1 / width**2
                assert new.min() >= 0 and new.max() < scale, key  # as SpectralConv1d
            else:
                assert torch.equal(value, expected[key]), (name, key)
    ref = full["ref"]
    assert all(layer.modes1 == MAX_MODES for layer in ref.fourier_conv_layers)
    new_bins = [layer.weights1[:, :, REF_MODES:] for layer in ref.fourier_conv_layers]
    assert not any(torch.equal(a, b) for a in new_bins for b in new_bins if a is not b)

    x = torch.randn(2, SIZE, 2, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        before = ref(x, num_time_steps=2)
        ref.fourier_conv_layers[0].weights1[:, :, MAX_MODES - 1] += 1.0
        after = ref(x, num_time_steps=2)
    assert before.shape == (2, 2, SIZE, 2)
    assert not torch.allclose(before, after), "the last bin has no effect"

    try:
        with_ref_modes(build_models(SIZE, SEED, width)["ref"], MAX_MODES + 1, SEED)
    except ValueError:
        pass
    else:
        raise AssertionError("more bins than the padded grid were accepted")


def main():
    for system, width in WIDTHS.items():
        check(width)
        print(f"{system} (width {width}): pass")


if __name__ == "__main__":
    main()
