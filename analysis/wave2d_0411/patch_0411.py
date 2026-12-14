"""Patch 9e7d792:train_2d_wave.py for one 40 GB GPU. Run once, in the 9e7d792 checkout.

1. np.int -> int (NumPy 1.24+) and text.usetex off (no LaTeX on the nodes).
2. REF trains in micro-batches of REF_MICRO_BATCH (environment variable; default:
   the full batch). The gradient is exact: each micro-batch adds the gradient of its
   squared error / N (N = elements of the full batch), then the REF gradients are
   multiplied by 1 / (ln 10 * MSE of the full batch), which is d log10(MSE) / d MSE.
   The joint clip then acts on the gradient of the full batch, as in the original.
"""
from pathlib import Path

path = Path("train_2d_wave.py")
src = path.read_text()
edits = [
    ("np.int(np.ceil(", "int(np.ceil("),
    ('"text.usetex": True', '"text.usetex": False'),
    ("import sys\n", "import sys\nimport os\n"),
    ("batch_size = 400\n",
     "batch_size = 400\n"
     "ref_micro_batch = int(os.environ.get('REF_MICRO_BATCH', batch_size))\n"
     "print(f'REF micro-batch: {ref_micro_batch}')\n"),
    ("    pred_ref = model_ref(model_input, num_time_steps = training_output.shape[1])\n"
     "    loss_ref = torch.log10(torch.nn.functional.mse_loss(pred_ref, output))\n"
     "    loss_ref.backward()\n"
     "    del pred_ref\n",
     "    sse_ref = 0.0\n"
     "    for mi, mo in zip(model_input.split(ref_micro_batch), output.split(ref_micro_batch)):\n"
     "      pred_ref = model_ref(mi, num_time_steps = training_output.shape[1])\n"
     "      sse = torch.sum((pred_ref - mo) ** 2)\n"
     "      (sse / output.numel()).backward()\n"
     "      sse_ref = sse_ref + sse.detach()\n"
     "      del pred_ref, sse\n"
     "    mse_ref = sse_ref / output.numel()\n"
     "    for p in model_ref.parameters():\n"
     "      if p.grad is not None:\n"
     "        p.grad /= np.log(10) * mse_ref\n"
     "    loss_ref = torch.log10(mse_ref)\n"),
]
for old, new in edits:
    assert src.count(old) == 1, f"expected exactly one match for: {old[:60]!r}"
    src = src.replace(old, new)
path.write_text(src)
print("patched train_2d_wave.py")
