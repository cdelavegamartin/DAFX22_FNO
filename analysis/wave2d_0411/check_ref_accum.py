"""Check that REF micro-batches of 200 give the gradient of one batch of 400.

Run on the 80 GB GPU (the full batch of width-16 REF needs 41.5 GiB), in the
9e7d792 checkout: python check_ref_accum.py
"""
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from dafx22_fno.modules.fno_ref import FNO_Markov_2d

torch.manual_seed(0)
dev = "cuda"
x = torch.randn(400, 40, 40, 3, device=dev)
y = torch.randn(400, 33, 40, 40, 3, device=dev)
model = FNO_Markov_2d(in_channels=3, out_channels=3, spatial_size_x=40, spatial_size_y=40,
                      depth=3, width=16).to(dev)
params = list(model.parameters())


def full():
    model.zero_grad(set_to_none=True)
    loss = torch.log10(torch.nn.functional.mse_loss(model(x, num_time_steps=33), y))
    loss.backward()
    return loss.detach(), [p.grad.clone() for p in params]


def accumulated(micro):  # same code as the patch of train_2d_wave.py
    model.zero_grad(set_to_none=True)
    sse_ref = 0.0
    for mi, mo in zip(x.split(micro), y.split(micro)):
        sse = torch.sum((model(mi, num_time_steps=33) - mo) ** 2)
        (sse / y.numel()).backward()
        sse_ref = sse_ref + sse.detach()
    mse_ref = sse_ref / y.numel()
    for p in params:
        if p.grad is not None:
            p.grad /= np.log(10) * mse_ref
    return torch.log10(mse_ref), [p.grad.clone() for p in params]


loss_a, g_a = full()
torch.cuda.reset_peak_memory_stats()
loss_b, g_b = accumulated(200)
peak = torch.cuda.max_memory_allocated() / 2**30
norm_a = torch.sqrt(sum((g ** 2).sum() for g in g_a))
diff = torch.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(g_a, g_b)))
print(f"loss full {loss_a.item():.8f} accumulated {loss_b.item():.8f}")
print(f"gradient norm {norm_a.item():.6e}, relative difference {(diff / norm_a).item():.2e}")
print(f"peak allocated with micro-batch 200: {peak:.1f} GiB")
print("PASS" if (diff / norm_a).item() < 1e-4 else "FAIL")
