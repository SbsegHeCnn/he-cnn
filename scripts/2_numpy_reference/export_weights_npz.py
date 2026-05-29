"""Minimal NPZ export from cnn_polynomial_chosen.pt.

Reads polynomial degree from the in-checkpoint `.coef` tensor length, so
the produced .npz is self-contained (no metrics-json dependency). Scales
are written as zeros (already folded into the weights).
"""
from __future__ import annotations
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from he_cnn.models.poly_activation import chebyshev_relu_series

CKPT = "checkpoints/cnn_polynomial_chosen.pt"
OUT  = "outputs/2_numpy_reference/weights.npz"

CONV_KEY_MAP = [
    ("block1.0", "block1_0"),
    ("block1.2", "block1_2"),
    ("block2.0", "block2_0"),
    ("block2.2", "block2_2"),
    ("block3.0", "block3_0"),
]

def main():
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    degree = sd["block1.1.coef"].shape[0] - 1
    print(f"degree = {degree}")
    arrays = {}
    for sd_prefix, npz_suffix in CONV_KEY_MAP:
        arrays[f"W_{npz_suffix}"] = sd[f"{sd_prefix}.weight"].numpy().astype(np.float64)
        arrays[f"b_{npz_suffix}"] = sd[f"{sd_prefix}.bias"].numpy().astype(np.float64)
    arrays["W_classifier"] = sd["classifier.weight"].numpy().astype(np.float64)
    arrays["b_classifier"] = sd["classifier.bias"].numpy().astype(np.float64)
    arrays["cheb_coef"] = chebyshev_relu_series(B=1.0, degree=degree).astype(np.float64)
    arrays["scales"] = np.zeros(5, dtype=np.float64)
    arrays["degree"] = np.array(degree, dtype=np.int64)
    arrays["B"] = np.array(1.0, dtype=np.float64)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, **arrays)
    print(f"wrote {OUT}")
    for k, v in arrays.items():
        print(f"  {k:18s} shape={tuple(v.shape)}")

if __name__ == "__main__":
    main()
