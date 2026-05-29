"""Generate the block-1-pool reference vectors for the gate_block1_pool gate.

Reference is the natural 32x32 forward + AvgPool: the HE pipeline runs
on the 32x32-padded input, so the reference must too. The post-pool
tensor has shape (32, 16, 16); flatten into the first 8192 slots of a
16384-zero vector (the half-sparse block-2 input layout).

Run from project root:
    python scripts/3_packing/generate_pool_reference.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from he_cnn.numpy_ref.forward import (
    conv2d,
    clenshaw_chebyshev,
    avg_pool2x2,
)


NPZ_PATH = "outputs/2_numpy_reference/weights.npz"
PACKED_INPUTS_DIR = "outputs/3_he_packed/inputs"
BLOCK1_POOL_OUT_DIR = "outputs/3_he_packed/inputs/block1_pool_out"
N_IMAGES = 10
USED_SLOTS_INPUT = 1024            # one 32x32 channel
N_SLOTS_INPUT = 32768              # 32 ch * 32x32, block1 ctxt
USED_SLOTS_OUT = 32 * 16 * 16      # 8192 — 32 ch * 16x16
N_SLOTS_OUT = 16384                # block1_pool ctxt size (half-sparse)


def block1_pool_natural_forward(img_packed: np.ndarray, weights: dict) -> np.ndarray:
    """conv1 -> act -> conv2 -> act -> avgpool2x2 on the natural 32x32 input.
    Returns a length-N_SLOTS_OUT (16384) vector with the (32, 16, 16) pool
    tensor flattened into the first 8192 slots, zeros after.
    """
    if img_packed.shape != (N_SLOTS_INPUT,):
        raise ValueError(f"expected shape ({N_SLOTS_INPUT},), got {img_packed.shape}")
    x = img_packed[:USED_SLOTS_INPUT].reshape(1, 32, 32).astype(np.float64)
    if np.max(np.abs(img_packed[USED_SLOTS_INPUT:])) != 0.0:
        raise AssertionError("packed input has data outside first 1024 slots")
    coef = weights["cheb_coef"]
    x = conv2d(x, weights["W_block1_0"], weights["b_block1_0"])
    x = clenshaw_chebyshev(x, coef)
    x = conv2d(x, weights["W_block1_2"], weights["b_block1_2"])
    x = clenshaw_chebyshev(x, coef)
    x = avg_pool2x2(x)                            # (32, 16, 16)
    if x.shape != (32, 16, 16):
        raise AssertionError(f"unexpected pool shape {x.shape}")
    out = np.zeros(N_SLOTS_OUT, dtype=np.float64)
    out[:USED_SLOTS_OUT] = x.reshape(-1)
    return out


def main() -> int:
    npz = np.load(NPZ_PATH)
    weights = {
        "W_block1_0": npz["W_block1_0"].astype(np.float64),
        "b_block1_0": npz["b_block1_0"].astype(np.float64),
        "W_block1_2": npz["W_block1_2"].astype(np.float64),
        "b_block1_2": npz["b_block1_2"].astype(np.float64),
        "cheb_coef":  npz["cheb_coef"].astype(np.float64),
    }
    os.makedirs(BLOCK1_POOL_OUT_DIR, exist_ok=True)
    print(f"regenerating {N_IMAGES} reference vectors -> {BLOCK1_POOL_OUT_DIR}/")
    max_abs_overall = 0.0
    for i in range(N_IMAGES):
        in_path  = os.path.join(PACKED_INPUTS_DIR, f"img{i:04d}.npy")
        out_path = os.path.join(BLOCK1_POOL_OUT_DIR, f"img{i:04d}.npy")
        img = np.load(in_path)
        ref = block1_pool_natural_forward(img, weights)
        np.save(out_path, ref)
        m = float(np.max(np.abs(ref[:USED_SLOTS_OUT])))
        if m > max_abs_overall:
            max_abs_overall = m
        print(f"  img{i:04d}: max abs (used slots) = {m:.6f}  -> {out_path}")
    print(f"done. overall max abs (used slots) = {max_abs_overall:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
