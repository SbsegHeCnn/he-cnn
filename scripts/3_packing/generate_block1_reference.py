"""Generate the block-1 reference vectors for the gate_block1 debug gate.

For each of the 10 packed inputs, run conv -> cheb -> conv -> cheb in
float64 NumPy on the (1, 32, 32) zero-padded input and save the
(32, 32, 32) output tensor channel-major flattened into 32768 slots.

Run from project root:
    python scripts/3_packing/generate_block1_reference.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from he_cnn.numpy_ref.forward import conv2d, clenshaw_chebyshev


NPZ_PATH = "outputs/2_numpy_reference/weights.npz"
PACKED_INPUTS_DIR = "outputs/3_he_packed/inputs"
BLOCK1_OUT_DIR = "outputs/3_he_packed/inputs/block1_out"
N_IMAGES = 10
USED_SLOTS_INPUT = 1024     # one 32x32 channel
N_SLOTS = 32768             # 32 channels x 32x32


def block1_natural_forward(img_packed: np.ndarray, weights: dict) -> np.ndarray:
    """Run conv1 -> act -> conv2 -> act on the *full* zero-padded 32x32 input.
    Returns the 32768-element flat vector (channel-major)."""
    if img_packed.shape != (N_SLOTS,):
        raise ValueError(f"expected shape ({N_SLOTS},), got {img_packed.shape}")
    x = img_packed[:USED_SLOTS_INPUT].reshape(1, 32, 32).astype(np.float64)
    if np.max(np.abs(img_packed[USED_SLOTS_INPUT:])) != 0.0:
        raise AssertionError("packed input has data outside first 1024 slots")
    coef = weights["cheb_coef"]
    x = conv2d(x, weights["W_block1_0"], weights["b_block1_0"])
    x = clenshaw_chebyshev(x, coef)
    x = conv2d(x, weights["W_block1_2"], weights["b_block1_2"])
    x = clenshaw_chebyshev(x, coef)
    return x.reshape(-1)


def main() -> int:
    npz = np.load(NPZ_PATH)
    weights = {
        "W_block1_0": npz["W_block1_0"].astype(np.float64),
        "b_block1_0": npz["b_block1_0"].astype(np.float64),
        "W_block1_2": npz["W_block1_2"].astype(np.float64),
        "b_block1_2": npz["b_block1_2"].astype(np.float64),
        "cheb_coef":  npz["cheb_coef"].astype(np.float64),
    }
    os.makedirs(BLOCK1_OUT_DIR, exist_ok=True)
    print(f"regenerating {N_IMAGES} reference vectors -> {BLOCK1_OUT_DIR}/")
    max_abs_overall = 0.0
    for i in range(N_IMAGES):
        in_path  = os.path.join(PACKED_INPUTS_DIR, f"img{i:04d}.npy")
        out_path = os.path.join(BLOCK1_OUT_DIR,    f"img{i:04d}.npy")
        img = np.load(in_path)
        ref = block1_natural_forward(img, weights)
        np.save(out_path, ref)
        m = float(np.max(np.abs(ref)))
        if m > max_abs_overall:
            max_abs_overall = m
        print(f"  img{i:04d}: max abs = {m:.4f}  -> {out_path}")
    print(f"done. overall max abs = {max_abs_overall:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
