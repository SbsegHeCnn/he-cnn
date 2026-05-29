"""Generate the reference vectors for block2_out and block3_out — used by
the gate_blocks_23_part{1,2} gates.

References are the natural 32x32 forward (HE pipeline lives on the
32x32-padded input world) packed at the ciphertext slot count of each
block:

  * block2_out (channels=64, img=16): used 16384, ctxt 16384 — dense
  * block3_out (channels=128, img=8): used 8192, ctxt 8192 — dense

Run from project root:
    python scripts/3_packing/generate_blocks_23_reference.py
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
BLOCK2_OUT_DIR = "outputs/3_he_packed/inputs/block2_out"
BLOCK3_OUT_DIR = "outputs/3_he_packed/inputs/block3_out"
N_IMAGES = 10
USED_SLOTS_INPUT = 1024            # one 32x32 channel
N_SLOTS_INPUT    = 32768           # 32 ch * 32x32 (block1 ctxt slot count)

BLOCK2_CTXT_SLOTS = 16384
BLOCK2_USED_SLOTS = 64 * 16 * 16   # 16384
BLOCK3_CTXT_SLOTS = 8192
BLOCK3_USED_SLOTS = 128 * 8 * 8    # 8192


def natural_forward_through_block3(img_packed: np.ndarray, weights: dict):
    """Run the natural 32x32 forward up through end-of-block-3. Returns a
    tuple of (block2_out_tensor, block3_out_tensor); each is the
    channel-major NumPy ndarray at that stage. The caller flattens into
    the appropriate ctxt slot count."""
    if img_packed.shape != (N_SLOTS_INPUT,):
        raise ValueError(f"expected shape ({N_SLOTS_INPUT},), got {img_packed.shape}")
    x = img_packed[:USED_SLOTS_INPUT].reshape(1, 32, 32).astype(np.float64)
    if np.max(np.abs(img_packed[USED_SLOTS_INPUT:])) != 0.0:
        raise AssertionError("packed input has data outside first 1024 slots")
    coef = weights["cheb_coef"]

    # block 1
    x = conv2d(x, weights["W_block1_0"], weights["b_block1_0"])
    x = clenshaw_chebyshev(x, coef)
    x = conv2d(x, weights["W_block1_2"], weights["b_block1_2"])
    x = clenshaw_chebyshev(x, coef)
    x = avg_pool2x2(x)                          # (32, 16, 16)

    # block 2
    x = conv2d(x, weights["W_block2_0"], weights["b_block2_0"])
    x = clenshaw_chebyshev(x, coef)
    x = conv2d(x, weights["W_block2_2"], weights["b_block2_2"])
    x = clenshaw_chebyshev(x, coef)
    if x.shape != (64, 16, 16):
        raise AssertionError(f"unexpected block2_out shape {x.shape}")
    block2_out = x.copy()

    # block 2 pool → block 3 input
    x = avg_pool2x2(x)                          # (64, 8, 8)

    # block 3
    x = conv2d(x, weights["W_block3_0"], weights["b_block3_0"])
    x = clenshaw_chebyshev(x, coef)
    if x.shape != (128, 8, 8):
        raise AssertionError(f"unexpected block3_out shape {x.shape}")
    block3_out = x.copy()

    return block2_out, block3_out


def pack_block2(t: np.ndarray) -> np.ndarray:
    out = np.zeros(BLOCK2_CTXT_SLOTS, dtype=np.float64)
    out[:BLOCK2_USED_SLOTS] = t.reshape(-1)
    return out


def pack_block3(t: np.ndarray) -> np.ndarray:
    # 128 channels x 8x8 = 8192 used slots — dense.
    out = np.zeros(BLOCK3_CTXT_SLOTS, dtype=np.float64)
    out[:BLOCK3_USED_SLOTS] = t.reshape(-1)
    return out


def main() -> int:
    npz = np.load(NPZ_PATH)
    weights = {
        "W_block1_0": npz["W_block1_0"].astype(np.float64),
        "b_block1_0": npz["b_block1_0"].astype(np.float64),
        "W_block1_2": npz["W_block1_2"].astype(np.float64),
        "b_block1_2": npz["b_block1_2"].astype(np.float64),
        "W_block2_0": npz["W_block2_0"].astype(np.float64),
        "b_block2_0": npz["b_block2_0"].astype(np.float64),
        "W_block2_2": npz["W_block2_2"].astype(np.float64),
        "b_block2_2": npz["b_block2_2"].astype(np.float64),
        "W_block3_0": npz["W_block3_0"].astype(np.float64),
        "b_block3_0": npz["b_block3_0"].astype(np.float64),
        "cheb_coef":  npz["cheb_coef"].astype(np.float64),
    }
    os.makedirs(BLOCK2_OUT_DIR, exist_ok=True)
    os.makedirs(BLOCK3_OUT_DIR, exist_ok=True)

    print(f"regenerating {N_IMAGES} reference vectors for "
          f"block2_out / block3_out")
    max_abs = {"block2": 0.0, "block3": 0.0}
    for i in range(N_IMAGES):
        in_path  = os.path.join(PACKED_INPUTS_DIR, f"img{i:04d}.npy")
        img = np.load(in_path)
        b2, b3 = natural_forward_through_block3(img, weights)
        b2_packed = pack_block2(b2)
        b3_packed = pack_block3(b3)

        np.save(os.path.join(BLOCK2_OUT_DIR, f"img{i:04d}.npy"), b2_packed)
        np.save(os.path.join(BLOCK3_OUT_DIR, f"img{i:04d}.npy"), b3_packed)

        m2 = float(np.max(np.abs(b2_packed[:BLOCK2_USED_SLOTS])))
        m3 = float(np.max(np.abs(b3_packed[:BLOCK3_USED_SLOTS])))
        max_abs["block2"] = max(max_abs["block2"], m2)
        max_abs["block3"] = max(max_abs["block3"], m3)
        print(f"  img{i:04d}: "
              f"block2 max={m2:.6f}  "
              f"block3 max={m3:.6f}")

    print(f"done. overall max abs over used slots:")
    for k, v in max_abs.items():
        print(f"  {k:6s}: {v:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
