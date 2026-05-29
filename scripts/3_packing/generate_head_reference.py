"""Generate gap_out + logits_ref vectors (head reference) for the 10
packed inputs used by the gate_head debug-binary command.

Same natural 32x32 forward as generate_blocks_23_reference.py — the HE
pipeline lives on the 32x32-padded input world, so the reference must
too.

Two outputs per image:

  * gap_out/img{i:04d}.npy — shape (8192,). Channel scalars at slots
    [0..128) (channel c at slot c), zeros elsewhere. Matches what
    HEEngine::gap(b3_act, 64, 128) produces: rotsum + 1/64 mask +
    channel compaction.

  * logits_ref/img{i:04d}.npy — shape (2,). [logit[0], logit[1]] after
    the FC + bias. argmax over this is the predicted class.

Run from project root:
    python scripts/3_packing/generate_head_reference.py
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
    adaptive_avg_pool1,
    linear,
)


NPZ_PATH = "outputs/2_numpy_reference/weights.npz"
PACKED_INPUTS_DIR = "outputs/3_he_packed/inputs"
GAP_OUT_DIR    = "outputs/3_he_packed/inputs/gap_out"
LOGITS_REF_DIR = "outputs/3_he_packed/inputs/logits_ref"
N_IMAGES = 10
USED_SLOTS_INPUT = 1024            # one 32x32 channel
N_SLOTS_INPUT    = 32768           # 32 ch * 32x32 (block1 ctxt slot count)

GAP_CTXT_SLOTS = 8192
GAP_CHANNELS   = 128


def natural_forward_logits_and_gap(img_packed: np.ndarray, weights: dict):
    """Run the natural 32x32 forward end-to-end. Returns (gap_out_vec, logits)
    where gap_out_vec has shape (GAP_CTXT_SLOTS,) with channel c at slot c
    for c in [0..128), and logits has shape (2,)."""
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
    x = avg_pool2x2(x)

    # block 2
    x = conv2d(x, weights["W_block2_0"], weights["b_block2_0"])
    x = clenshaw_chebyshev(x, coef)
    x = conv2d(x, weights["W_block2_2"], weights["b_block2_2"])
    x = clenshaw_chebyshev(x, coef)
    x = avg_pool2x2(x)

    # block 3
    x = conv2d(x, weights["W_block3_0"], weights["b_block3_0"])
    x = clenshaw_chebyshev(x, coef)
    if x.shape != (128, 8, 8):
        raise AssertionError(f"unexpected block3_out shape {x.shape}")

    # head
    gap_vec = adaptive_avg_pool1(x)        # (128,)
    logits  = linear(gap_vec,
                     weights["W_classifier"],
                     weights["b_classifier"])  # (2,)

    # Pack gap_vec into the ctxt slot layout: channel c at slot c, zeros
    # elsewhere (matches HEEngine::gap output post-compaction).
    gap_packed = np.zeros(GAP_CTXT_SLOTS, dtype=np.float64)
    gap_packed[:GAP_CHANNELS] = gap_vec
    return gap_packed, logits.astype(np.float64)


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
        "W_classifier": npz["W_classifier"].astype(np.float64),
        "b_classifier": npz["b_classifier"].astype(np.float64),
        "cheb_coef":  npz["cheb_coef"].astype(np.float64),
    }
    os.makedirs(GAP_OUT_DIR,    exist_ok=True)
    os.makedirs(LOGITS_REF_DIR, exist_ok=True)

    print(f"regenerating {N_IMAGES} reference vectors for gap_out / logits_ref")
    gap_max = 0.0
    logit_max = 0.0
    for i in range(N_IMAGES):
        in_path = os.path.join(PACKED_INPUTS_DIR, f"img{i:04d}.npy")
        img = np.load(in_path)
        gap_packed, logits = natural_forward_logits_and_gap(img, weights)

        np.save(os.path.join(GAP_OUT_DIR,    f"img{i:04d}.npy"), gap_packed)
        np.save(os.path.join(LOGITS_REF_DIR, f"img{i:04d}.npy"), logits)

        mg = float(np.max(np.abs(gap_packed[:GAP_CHANNELS])))
        ml = float(np.max(np.abs(logits)))
        gap_max = max(gap_max, mg)
        logit_max = max(logit_max, ml)
        pred = int(np.argmax(logits))
        print(f"  img{i:04d}: "
              f"gap max={mg:.6f}  "
              f"logits=[{logits[0]:+.4f}, {logits[1]:+.4f}]  "
              f"pred={pred}  "
              f"|Δlogits|={abs(logits[1] - logits[0]):.4f}")

    print(f"done. overall max abs: gap={gap_max:.6f}  logits={logit_max:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
