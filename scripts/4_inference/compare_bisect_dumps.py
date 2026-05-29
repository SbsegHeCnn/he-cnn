"""Compare 3d bisect dumps against the natural-forward numpy reference to
localize the first op that diverges.

The 3d bisect saves intermediate decrypts to
`outputs/4_he_bisect/img0000_3d_*.bin` (one value per line). This
script computes the corresponding numpy forward intermediate (using the
SAME natural 32x32 path as generate_blocks_23_reference.py) and prints
worst |dec - ref| for each, so we can find the first op where HE diverges.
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
BISECT_DIR = "outputs/4_he_bisect"
IMG_IDX = 0


def load_bisect(name: str) -> np.ndarray:
    path = os.path.join(BISECT_DIR, f"img{IMG_IDX:04d}_3d_{name}.bin")
    return np.loadtxt(path)


def pack_dense(t: np.ndarray, ctxt_slots: int) -> np.ndarray:
    out = np.zeros(ctxt_slots, dtype=np.float64)
    out[:t.size] = t.reshape(-1)
    return out


def main() -> int:
    npz = np.load(NPZ_PATH)
    W_b1_0 = npz["W_block1_0"].astype(np.float64)
    b_b1_0 = npz["b_block1_0"].astype(np.float64)
    W_b1_2 = npz["W_block1_2"].astype(np.float64)
    b_b1_2 = npz["b_block1_2"].astype(np.float64)
    W_b2_0 = npz["W_block2_0"].astype(np.float64)
    b_b2_0 = npz["b_block2_0"].astype(np.float64)
    W_b2_2 = npz["W_block2_2"].astype(np.float64)
    b_b2_2 = npz["b_block2_2"].astype(np.float64)
    coef   = npz["cheb_coef"].astype(np.float64)

    # Natural forward.
    img = np.load(os.path.join(PACKED_INPUTS_DIR, f"img{IMG_IDX:04d}.npy"))
    x_in = img[:1024].reshape(1, 32, 32).astype(np.float64)

    # block 1
    x = conv2d(x_in, W_b1_0, b_b1_0)     # b1_conv1 (32, 32, 32)
    nat_b1_conv1 = x.copy()
    x = clenshaw_chebyshev(x, coef)       # b1_act1
    nat_b1_act1 = x.copy()
    x = conv2d(x, W_b1_2, b_b1_2)         # b1_conv2
    nat_b1_conv2 = x.copy()
    x = clenshaw_chebyshev(x, coef)       # b1_act2 (32, 32, 32)
    nat_b1_act2 = x.copy()

    # block 1 pool: AvgPool stride 2 -> (32, 16, 16). Dense first 8192 slots
    # of a 16384-slot ctxt.
    x = avg_pool2x2(x)
    nat_b12_pool = x.copy()

    # block 2: conv1 takes (32, 16, 16) -> (64, 16, 16), conv2 same shape.
    x = conv2d(x, W_b2_0, b_b2_0)         # b2_conv1
    nat_b2_conv1 = x.copy()
    x = clenshaw_chebyshev(x, coef)       # b2_act1
    nat_b2_act1 = x.copy()
    x = conv2d(x, W_b2_2, b_b2_2)         # b2_conv2
    nat_b2_conv2 = x.copy()
    x = clenshaw_chebyshev(x, coef)       # b2_act2
    nat_b2_act2 = x.copy()

    # Pack each intermediate to its ctxt layout. block1 (32 ch * 32x32 = 32768)
    # is dense; block1_pool (32 ch * 16x16 = 8192 used in 16384) is half-sparse;
    # block2 (64 ch * 16x16 = 16384) is dense.
    packs = {
        "b1_conv1": (pack_dense(nat_b1_conv1, 32768), 32768),
        "b1_act1":  (pack_dense(nat_b1_act1,  32768), 32768),
        "b1_conv2": (pack_dense(nat_b1_conv2, 32768), 32768),
        "b1_act2":  (pack_dense(nat_b1_act2,  32768), 32768),
        "b12_pool": (pack_dense(nat_b12_pool, 16384), 8192),   # only first 8192 used
        "b2_conv1": (pack_dense(nat_b2_conv1, 16384), 16384),
        "b2_act1":  (pack_dense(nat_b2_act1,  16384), 16384),
        "b2_conv2": (pack_dense(nat_b2_conv2, 16384), 16384),
        "b2_act2":  (pack_dense(nat_b2_act2,  16384), 16384),
    }

    print(f"{'step':12s}  {'worst |dec-ref|':>18s}  {'rel|.|/|ref|':>14s}  "
          f"{'ref max |.|':>12s}")
    for name, (ref_packed, lim) in packs.items():
        try:
            dec = load_bisect(name)
        except OSError as e:
            print(f"{name:12s}  (no bisect dump: {e})")
            continue
        worst = 0.0
        argw = -1
        sum_abs_ref = 0.0
        for i in range(min(lim, dec.size, ref_packed.size)):
            d = abs(dec[i] - ref_packed[i])
            if d > worst:
                worst = d
                argw = i
            sum_abs_ref += abs(ref_packed[i])
        ref_max = float(np.max(np.abs(ref_packed[:lim])))
        rel = worst / max(ref_max, 1e-12)
        print(f"{name:12s}  {worst:18.4e}  {rel:14.4e}  {ref_max:12.4e}"
              f"  argmax_slot={argw}")
        if worst > 1e-2:
            # Drill down on the bad slot — what value, channel, position?
            spatial = 1024 if name.startswith("b1") else 256
            if name == "b12_pool":
                spatial = 256
            ch = argw // spatial
            pos = argw % spatial
            iw = 32 if name.startswith("b1") else 16
            row = pos // iw
            col = pos % iw
            print(f"            -> ch={ch} row={row} col={col} "
                  f"dec={dec[argw]:.4e} ref={ref_packed[argw]:.4e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
