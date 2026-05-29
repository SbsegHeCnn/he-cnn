"""Pack the polynomial CNN's weights into CSV .bin slabs for OpenFHE.

Reads outputs/2_numpy_reference/weights.npz (the BN-folded, scale-folded
weights written by verify_numpy_reference.py — `init_from_baseline`
already baked the per-layer scale in, so no fresh BN/scale folding
happens here) and writes one CSV .bin per (conv layer, output-channel
iteration, kernel position) plus a per-layer bias slab and the FC pair.

Packing layout:
  block1 stage:  img=32, spatial=1024, C_out=32   ->  32768-slot slabs
  block2 stage:  img=16, spatial=256,  C_out=64   ->  16384-slot slabs
  block3 stage:  img=8,  spatial=64,   C_out=128  ->   8192-slot slabs

Notes on this network's structure:
  * No residual / SX / DX / altalena: this network has no skip
    connections, and channel doubling never coincides with a spatial
    halving.
  * `block1.conv1` is the "initial conv with C_in < C_out's channel
    slots" special case: the kernel slab is
    repeat(W[i, 0, ...], spatial) for the single real input channel and
    zeros for the other 31 channels — no cyclic permutation, no np.roll.
  * `block2.conv1` and `block3.conv1` are channel-doubling (C_out = 2*C_in).
    The cyclic-permutation loop runs C_out times; (j + c) % C_in wraps
    mod C_in. The input ciphertext is half-sparse; the C_out iterations
    fill it.
  * `A = gamma / sqrt(var + eps)` BN multiplications are not applied here
    — the saved W_* / b_* already include BN folding and the per-layer
    scale.

Run from project root:
    python scripts/3_packing/pack_weights.py            # export only
    python scripts/3_packing/pack_weights.py --verify   # export + verify
    python scripts/3_packing/pack_weights.py --only-verify
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np


NPZ_PATH = "outputs/2_numpy_reference/weights.npz"
OUT_DIR = "outputs/3_he_packed/weights"
CHEB_COEF_PATH = "outputs/3_he_packed/chebyshev_coefficients.bin"
VERIFY_TOL = 1e-7


# ----------------------------------------------------------------------------
# Mask construction.
# ----------------------------------------------------------------------------

def build_mask(starting_padding, ending_padding, window_length, max_length):
    mask = []
    for i in range(starting_padding):
        mask.append(0)
    while len(mask) < (max_length - ending_padding):
        for j in range(window_length):
            mask.append(1)
        mask.append(0)

    while len(mask) > max_length:
        mask.pop()
    while len(mask) < max_length:
        mask.append(0)

    for i in range(ending_padding):
        mask[max_length - i - 1] = 0

    return mask


def stage_bin_masks(img_width: int, n_channels: int) -> list[np.ndarray]:
    """9 spatial-edge masks for a 3x3 kernel on `img_width` x `img_width`,
    tiled across `n_channels` channel-stride blocks of length img_width**2.
    Order is k1..k9 = (row-major) top-left, top, top-right, left, center,
    right, bottom-left, bottom, bottom-right."""
    iw = img_width
    args = [
        (iw + 1,  0,      iw - 1, iw * iw),   # k1
        (iw,      0,      iw * iw, iw * iw),  # k2
        (iw,      0,      iw - 1, iw * iw),   # k3
        (1,       0,      iw - 1, iw * iw),   # k4
        (0,       0,      iw * iw, iw * iw),  # k5 (all-ones)
        (0,       1,      iw - 1, iw * iw),   # k6
        (1,       iw - 1, iw - 1, iw * iw),   # k7
        (0,       iw,     iw * iw, iw * iw),  # k8
        (0,       iw + 1, iw - 1, iw * iw),   # k9
    ]
    return [np.tile(np.array(build_mask(*a), dtype=np.float64), n_channels)
            for a in args]


# ----------------------------------------------------------------------------
# Slab builders. All return float64 vectors of length C_out * spatial.
# ----------------------------------------------------------------------------

def build_initial_slabs(W: np.ndarray, masks: list[np.ndarray], C_out: int,
                        spatial: int, C_in_real: int) -> list[np.ndarray]:
    """Initial-conv slab indexing chosen so the same `apply_conv_bn_32(-spatial)` cyclic
    accumulator in HEEngine works on these slabs as on `build_cyclic_slabs`
    output. Iteration c writes `W[(C_out - c) mod C_out, j_in, kr, kc]` for the
    real input channels; the trailing (C_out - C_in_real) channel-blocks remain
    zero-padded as before.

    Mapping iteration `c` -> output channel `m = (C_out - c) mod C_out` mirrors
    `build_cyclic_slabs`: iter c's contribution to output m lands at slot
    `m*spatial` after `(C_out - c)` cross-channel rotations by `-spatial`.
    iteration c=0 still writes output channel 0's weights at slot 0 (so
    the weight-spot-check `slab[0] == W[0,0,1,1]` holds), but iter c>=1
    now writes output channel `(C_out - c)` rather than `c`. No `np.roll` is
    needed because the slab only has data in the first channel-block (the input
    ciphertext is sparse to that region in block1.conv1)."""
    slabs = []
    for c in range(C_out):
        m = (C_out - c) % C_out
        for kr in range(3):
            for kc in range(3):
                k_idx = kr * 3 + kc
                pieces = []
                for j_in in range(C_in_real):
                    pieces.append(np.repeat(W[m, j_in, kr, kc], spatial))
                for _ in range(C_out - C_in_real):
                    pieces.append(np.zeros(spatial, dtype=np.float64))
                slab = np.concatenate(pieces) * masks[k_idx]
                slabs.append(slab)
    return slabs


def build_cyclic_slabs(W: np.ndarray, masks: list[np.ndarray], C_out: int,
                       C_in: int, spatial: int) -> list[np.ndarray]:
    """Cyclic-permutation accumulator. Same-channel
    and channel-doubling convs both go through here: iteration index `c`
    runs over C_out, kernel block `j` in [0, C_out) holds
    W[j, (j + c) % C_in]. The final np.roll(_, spatial * c) realigns the
    block for the cross-channel rotate-and-accumulate."""
    slabs = []
    for c in range(C_out):
        for kr in range(3):
            for kc in range(3):
                k_idx = kr * 3 + kc
                pieces = [np.repeat(W[j, (j + c) % C_in, kr, kc], spatial)
                          for j in range(C_out)]
                slab = np.concatenate(pieces) * masks[k_idx]
                slab = np.roll(slab, spatial * c)
                slabs.append(slab)
    return slabs


def build_bias_slab(b: np.ndarray, spatial: int) -> np.ndarray:
    return np.repeat(b.astype(np.float64), spatial)


# ----------------------------------------------------------------------------
# Layer specs.
# ----------------------------------------------------------------------------

LAYERS = [
    # name,           kind,      C_in, C_out, img, spatial, W_key,         b_key
    ("block1-conv1", "initial",  1,    32,    32,  1024,    "W_block1_0",  "b_block1_0"),
    ("block1-conv2", "cyclic",   32,   32,    32,  1024,    "W_block1_2",  "b_block1_2"),
    ("block2-conv1", "cyclic",   32,   64,    16,  256,     "W_block2_0",  "b_block2_0"),
    ("block2-conv2", "cyclic",   64,   64,    16,  256,     "W_block2_2",  "b_block2_2"),
    ("block3-conv1", "cyclic",   64,   128,   8,   64,      "W_block3_0",  "b_block3_0"),
]


def build_layer_slabs(spec, npz) -> tuple[list[np.ndarray], np.ndarray]:
    name, kind, C_in, C_out, img, spatial, W_key, b_key = spec
    W = npz[W_key].astype(np.float64)
    b = npz[b_key].astype(np.float64)
    masks = stage_bin_masks(img, C_out)
    if kind == "initial":
        weight_slabs = build_initial_slabs(W, masks, C_out, spatial,
                                           C_in_real=C_in)
    elif kind == "cyclic":
        weight_slabs = build_cyclic_slabs(W, masks, C_out, C_in, spatial)
    else:
        raise ValueError(f"unknown layer kind {kind!r}")
    bias_slab = build_bias_slab(b, spatial)
    return weight_slabs, bias_slab


# ----------------------------------------------------------------------------
# Path helpers.
# ----------------------------------------------------------------------------

def conv_slab_path(out_dir: str, name: str, c: int, k: int) -> str:
    return os.path.join(out_dir, f"{name}-ch{c}-k{k}.bin")


def bias_path(out_dir: str, name: str) -> str:
    return os.path.join(out_dir, f"{name}-bias.bin")


# ----------------------------------------------------------------------------
# Export.
# ----------------------------------------------------------------------------

def export(npz, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    print(f"exporting weight slabs to {out_dir}/")
    summary = {}
    total_files = 0
    total_bytes = 0
    for spec in LAYERS:
        name, kind, C_in, C_out, img, spatial, W_key, b_key = spec
        t0 = time.perf_counter()
        weight_slabs, bias_slab = build_layer_slabs(spec, npz)

        max_abs = 0.0
        n_files = 0
        n_bytes = 0
        for c in range(C_out):
            for k in range(1, 10):
                slab = weight_slabs[c * 9 + (k - 1)]
                path = conv_slab_path(out_dir, name, c, k)
                np.savetxt(path, slab, delimiter=',')
                n_files += 1
                n_bytes += os.path.getsize(path)
                m = float(np.max(np.abs(slab)))
                if m > max_abs:
                    max_abs = m

        bpath = bias_path(out_dir, name)
        np.savetxt(bpath, bias_slab, delimiter=',')
        n_files += 1
        n_bytes += os.path.getsize(bpath)
        m = float(np.max(np.abs(bias_slab)))
        if m > max_abs:
            max_abs = m

        dt = time.perf_counter() - t0
        summary[name] = dict(kind=kind, files=n_files, bytes=n_bytes,
                             max_abs=max_abs, seconds=dt,
                             slab_len=C_out * spatial)
        total_files += n_files
        total_bytes += n_bytes
        print(f"  {name:14s} ({kind:7s}): {n_files:>5d} files  "
              f"{n_bytes / 1024 / 1024:>7.1f} MiB  "
              f"slab_len={C_out * spatial:>5d}  "
              f"max|W|={max_abs:.4e}  ({dt:.1f}s)")

    # FC: on-disk layout is W.t().reshape(-1).
    W_cls = npz["W_classifier"].astype(np.float64)  # (2, 128)
    b_cls = npz["b_classifier"].astype(np.float64)  # (2,)
    fc_vec = W_cls.T.reshape(-1)
    fc_path = os.path.join(out_dir, "fc.bin")
    np.savetxt(fc_path, fc_vec, delimiter=',')
    fcb_path = os.path.join(out_dir, "fc-bias.bin")
    np.savetxt(fcb_path, b_cls, delimiter=',')
    fc_bytes = os.path.getsize(fc_path) + os.path.getsize(fcb_path)
    fc_max = float(np.max(np.abs(np.concatenate([fc_vec, b_cls]))))
    summary["fc"] = dict(kind="fc", files=2, bytes=fc_bytes, max_abs=fc_max,
                         seconds=0.0, slab_len=len(fc_vec))
    total_files += 2
    total_bytes += fc_bytes
    print(f"  {'fc':14s} ({'fc':7s}): {2:>5d} files  "
          f"{fc_bytes / 1024:>7.1f} KiB  slab_len={len(fc_vec):>5d}  "
          f"max|W|={fc_max:.4e}")

    print(f"total: {total_files} files, "
          f"{total_bytes / 1024 / 1024:.1f} MiB")
    summary["_total"] = dict(files=total_files, bytes=total_bytes)
    return summary


def export_cheb_coef(npz, path: str) -> None:
    """Write the Chebyshev series coefficients of the polynomial activation
    to a CSV `.bin` that the OpenFHE side loads via `load_csv_doubles`
    and passes to `EvalChebyshevSeries(ctxt, coef, -1, 1)`.

    Lives outside the per-layer weight slabs because it's not a per-channel
    slab and never needs encoding at a layer level — it's a one-off
    constant the HE side caches once at startup."""
    coef = npz["cheb_coef"].astype(np.float64)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savetxt(path, coef, delimiter=',')
    print(f"  {'cheb_coef':14s} ({'series':7s}): {1:>5d} files  "
          f"{os.path.getsize(path) / 1024:>7.1f} KiB  "
          f"len={coef.size}  max|c|={float(np.max(np.abs(coef))):.4e}")


# ----------------------------------------------------------------------------
# Verify.
# ----------------------------------------------------------------------------

def verify(npz, out_dir: str, tol: float) -> dict:
    """For each saved .bin, the on-disk vector must match its source-npz-
    derived construction within `tol`.

    Element-wise comparison is strictly stronger than a per-scalar
    "non-zero entry matches the source npz" check: every non-zero entry
    of `expected` is *built from* a specific W[j, c, kr, kc] via
    construction, so equality of the full vector implies the per-scalar
    correspondence. The expected vector also has zeros exactly where the
    bin-masks zero out wrap-around slots — verifying those forces the
    mask layout to be correct, which downstream HE evaluation relies on."""
    print(f"verifying every file under {out_dir}/ with tol={tol:.0e}")
    n_checked = 0
    worst = 0.0
    worst_file = None
    t_load = 0.0

    for spec in LAYERS:
        name, kind, C_in, C_out, img, spatial, W_key, b_key = spec
        weight_slabs, bias_slab = build_layer_slabs(spec, npz)
        expected_len = C_out * spatial

        layer_worst = 0.0
        for c in range(C_out):
            for k in range(1, 10):
                expected = weight_slabs[c * 9 + (k - 1)]
                path = conv_slab_path(out_dir, name, c, k)
                t0 = time.perf_counter()
                got = np.loadtxt(path, delimiter=',')
                t_load += time.perf_counter() - t0
                if got.shape != expected.shape:
                    raise AssertionError(
                        f"{path}: shape {got.shape} != expected {expected.shape}")
                if got.size != expected_len:
                    raise AssertionError(
                        f"{path}: length {got.size} != expected {expected_len}")
                err = float(np.max(np.abs(got - expected)))
                n_checked += 1
                if err > tol:
                    raise AssertionError(
                        f"{path}: max abs err {err:.3e} > tol {tol:.3e}")
                if err > layer_worst:
                    layer_worst = err

        bpath = bias_path(out_dir, name)
        t0 = time.perf_counter()
        b_got = np.loadtxt(bpath, delimiter=',')
        t_load += time.perf_counter() - t0
        if b_got.size != expected_len:
            raise AssertionError(
                f"{bpath}: length {b_got.size} != expected {expected_len}")
        err = float(np.max(np.abs(b_got - bias_slab)))
        n_checked += 1
        if err > tol:
            raise AssertionError(
                f"{bpath}: max abs err {err:.3e} > tol {tol:.3e}")
        if err > layer_worst:
            layer_worst = err

        print(f"  {name:14s}: {C_out * 9 + 1:>5d} files OK  "
              f"worst err {layer_worst:.3e}")
        if layer_worst > worst:
            worst, worst_file = layer_worst, name

    fc_path = os.path.join(out_dir, "fc.bin")
    fc_expected = npz["W_classifier"].astype(np.float64).T.reshape(-1)
    fc_got = np.loadtxt(fc_path, delimiter=',')
    if fc_got.size != fc_expected.size:
        raise AssertionError(
            f"{fc_path}: length {fc_got.size} != expected {fc_expected.size}")
    err_fc = float(np.max(np.abs(fc_got - fc_expected)))
    n_checked += 1
    if err_fc > tol:
        raise AssertionError(f"{fc_path}: err {err_fc:.3e} > tol {tol:.3e}")

    fcb_path = os.path.join(out_dir, "fc-bias.bin")
    fcb_expected = npz["b_classifier"].astype(np.float64)
    fcb_got = np.loadtxt(fcb_path, delimiter=',')
    err_fcb = float(np.max(np.abs(fcb_got - fcb_expected)))
    n_checked += 1
    if err_fcb > tol:
        raise AssertionError(f"{fcb_path}: err {err_fcb:.3e} > tol {tol:.3e}")
    fc_worst = max(err_fc, err_fcb)
    print(f"  {'fc':14s}: {2:>5d} files OK  worst err {fc_worst:.3e}")
    if fc_worst > worst:
        worst, worst_file = fc_worst, "fc"

    # Cross-check: a hand-picked non-zero scalar from one weight slab equals
    # the corresponding entry of the npz state dict.
    # Pick block1-conv1 ch0 k5 (center kernel position, output channel 0) —
    # by construction the first spatial=1024 slots hold W[0, 0, 1, 1] (the
    # one real input channel, kernel center). The .bin file is named
    # `block1-conv1-ch0-k5.bin` to make this spot-check easy to reproduce.
    sample = np.loadtxt(conv_slab_path(out_dir, "block1-conv1", 0, 5),
                        delimiter=',')
    nonzero = sample[sample != 0.0]
    expected_scalar = float(npz["W_block1_0"][0, 0, 1, 1])
    if nonzero.size == 0:
        raise AssertionError("block1-conv1 ch0 k5: no non-zero slots")
    spot_err = float(np.max(np.abs(nonzero - expected_scalar)))
    if spot_err > tol:
        raise AssertionError(
            f"block1-conv1 ch0 k5 spot-check: scalar {nonzero[0]:.6e} "
            f"vs W[0,0,1,1]={expected_scalar:.6e} (err {spot_err:.3e})")
    print(f"  spot-check W_block1_0[0,0,1,1]={expected_scalar:.6e}  "
          f"vs disk non-zero scalars: err {spot_err:.3e}")

    print(f"OK: {n_checked} files verified, worst err {worst:.3e} "
          f"in {worst_file!r}, load time {t_load:.1f}s")
    return dict(n_checked=n_checked, worst=worst, worst_file=worst_file,
                load_seconds=t_load)


# ----------------------------------------------------------------------------
# Entry point.
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=NPZ_PATH)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--cheb-coef-out", default=CHEB_COEF_PATH)
    ap.add_argument("--verify", action="store_true",
                    help="after exporting, verify every file against the npz")
    ap.add_argument("--only-verify", action="store_true",
                    help="skip export, just verify existing files")
    ap.add_argument("--tol", type=float, default=VERIFY_TOL)
    args = ap.parse_args()

    npz = np.load(args.npz)
    if not args.only_verify:
        t0 = time.perf_counter()
        export(npz, args.out)
        export_cheb_coef(npz, args.cheb_coef_out)
        print(f"export done in {time.perf_counter() - t0:.1f}s")
    if args.verify or args.only_verify:
        t0 = time.perf_counter()
        verify(npz, args.out, args.tol)
        print(f"verify done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
