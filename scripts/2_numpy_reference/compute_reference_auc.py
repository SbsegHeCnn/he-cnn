"""Compute the full-test-set NumPy reference AUC.

Runs the natural 32x32 forward (he_cnn.numpy_ref.forward.forward) over
every PneumoniaMNIST test image, packs each into the 32768-slot input
ctxt layout, and writes:

  * outputs/3_he_packed/inputs_full/img{i:04d}.npy   — packed input
    (32768 slots; the first 1024 hold one 32x32 padded channel, rest 0).
  * outputs/3_he_packed/inputs/full_logits.npy       — per-image NumPy
    logits, shape (N, 2).
  * outputs/3_he_packed/inputs/full_labels.npy       — labels (N,).
  * outputs/3_he_packed/inputs/auc_ref.txt           — one float:
    `sklearn.metrics.roc_auc_score(labels, logit[1] - logit[0])`. This
    is the polynomial-CNN plaintext baseline that encrypted inference
    is gated against.

Run from project root (Python only; no OpenFHE):
    python scripts/2_numpy_reference/compute_reference_auc.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from he_cnn.numpy_ref.forward import forward, load_weights
from he_cnn.data import get_dataloaders


NPZ_PATH = "outputs/2_numpy_reference/weights.npz"
PACKED_FULL_DIR = "outputs/3_he_packed/inputs_full"
FULL_LOGITS_PATH = "outputs/3_he_packed/inputs/full_logits.npy"
FULL_LABELS_PATH = "outputs/3_he_packed/inputs/full_labels.npy"
AUC_REF_PATH     = "outputs/3_he_packed/inputs/auc_ref.txt"

USED_SLOTS_INPUT = 1024
N_SLOTS_INPUT    = 32768


def pack_28_to_32_padded(img: np.ndarray) -> np.ndarray:
    """Top-left zero-pad an image into 32x32 (already-padded 32x32 input is
    accepted unchanged), flatten to 1024 slots, then zero-extend to the
    32768-slot block-1 ctxt layout.

    Matches `scripts/3_packing/pack_weights.py` / `scripts/3_packing/generate_block1_reference.py`
    packing: the 1 real input channel lives in slots [0..1024); the 31
    zero-padded "input channels" of the initial conv occupy slots
    [1024..32768) and are exactly zero.

    Accepts either a 28x28 image (the historical form, pre-pad transform)
    or a 32x32 image (the form the new `Pad((0,0,4,4), fill=0)` transform
    produces). With fill=0.0 after Normalize, both produce identical
    packed vectors — see he_cnn/data.py.
    """
    if img.ndim == 3 and img.shape[0] == 1:
        img = img[0]
    if img.shape == (28, 28):
        padded = np.zeros((32, 32), dtype=np.float64)
        padded[:28, :28] = img
    elif img.shape == (32, 32):
        padded = img.astype(np.float64, copy=False)
    else:
        raise ValueError(f"expected (28,28) or (32,32); got {img.shape}")
    packed = np.zeros(N_SLOTS_INPUT, dtype=np.float64)
    packed[:USED_SLOTS_INPUT] = padded.reshape(-1)
    return packed


def _try_import_auc():
    try:
        from sklearn.metrics import roc_auc_score
        return roc_auc_score
    except Exception:
        return None


def compute_auc_trapezoidal(scores: np.ndarray, labels: np.ndarray) -> float:
    """Trapezoidal AUC fallback for environments without sklearn.

    Identical numerics to sklearn.metrics.roc_auc_score for binary inputs
    when there are no ties (with ties, the average-rank convention is
    matched; see `_binary_clf_curve` in sklearn). Implementation: sort by
    score descending, sweep through, accumulate TPR/FPR steps, integrate.
    """
    order = np.argsort(-scores, kind="stable")
    y = labels[order].astype(np.float64)
    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC undefined: one class is empty")
    # cumulative TPR/FPR
    tps = np.cumsum(y)
    fps = np.cumsum(1.0 - y)
    tpr = tps / n_pos
    fpr = fps / n_neg
    # prepend (0,0)
    tpr = np.concatenate([[0.0], tpr])
    fpr = np.concatenate([[0.0], fpr])
    return float(np.trapz(tpr, fpr))


def main() -> int:
    weights = load_weights(NPZ_PATH)
    _, _, test_loader, _ = get_dataloaders(
        "pneumoniamnist", batch_size=1, num_workers=0, augment=False)

    os.makedirs(PACKED_FULL_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(FULL_LOGITS_PATH), exist_ok=True)

    n = 0
    logits_all = []
    labels_all = []
    for x, y in test_loader:
        # x: (1, 1, 32, 32) torch tensor — normalize then Pad((0,0,4,4),
        # fill=0) per he_cnn/data.py. The fill=0 in network-input space
        # makes the packed vector identical to the pre-Pad packer output.
        img = x.numpy()[0, 0]                      # (32, 32) np.float32
        packed = pack_28_to_32_padded(img)         # (32768,) np.float64
        np.save(os.path.join(PACKED_FULL_DIR, f"img{n:04d}.npy"),
                packed.astype(np.float64))

        # Run natural 32x32 forward on the same packed input. The HE
        # pipeline starts from THIS packed vector, so the NumPy reference
        # must too — running `forward(img28[None])` directly would invoke
        # a different padding (none) and give a different result for the
        # very first conv.
        img32 = packed[:USED_SLOTS_INPUT].reshape(1, 32, 32)
        logits = forward(img32, weights)

        logits_all.append(np.asarray(logits, dtype=np.float64))
        labels_all.append(int(np.asarray(y).reshape(-1)[0]))
        n += 1
        if n % 100 == 0:
            print(f"  processed {n} images")

    logits_arr = np.stack(logits_all, axis=0)       # (N, 2)
    labels_arr = np.array(labels_all, dtype=np.int64)
    np.save(FULL_LOGITS_PATH, logits_arr)
    np.save(FULL_LABELS_PATH, labels_arr)

    scores = logits_arr[:, 1] - logits_arr[:, 0]
    roc_auc_score = _try_import_auc()
    if roc_auc_score is not None:
        auc = float(roc_auc_score(labels_arr, scores))
        auc_src = "sklearn"
    else:
        auc = compute_auc_trapezoidal(scores, labels_arr)
        auc_src = "trapezoidal-fallback"
    with open(AUC_REF_PATH, "w") as f:
        f.write(f"{auc:.18e}\n")
        f.write(f"# n={n} src={auc_src} score=logit[1]-logit[0]\n")
    print(f"done. n={n}  AUC ({auc_src}) = {auc:.6f}  -> {AUC_REF_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
