"""Experiment 1 — Accuracy: plaintext vs encrypted (Section 7.1).

Builds the article-table JSON comparing three plateaus on the full
PneumoniaMNIST test set (624 images):

  1. Baseline      — PyTorch baseline CNN (Conv/BN/ReLU/AvgPool, float32)
  2. HE-friendly   — PyTorch polynomial CNN (deg-27 Chebyshev, BN folded, float32)
  3. Encrypted     — OpenFHE CKKS, full pipeline with 6 bootstraps per image

For each row, reports exactly seven metrics:
  AUC, Accuracy, Sensitivity, Specificity, F1_macro, F1_pneumonia, F1_normal.

Plus two sequential deltas (subtraction on the same seven metrics):
  Δ HE-friendly  − Baseline
  Δ Encrypted    − HE-friendly

Sensitivity = TPR for pneumonia (class 1); Specificity = TNR (class 0 recall).
Decision rule = argmax of logits (= score > 0 where score = logit[1]-logit[0]).

Run from project root:
    python scripts/experiment1_accuracy.py

Inputs:
  checkpoints/cnn_relu_baseline.pt         — baseline-CNN weights
  outputs/2_numpy_reference/weights.npz      — deg-27 polynomial CNN, BN+scale folded
  outputs/4_inference/per_image/img*.json    — per-image CKKS-decrypted logits

Output:
  outputs/5_experiments/experiment1_accuracy.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from he_cnn.data import get_dataloaders                                     # noqa: E402
from he_cnn.models.cnn_polynomial import ACTIVATION_KEYS, PolynomialCNN     # noqa: E402
from he_cnn.models.cnn_relu import BaselineCNN                              # noqa: E402

BASELINE_CKPT  = PROJECT_ROOT / "checkpoints" / "cnn_relu_baseline.pt"
POLYNOMIAL_NPZ = PROJECT_ROOT / "outputs"     / "2_numpy_reference" / "weights.npz"
PER_IMAGE_DIR  = PROJECT_ROOT / "outputs"     / "4_inference"       / "per_image"

OUT_DIR  = PROJECT_ROOT / "outputs" / "5_experiments"
OUT_JSON = OUT_DIR / "experiment1_accuracy.json"

METRIC_KEYS = ("auc", "accuracy", "sensitivity", "specificity",
               "f1_macro", "f1_pneumonia", "f1_normal")
COUNT_KEYS  = ("tp", "fp", "tn", "fn")


# ---------------------------------------------------------------- data

def load_test_set() -> tuple[np.ndarray, np.ndarray]:
    """Return (images, labels) for the full PneumoniaMNIST test split.

    images: (N, 1, 28, 28) float32 normalized by (x/255 - 0.5)/0.5.
    labels: (N,) int64 in {0, 1}.
    Order matches the dataloader's natural (shuffle=False) order, which
    is also the order img_idx uses in the encrypted batch run.
    """
    _, _, test_loader, _ = get_dataloaders(
        "pneumoniamnist", batch_size=128, num_workers=0, augment=False,
    )
    imgs, labs = [], []
    for x, y in test_loader:
        imgs.append(x.numpy())
        labs.append(y.long().squeeze(1).numpy())
    return np.concatenate(imgs), np.concatenate(labs)


# ---------------------------------------------------------------- row 1

def row1_pytorch_baseline_logits(images: np.ndarray, device: torch.device) -> np.ndarray:
    model = BaselineCNN(num_classes=2).to(device).eval()
    model.load_state_dict(torch.load(BASELINE_CKPT, map_location=device))
    logits = []
    with torch.no_grad():
        for i in range(0, images.shape[0], 128):
            xb = torch.from_numpy(images[i:i + 128]).to(device)
            logits.append(model(xb).cpu().numpy())
    return np.concatenate(logits).astype(np.float64)


# ---------------------------------------------------------------- row 2

_NPZ_TO_TORCH = {
    "W_block1_0":   "block1.0.weight", "b_block1_0":   "block1.0.bias",
    "W_block1_2":   "block1.2.weight", "b_block1_2":   "block1.2.bias",
    "W_block2_0":   "block2.0.weight", "b_block2_0":   "block2.0.bias",
    "W_block2_2":   "block2.2.weight", "b_block2_2":   "block2.2.bias",
    "W_block3_0":   "block3.0.weight", "b_block3_0":   "block3.0.bias",
    "W_classifier": "classifier.weight", "b_classifier": "classifier.bias",
}
_CHEB_BUFFER_KEYS = [
    "block1.1.coef", "block1.3.coef",
    "block2.1.coef", "block2.3.coef",
    "block3.1.coef",
]


def row2_pytorch_polynomial_logits(images: np.ndarray, npz: dict,
                                   device: torch.device) -> np.ndarray:
    """Polynomial CNN (chosen cell) as PyTorch float32: BN+scale already folded;
    scale_per_layer is unused at forward time so we pass an identity dict to
    satisfy the ctor.
    """
    degree = int(npz["degree"])
    if degree != 27:
        raise RuntimeError(f"expected deg-27 polynomial-CNN npz, got degree={degree}")
    model = PolynomialCNN(
        scale_per_layer={k: 1.0 for k in ACTIVATION_KEYS},
        degree=degree,
    ).to(device).eval()

    state = {}
    for npz_key, torch_key in _NPZ_TO_TORCH.items():
        state[torch_key] = torch.from_numpy(npz[npz_key].astype(np.float32))
    cheb = torch.from_numpy(npz["cheb_coef"].astype(np.float32))
    for buf_key in _CHEB_BUFFER_KEYS:
        state[buf_key] = cheb
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected keys when loading polynomial CNN: {unexpected}")
    if missing:
        raise RuntimeError(f"missing keys when loading polynomial CNN: {missing}")

    logits = []
    with torch.no_grad():
        for i in range(0, images.shape[0], 128):
            xb = torch.from_numpy(images[i:i + 128]).to(device)
            logits.append(model(xb).cpu().numpy())
    return np.concatenate(logits).astype(np.float64)


# ---------------------------------------------------------------- row 3

def row3_openfhe_encrypted_logits() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate per-image CKKS-decrypted logits from the batch run.

    Returns (logits, labels, img_indices). Logits are float64, ordered by
    img_idx ascending to match the test-loader order in row 1-3.
    """
    if not PER_IMAGE_DIR.exists():
        raise FileNotFoundError(f"missing {PER_IMAGE_DIR}")
    paths = sorted(PER_IMAGE_DIR.glob("img*.json"))
    he_logits, labels, indices = [], [], []
    for p in paths:
        d = json.loads(p.read_text())
        if not d.get("completed"):
            continue
        he_logits.append(d["he_logits"])
        labels.append(d["label"])
        indices.append(d["img_idx"])
    if not he_logits:
        raise RuntimeError(f"no completed per-image jsons under {PER_IMAGE_DIR}")
    he_logits = np.array(he_logits, dtype=np.float64)
    labels    = np.array(labels,    dtype=np.int64)
    indices   = np.array(indices,   dtype=np.int64)
    order = np.argsort(indices)
    return he_logits[order], labels[order], indices[order]


# ---------------------------------------------------------------- metrics

def _metrics(logits: np.ndarray, labels: np.ndarray) -> dict:
    """Compute the seven article-table metrics from raw 2-class logits.

    Decision rule = argmax (= score>0 with score = logit[1]-logit[0]).
    Positive class = pneumonia (label 1).
    """
    score = logits[:, 1] - logits[:, 0]
    preds = (score > 0).astype(np.int64)
    cm    = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    sens = tp / (tp + fn) if (tp + fn) else float("nan")  # TPR pneumonia
    spec = tn / (tn + fp) if (tn + fp) else float("nan")  # TNR pneumonia

    return {
        "auc":          float(roc_auc_score(labels, score)),
        "accuracy":     float(accuracy_score(labels, preds)),
        "sensitivity":  float(sens),
        "specificity":  float(spec),
        "f1_macro":     float(f1_score(labels, preds, average="macro")),
        "f1_pneumonia": float(f1_score(labels, preds, pos_label=1)),
        "f1_normal":    float(f1_score(labels, preds, pos_label=0)),
        "tp":           tp,
        "fp":           fp,
        "tn":           tn,
        "fn":           fn,
    }


def _delta(row: dict, ref: dict) -> dict:
    """Sequential delta: row − ref over the seven metrics + four counts."""
    out = {k: float(row[k] - ref[k]) for k in METRIC_KEYS}
    out.update({k: int(row[k] - ref[k]) for k in COUNT_KEYS})
    return out


# ---------------------------------------------------------------- main

def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[setup] device = {device}", flush=True)

    print("[data] loading PneumoniaMNIST test split", flush=True)
    images, labels = load_test_set()
    print(f"[data] images={images.shape} labels={labels.shape}  "
          f"class counts: normal={int((labels == 0).sum())}, "
          f"pneumonia={int((labels == 1).sum())}", flush=True)

    print("[row1] PyTorch baseline CNN (ReLU + BN, fp32)", flush=True)
    logits_baseline = row1_pytorch_baseline_logits(images, device)

    print("[row2] PyTorch polynomial CNN (deg-27 Chebyshev, fp32)", flush=True)
    with np.load(POLYNOMIAL_NPZ) as npz:
        npz_arrays = {k: npz[k] for k in npz.files}
    logits_polynomial = row2_pytorch_polynomial_logits(images, npz_arrays, device)

    print("[row3] OpenFHE encrypted (CKKS, batch run)", flush=True)
    logits_he, labels_he, indices_he = row3_openfhe_encrypted_logits()
    if labels_he.shape[0] != labels.shape[0]:
        print(f"  warning: HE run has {labels_he.shape[0]} images, "
              f"test set has {labels.shape[0]} — row 3 metrics use the "
              f"completed HE subset.", flush=True)
    if labels_he.shape[0] == labels.shape[0] and not np.array_equal(labels_he, labels):
        raise RuntimeError("HE labels disagree with test-loader labels — "
                           "image order mismatch")

    baseline    = _metrics(logits_baseline,    labels)
    he_friendly = _metrics(logits_polynomial,  labels)
    encrypted   = _metrics(logits_he,          labels_he)

    results = {
        "baseline":    baseline,
        "he_friendly": he_friendly,
        "encrypted":   encrypted,
        "delta_he_friendly_vs_baseline":  _delta(he_friendly, baseline),
        "delta_encrypted_vs_he_friendly": _delta(encrypted,   he_friendly),
    }

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {OUT_JSON.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
