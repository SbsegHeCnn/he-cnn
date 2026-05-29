"""Export the trained baseline CNN's weights + reference logits.

Loads checkpoints/cnn_relu_baseline.pt, dumps every parameter to weights.npz,
runs the full test set, and saves per-image logits/probs/preds/targets +
metrics + the preprocessing spec under outputs/0_baseline/.

Run from project root:
    python scripts/0_baseline/export_baseline.py
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

from he_cnn.data import NORMALIZE_MEAN, NORMALIZE_STD, get_dataloaders
from he_cnn.models.cnn_relu import BaselineCNN


OUT_DIR = "outputs/0_baseline"
CKPT = "checkpoints/cnn_relu_baseline.pt"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = BaselineCNN(num_classes=2).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    model.eval()

    arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    weights_path = os.path.join(OUT_DIR, "weights.npz")
    np.savez(weights_path, **arrays)
    print(f"Saved {len(arrays)} arrays -> {weights_path}")
    for k, v in arrays.items():
        print(f"  {k:40s} shape={tuple(v.shape)} dtype={v.dtype}")

    _, _, test_loader, _ = get_dataloaders("pneumoniamnist", batch_size=128, num_workers=0)

    all_logits, all_probs, all_preds, all_targets = [], [], [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.long().squeeze(1).numpy()
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()

            all_logits.append(logits.cpu().numpy())
            all_probs.append(probs)
            all_preds.append(preds)
            all_targets.append(y)

    logits = np.concatenate(all_logits)
    probs = np.concatenate(all_probs)
    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)

    np.save(os.path.join(OUT_DIR, "logits.npy"), logits)
    np.save(os.path.join(OUT_DIR, "probs.npy"), probs)
    np.save(os.path.join(OUT_DIR, "preds.npy"), preds)
    np.save(os.path.join(OUT_DIR, "targets.npy"), targets)

    auc = roc_auc_score(targets, probs)
    acc = accuracy_score(targets, preds)
    cm = confusion_matrix(targets, preds)

    metrics = {
        "version": "baseline_cnn",
        "checkpoint": CKPT,
        "n_test": int(len(targets)),
        "test_AUC": float(auc),
        "test_accuracy": float(acc),
        "confusion_matrix": cm.tolist(),
        "labels": {"0": "normal", "1": "pneumonia"},
    }
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    preprocess = {
        "mean": NORMALIZE_MEAN,
        "std": NORMALIZE_STD,
        "input_shape": [1, 32, 32],
        "input_dtype": "float32",
        "transform": "x_norm = (x/255 - 0.5) / 0.5; then Pad((0,0,4,4), fill=0.0) -> 32x32",
    }
    with open(os.path.join(OUT_DIR, "preprocess.json"), "w") as f:
        json.dump(preprocess, f, indent=2)

    print()
    print(f"Test AUC:  {auc:.4f}")
    print(f"Test acc:  {acc:.4f}")
    print(f"Confusion matrix (rows=true, cols=pred):\n{cm}")
    print(f"\nArtifacts written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
