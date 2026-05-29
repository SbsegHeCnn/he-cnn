"""Rebuild the baseline CNN forward pass from weights.npz without
load_state_dict, and verify per-image probabilities match the reference
within 1e-6.

Run from project root:
    python scripts/0_baseline/verify_baseline.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F

from he_cnn.data import get_dataloaders


OUT_DIR = "outputs/0_baseline"
TOL = 1e-6


def conv_bn(x, conv_w, conv_b, bn_w, bn_b, bn_rm, bn_rv, eps=1e-5):
    x = F.conv2d(x, conv_w, conv_b, padding=1)
    x = F.batch_norm(x, bn_rm, bn_rv, bn_w, bn_b, training=False, eps=eps)
    return x


def manual_forward(x, W):
    def t(name):
        return torch.from_numpy(W[name]).to(device=x.device, dtype=x.dtype)

    # block1: Conv -> BN -> ReLU -> Conv -> BN -> ReLU -> AvgPool
    x = conv_bn(x, t("block1.0.weight"), t("block1.0.bias"),
                t("block1.1.weight"), t("block1.1.bias"),
                t("block1.1.running_mean"), t("block1.1.running_var"))
    x = F.relu(x)
    x = conv_bn(x, t("block1.3.weight"), t("block1.3.bias"),
                t("block1.4.weight"), t("block1.4.bias"),
                t("block1.4.running_mean"), t("block1.4.running_var"))
    x = F.relu(x)
    x = F.avg_pool2d(x, 2)

    # block2: same pattern
    x = conv_bn(x, t("block2.0.weight"), t("block2.0.bias"),
                t("block2.1.weight"), t("block2.1.bias"),
                t("block2.1.running_mean"), t("block2.1.running_var"))
    x = F.relu(x)
    x = conv_bn(x, t("block2.3.weight"), t("block2.3.bias"),
                t("block2.4.weight"), t("block2.4.bias"),
                t("block2.4.running_mean"), t("block2.4.running_var"))
    x = F.relu(x)
    x = F.avg_pool2d(x, 2)

    # block3: Conv -> BN -> ReLU
    x = conv_bn(x, t("block3.0.weight"), t("block3.0.bias"),
                t("block3.1.weight"), t("block3.1.bias"),
                t("block3.1.running_mean"), t("block3.1.running_var"))
    x = F.relu(x)

    x = F.adaptive_avg_pool2d(x, 1).flatten(1)
    # Dropout is identity in eval — skipped entirely.
    x = F.linear(x, t("classifier.1.weight"), t("classifier.1.bias"))
    return x


def main():
    global device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    W = np.load(os.path.join(OUT_DIR, "weights.npz"))
    ref_probs = np.load(os.path.join(OUT_DIR, "probs.npy"))
    ref_logits = np.load(os.path.join(OUT_DIR, "logits.npy"))
    ref_preds = np.load(os.path.join(OUT_DIR, "preds.npy"))

    _, _, test_loader, _ = get_dataloaders("pneumoniamnist", batch_size=128, num_workers=0)

    all_logits, all_probs, all_preds = [], [], []
    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device)
            logits = manual_forward(x, W)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_logits.append(logits.cpu().numpy())
            all_probs.append(probs)
            all_preds.append(preds)

    new_logits = np.concatenate(all_logits)
    new_probs = np.concatenate(all_probs)
    new_preds = np.concatenate(all_preds)

    max_logit_err = float(np.max(np.abs(new_logits - ref_logits)))
    max_prob_err = float(np.max(np.abs(new_probs - ref_probs)))
    pred_disagreements = int(np.sum(new_preds != ref_preds))

    print(f"max |Δlogit|       = {max_logit_err:.3e}")
    print(f"max |Δprob|        = {max_prob_err:.3e}")
    print(f"pred disagreements = {pred_disagreements} / {len(ref_preds)}")

    if max_prob_err < TOL and pred_disagreements == 0:
        print(f"\nCheckpoint 0 PASSED (tol={TOL:.0e})")
    else:
        print(f"\nCheckpoint 0 FAILED (tol={TOL:.0e})")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
