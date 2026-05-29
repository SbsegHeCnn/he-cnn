"""Profile per-layer pre-ReLU activation ranges of the baseline CNN.

Hooks every ReLU module in BaselineCNN and records the distribution of
its *input* (the pre-activation) across the train split. Writes
outputs/0_baseline/activation_ranges.json with min, max, std, and a few percentiles per
layer. The `suggested_B` column is a diagnostic hint only and is not consumed:
the Chebyshev interval is fixed at B=1.0 and the trained per-layer scale uses
the max-of-abs (p100), s_l = 1/(1.1 * p100_abs).

Run from project root:
    python scripts/0_baseline/profile_activation_ranges.py [--split train|test|val] [--out path.json]
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn

from he_cnn.data import get_dataloaders
from he_cnn.models.cnn_relu import BaselineCNN


CKPT = "checkpoints/cnn_relu_baseline.pt"
DEFAULT_OUT = "outputs/0_baseline/activation_ranges.json"


def collect_relu_inputs(model: nn.Module, loader, device) -> dict[str, np.ndarray]:
    """Run loader through model and return a flat array of inputs per ReLU."""
    buffers: dict[str, list[np.ndarray]] = {}
    handles = []

    def make_hook(name):
        def hook(_module, inputs):
            # forward_pre_hook fires before the ReLU runs, so the baseline
            # CNN's inplace=True doesn't clobber the data we're inspecting.
            # clone before converting — ReLU(inplace=True) would overwrite
            # this storage and .numpy() is a zero-copy view.
            x = inputs[0].detach().cpu().clone().numpy().ravel()
            buffers[name].append(x)
        return hook

    for name, module in model.named_modules():
        if isinstance(module, nn.ReLU):
            buffers[name] = []
            handles.append(module.register_forward_pre_hook(make_hook(name)))

    model.eval()
    with torch.no_grad():
        for x, _ in loader:
            model(x.to(device))

    for h in handles:
        h.remove()

    return {k: np.concatenate(v) for k, v in buffers.items()}


def summarize(arr: np.ndarray) -> dict:
    pcts = [50, 90, 99, 99.9, 99.99, 100]
    abs_pcts = np.percentile(np.abs(arr), pcts)
    return {
        "n": int(arr.size),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "abs_percentiles": {str(p): float(v) for p, v in zip(pcts, abs_pcts)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val",
                    help="comma list of splits to combine, e.g. 'train' or 'train,val'")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # No augmentation — we want the actual distribution the model sees.
    train_loader, val_loader, test_loader, _ = get_dataloaders(
        "pneumoniamnist", batch_size=128, num_workers=0, augment=False
    )
    loaders = {"train": train_loader, "val": val_loader, "test": test_loader}
    splits = [s.strip() for s in args.splits.split(",")]

    model = BaselineCNN(num_classes=2).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device))

    # Combine the chosen splits — each call hooks/unhooks and appends to a
    # shared accumulator so we get one distribution per ReLU.
    arrs: dict[str, np.ndarray] = {}
    for split in splits:
        a = collect_relu_inputs(model, loaders[split], device)
        for k, v in a.items():
            arrs[k] = np.concatenate([arrs[k], v]) if k in arrs else v

    per_layer = {name: summarize(a) for name, a in arrs.items()}
    # Diagnostic only (not consumed): a p99.9-based B hint, with a 10% margin.
    suggestions = {}
    for name, s in per_layer.items():
        p999 = s["abs_percentiles"]["99.9"]
        suggestions[name] = float(np.ceil(p999 * 1.1 * 10) / 10)  # round up to 0.1

    out = {
        "splits": splits,
        "checkpoint": CKPT,
        "per_layer": per_layer,
        "suggested_B": suggestions,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\nWrote {args.out}")
    print(f"\n{'layer':<14}{'min':>10}{'max':>10}{'p99.9|x|':>12}{'p100|x|':>12}{'B*':>10}")
    for name, s in per_layer.items():
        print(f"{name:<14}{s['min']:>10.3f}{s['max']:>10.3f}"
              f"{s['abs_percentiles']['99.9']:>12.3f}"
              f"{s['abs_percentiles']['100']:>12.3f}"
              f"{suggestions[name]:>10.3f}")


if __name__ == "__main__":
    main()
