"""Train the polynomial CNN — high-degree Chebyshev poly-ReLU with
per-layer input scaling.

The encrypted pipeline uses CKKS bootstrapping between blocks (per-block
depth budget), so a degree-27 to -119 polynomial is affordable. At that
degree a pure-ReLU approximation on [-1, 1] (the "scale" / "delta" trick)
is faithful enough to drop in on the baseline
CNN's pretrained weights with no fine-tuning, no clipped target, no
knowledge distillation, and no activation regularizer.

Outputs:
  outputs/1_polynomial_training/preact_baseline_trainval.json — baseline-CNN profile
  outputs/1_polynomial_training/cheb_approx.png               — approximation plot
  outputs/1_polynomial_training/training_metrics.json         — full results
  checkpoints/cnn_polynomial_base.pt                        — best state

Methodology: scale calibration and degree selection use train+val only.
The test split is touched solely for end-of-run reporting.

Run from project root:
    python scripts/1_polynomial/train_polynomial.py [--degrees 27,59,119] [--margin 1.1] [--finetune_if_needed]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from numpy.polynomial import Chebyshev
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm

from he_cnn.data import get_dataloaders
from he_cnn.models.cnn_relu import BaselineCNN
from he_cnn.models.cnn_polynomial import ACTIVATION_KEYS, PolynomialCNN
from he_cnn.models.poly_activation import (
    ChebyshevReLUClenshaw,
    chebyshev_relu_series,
    chebyshev_series_error,
)


OUT_DIR = "outputs/1_polynomial_training"
BASELINE_CKPT = "checkpoints/cnn_relu_baseline.pt"
POLYNOMIAL_CKPT = "checkpoints/cnn_polynomial_base.pt"
BASELINE_TEST_AUC = 0.9648915187376726  # from outputs/0_baseline/metrics.json (32x32 padded baseline CNN)
ACCEPTANCE_DELTA = 0.01  # selection target: BASELINE_VAL_AUC - 0.01
RETRY_MARGIN = 0.005  # if degree 59 falls short by more than this, bump up


# ---------- baseline-CNN pre-activation profiling (train+val, no test) ----------

def profile_baseline_trainval(device) -> dict:
    """Collect baseline-CNN pre-ReLU inputs across train+val splits only.

    The test split is excluded so scale calibration cannot leak test-set
    statistics into the polynomial CNN's domain."""
    train_loader, val_loader, _, _ = get_dataloaders(
        "pneumoniamnist", batch_size=128, num_workers=0, augment=False
    )

    model = BaselineCNN(num_classes=2).to(device)
    model.load_state_dict(torch.load(BASELINE_CKPT, map_location=device))
    model.eval()

    buffers: dict[str, list[np.ndarray]] = {k: [] for k in ACTIVATION_KEYS}
    name_for: dict[int, str] = {}
    handles = []

    # The baseline CNN's ReLU is in-place — pre-hook must clone before
    # .numpy() or subsequent in-place ops corrupt the captured tensor.
    for name, module in model.named_modules():
        if isinstance(module, nn.ReLU) and name in buffers:
            def make_hook(n):
                def hook(_m, inputs):
                    buffers[n].append(inputs[0].detach().cpu().clone().numpy().ravel())
                return hook
            handles.append(module.register_forward_pre_hook(make_hook(name)))
            name_for[id(module)] = name

    with torch.no_grad():
        for loader in (train_loader, val_loader):
            for x, _ in tqdm(loader, desc="profile", leave=False):
                model(x.to(device))
    for h in handles:
        h.remove()

    summary = {}
    for name in ACTIVATION_KEYS:
        arr = np.concatenate(buffers[name])
        pcts = [99, 99.9, 99.99, 100]
        abs_pcts = np.percentile(np.abs(arr), pcts)
        summary[name] = {
            "n": int(arr.size),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "p100_abs": float(np.abs(arr).max()),
            "abs_percentiles": {str(p): float(v) for p, v in zip(pcts, abs_pcts)},
        }
    return summary


def load_or_make_profile(device) -> dict:
    path = os.path.join(OUT_DIR, "preact_baseline_trainval.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)["per_layer"]
    print("Profiling baseline CNN on train+val (one-shot, cached)...")
    per_layer = profile_baseline_trainval(device)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"checkpoint": BASELINE_CKPT, "splits": ["train", "val"],
                   "per_layer": per_layer}, f, indent=2)
    print(f"Wrote {path}")
    return per_layer


# ---------- evaluation ----------

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_logits, all_targets = [], []
    for x, y in loader:
        x = x.to(device)
        all_logits.append(model(x).cpu().numpy())
        all_targets.append(y.squeeze(1).numpy())
    logits = np.concatenate(all_logits)
    targets = np.concatenate(all_targets)
    preds = logits.argmax(axis=1)
    scores = logits[:, 1] - logits[:, 0]
    if not np.all(np.isfinite(scores)):
        auc = float("nan")
    elif len(np.unique(targets)) > 1:
        auc = float(roc_auc_score(targets, scores))
    else:
        auc = float("nan")
    return {"AUC": auc, "acc": float(accuracy_score(targets, preds))}


# ---------- checkpoint 1a ----------

def checkpoint_1a(degrees: list[int], out_png: str) -> dict:
    """Single shared polynomial per degree — same for every layer since the
    scale is folded into the conv, so the polynomial's domain is fixed [-1, 1].
    """
    fig, axes = plt.subplots(1, len(degrees), figsize=(3.6 * len(degrees), 3.2),
                             sharey=False)
    if len(degrees) == 1:
        axes = [axes]
    info = {}
    for ax, d in zip(axes, degrees):
        meta = chebyshev_series_error(1.0, d)
        info[str(d)] = meta
        xs = np.linspace(-1.0, 1.0, 1001)
        true = np.maximum(0.0, xs)
        cheb = Chebyshev(np.array(meta["coeffs"]), domain=[-1.0, 1.0])
        approx = cheb(xs)
        ax.plot(xs, true, label="ReLU", lw=1.3)
        ax.plot(xs, approx, label=f"Cheb deg {d}", lw=1.0, ls="--")
        ax.set_title(f"degree {d}\nmax err={meta['max_abs_err']:.3e}", fontsize=9)
        ax.axvline(0, color="grey", lw=0.4)
        ax.legend(fontsize=7)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.suptitle("Chebyshev approximation of ReLU on [-1, 1]", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return info


# ---------- post-build pre-activation profile ----------

def profile_polynomial(model, loader, device) -> dict:
    """Capture inputs to each ChebyshevReLUClenshaw (already in scaled space).
    Counts how many land outside [-1, 1]."""
    bufs: dict[str, list[np.ndarray]] = {k: [] for k in ACTIVATION_KEYS}
    handles = []
    acts = model.activation_modules()
    for name, mod in zip(ACTIVATION_KEYS, acts):
        def make(n):
            def hook(_m, inputs):
                bufs[n].append(inputs[0].detach().cpu().clone().numpy().ravel())
            return hook
        handles.append(mod.register_forward_pre_hook(make(name)))

    model.eval()
    with torch.no_grad():
        for x, _ in loader:
            model(x.to(device))
    for h in handles:
        h.remove()

    out = {}
    for name in ACTIVATION_KEYS:
        arr = np.concatenate(bufs[name])
        n_outside = int(np.sum(np.abs(arr) > 1.0))
        out[name] = {
            "n": int(arr.size),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "p99.9_abs": float(np.percentile(np.abs(arr), 99.9)),
            "p100_abs": float(np.abs(arr).max()),
            "n_outside_1": n_outside,
            "frac_inside_1": float(1 - n_outside / arr.size),
        }
    return out


# ---------- optional fine-tune fallback ----------

def short_finetune(model, train_loader, val_loader_noaug, device,
                   epochs: int, lr: float, weight_decay: float = 1e-4):
    """Plain CE fine-tune, no KD, no overshoot reg, no clipped target."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val_auc, best_state = -1.0, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        n_loss, n = 0.0, 0
        for x, y in tqdm(train_loader, desc=f"finetune ep{epoch}", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).long().squeeze(1)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            n_loss += loss.item() * x.size(0)
            n += x.size(0)
        ve = evaluate(model, val_loader_noaug, device)
        scheduler.step()
        print(f"  ft ep {epoch:02d} | ce={n_loss/n:.4f} | val_AUC={ve['AUC']:.4f}")
        history.append({"epoch": epoch, "train_ce": n_loss / n, **ve})
        if ve["AUC"] > best_val_auc:
            best_val_auc = ve["AUC"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best_state, history, best_val_auc


# ---------- main ----------

def build_polynomial(baseline_sd, scale_per_layer, degree, device):
    m = PolynomialCNN.init_from_baseline(baseline_sd,
                                         scale_per_layer=scale_per_layer,
                                         degree=degree).to(device)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--degrees", default="27,59,119",
                    help="comma list from the OpenFHE-friendly set {5,13,27,59,119}")
    ap.add_argument("--margin", type=float, default=1.1,
                    help="scale = 1 / (margin * p100_abs)")
    ap.add_argument("--finetune_if_needed", action="store_true",
                    help="if highest degree misses target by > 0.005, run a short fine-tune")
    ap.add_argument("--finetune_epochs", type=int, default=5)
    ap.add_argument("--finetune_lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    degrees = [int(d) for d in args.degrees.split(",")]
    allowed = {5, 13, 27, 59, 119}
    bad = [d for d in degrees if d not in allowed]
    if bad:
        raise SystemExit(f"degrees {bad} not in OpenFHE-allowed {sorted(allowed)}")
    degrees.sort()

    # ---- 0. baseline-CNN profile (train+val only) + scale calibration ----
    per_layer = load_or_make_profile(device)
    scale_per_layer = {}
    for k in ACTIVATION_KEYS:
        p100 = per_layer[k]["p100_abs"]
        scale_per_layer[k] = 1.0 / (args.margin * p100)
    print(f"Scales (1 / ({args.margin} * p100)):")
    for k in ACTIVATION_KEYS:
        print(f"  {k:10s}  p100={per_layer[k]['p100_abs']:7.3f}  ->  s={scale_per_layer[k]:.5f}")

    # Baseline-CNN val AUC drives the selection threshold (test is reporting-only).
    _, val_loader_noaug_baseline, _, _ = get_dataloaders(
        "pneumoniamnist", batch_size=128, num_workers=0, augment=False
    )
    baseline_for_val = BaselineCNN(num_classes=2).to(device)
    baseline_for_val.load_state_dict(torch.load(BASELINE_CKPT, map_location=device))
    baseline_val = evaluate(baseline_for_val, val_loader_noaug_baseline, device)
    BASELINE_VAL_AUC = baseline_val["AUC"]
    TARGET_VAL_AUC = BASELINE_VAL_AUC - ACCEPTANCE_DELTA
    print(f"BASELINE_VAL_AUC={BASELINE_VAL_AUC:.4f}  ->  TARGET_VAL_AUC={TARGET_VAL_AUC:.4f}")
    del baseline_for_val

    # ---- 1a. plot Chebyshev approx for every candidate degree ----
    cheb_png = os.path.join(OUT_DIR, "cheb_approx.png")
    cheb_info = checkpoint_1a(degrees, cheb_png)
    print(f"[1a] wrote {cheb_png}")
    for d_str, meta in cheb_info.items():
        print(f"   deg {d_str:>3}   max_err={meta['max_abs_err']:.3e}   "
              f"mean_err={meta['mean_abs_err']:.3e}")

    # ---- 1b/1c. Build at each degree, no fine-tune, evaluate ----
    baseline = BaselineCNN(num_classes=2)
    baseline.load_state_dict(torch.load(BASELINE_CKPT, map_location="cpu"))
    baseline_sd = baseline.state_dict()

    _, val_loader_noaug, test_loader_noaug, _ = get_dataloaders(
        "pneumoniamnist", batch_size=128, num_workers=0, augment=False
    )

    per_degree = {}
    for d in degrees:
        model = build_polynomial(baseline_sd, scale_per_layer, d, device)
        val_m = evaluate(model, val_loader_noaug, device)
        test_m = evaluate(model, test_loader_noaug, device)
        # Selection profile uses val; test_m is reporting-only.
        d1d = profile_polynomial(model, val_loader_noaug, device)
        print(f"[1b deg {d:>3}]  val_AUC={val_m['AUC']:.4f}  val_acc={val_m['acc']:.4f}"
              f"  | test_AUC={test_m['AUC']:.4f}  test_acc={test_m['acc']:.4f}")
        per_degree[str(d)] = {
            "val": val_m, "test": test_m,
            "profile_1d": d1d,
            "passed_1c": bool(val_m["AUC"] >= TARGET_VAL_AUC),
            "passed_1d": bool(all(s["frac_inside_1"] >= 0.99 for s in d1d.values())),
        }

    # Lowest passing degree (no fine-tune)
    passing = [d for d in degrees if per_degree[str(d)]["passed_1c"]]
    min_pass = min(passing) if passing else None
    print(f"\nDegrees passing 1c (val-gated, no fine-tune): {passing or 'none'}")

    # ---- Optional fine-tune fallback ----
    finetune_block = None
    chosen_degree = min_pass
    chosen_state = None
    if min_pass is not None:
        chosen_model = build_polynomial(baseline_sd, scale_per_layer, min_pass, device)
        chosen_state = {k: v.detach().cpu().clone() for k, v in chosen_model.state_dict().items()}
    else:
        top = max(degrees)
        top_val_auc = per_degree[str(top)]["val"]["AUC"]
        miss = TARGET_VAL_AUC - top_val_auc
        print(f"Highest degree {top} missed val target by {miss:.4f}")
        if args.finetune_if_needed and miss > RETRY_MARGIN:
            print(f"Running {args.finetune_epochs}-epoch fine-tune at lr={args.finetune_lr} on degree {top}")
            train_loader, _, _, _ = get_dataloaders(
                "pneumoniamnist", batch_size=128, num_workers=0
            )
            ft_model = build_polynomial(baseline_sd, scale_per_layer, top, device)
            best_state, ft_hist, best_val = short_finetune(
                ft_model, train_loader, val_loader_noaug, device,
                epochs=args.finetune_epochs, lr=args.finetune_lr,
            )
            ft_val = evaluate(ft_model, val_loader_noaug, device)
            ft_test = evaluate(ft_model, test_loader_noaug, device)
            ft_1d = profile_polynomial(ft_model, val_loader_noaug, device)
            finetune_block = {
                "degree": top, "epochs": args.finetune_epochs, "lr": args.finetune_lr,
                "best_val_AUC": best_val,
                "val": ft_val, "test": ft_test,
                "profile_1d": ft_1d, "history": ft_hist,
                "passed_1c": bool(ft_val["AUC"] >= TARGET_VAL_AUC),
                "passed_1d": bool(all(s["frac_inside_1"] >= 0.99 for s in ft_1d.values())),
            }
            print(f"[1c ft]  val_AUC={ft_val['AUC']:.4f}  test_AUC={ft_test['AUC']:.4f}  "
                  f"pass={finetune_block['passed_1c']}")
            if finetune_block["passed_1c"]:
                chosen_degree = top
                chosen_state = best_state

    # ---- Save chosen state + write metrics ----
    if chosen_state is not None:
        torch.save(chosen_state, POLYNOMIAL_CKPT)
        print(f"Saved chosen polynomial CNN (degree {chosen_degree}) to {POLYNOMIAL_CKPT}")

    metrics = {
        "version": "polynomial_cnn_plaintext",
        "baseline_val_AUC": BASELINE_VAL_AUC,
        "baseline_test_AUC": BASELINE_TEST_AUC,
        "target_val_AUC": TARGET_VAL_AUC,
        "selection_split": "val",
        "margin": args.margin,
        "scale_per_layer": scale_per_layer,
        "baseline_profile_per_layer": per_layer,
        "degrees_tried": degrees,
        "checkpoint_1a": cheb_info,
        "checkpoint_1b_1c_1d_per_degree": per_degree,
        "min_passing_degree_no_finetune": min_pass,
        "finetune_fallback": finetune_block,
        "chosen_degree": chosen_degree,
        "checkpoint": (POLYNOMIAL_CKPT if chosen_state is not None else None),
    }
    out_json = os.path.join(OUT_DIR, "training_metrics.json")
    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nWrote {out_json}")

    overall_pass = (chosen_degree is not None
                    and per_degree[str(chosen_degree)]["passed_1d"]
                    if chosen_degree in [int(k) for k in per_degree]
                    else (finetune_block is not None
                          and finetune_block["passed_1c"] and finetune_block["passed_1d"]))
    if overall_pass:
        print(f"\nPASSED at degree {chosen_degree}"
              f" ({'no fine-tune' if min_pass is not None else f'with {args.finetune_epochs}-epoch fine-tune'})")
    else:
        print("\nFAILED")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
