"""Knowledge-distillation + fine-tune of one polynomial-CNN degree cell,
then re-fold the per-layer scale so the polynomial input stays inside
[-1, 1] after FT.

Loss:
  loss = alpha * CE(student_logits, y)
       + (1 - alpha) * T**2 * KL(softmax(student/T) || softmax(teacher/T))
AdamW lr=1e-4, T=5, alpha=0.5, ~30 epochs, cosine schedule.
Teacher is the baseline CNN.

Re-fold step (critical — FT shifts the pre-activation distribution):
  After picking the best-val-AUC epoch, profile the FT'd student **on the
  val split** (test is reporting-only — never used to drive selection or
  the refold magnitude). For any activation with max(|x|) > 1.0 on val,
  shrink the preceding conv's weights and bias by k = max(|x|) * margin,
  and absorb 1/k into the next conv / classifier so the network's logits
  are unchanged in expectation. The polynomial is evaluated on a tighter
  input range, which (by construction) lands inside [-1, 1] and only
  improves the approximation.

Outputs (per run):
  checkpoints/cnn_polynomial_ft_deg{D}.pt
  outputs/1_finetuning/sweep_ft_deg{D}.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm

from he_cnn.data import get_dataloaders
from he_cnn.models.cnn_relu import BaselineCNN
from he_cnn.models.cnn_polynomial import ACTIVATION_KEYS, PolynomialCNN


BASELINE_CKPT = "checkpoints/cnn_relu_baseline.pt"
POLY_TRAINING_METRICS = "outputs/1_polynomial_training/training_metrics.json"
BASELINE_TEST_AUC = 0.9648915187376726  # 32x32 padded baseline CNN, outputs/0_baseline/metrics.json
OUT_DIR = "outputs/1_finetuning"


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


def profile_polynomial(model, loader, device) -> dict:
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


def kd_loss(student_logits, teacher_logits, y, alpha: float, T: float):
    """Standard KD: alpha*CE + (1-alpha)*T^2*KL(softmax(s/T) || softmax(t/T))."""
    ce = F.cross_entropy(student_logits, y)
    log_p_student = F.log_softmax(student_logits / T, dim=-1)
    p_teacher = F.softmax(teacher_logits / T, dim=-1)
    kl = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (T * T)
    return alpha * ce + (1.0 - alpha) * kl, ce.item(), kl.item()


def train_kd(student, teacher, train_loader, val_loader_noaug, device,
             epochs: int, lr: float, weight_decay: float,
             alpha: float, temperature: float):
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val_auc = -1.0
    best_state = None
    best_epoch = 0
    history = []
    for ep in range(1, epochs + 1):
        student.train()
        n, sum_total, sum_ce, sum_kl = 0, 0.0, 0.0, 0.0
        for x, y in tqdm(train_loader, desc=f"kd ep{ep:02d}", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).long().squeeze(1)
            optimizer.zero_grad()
            s_logits = student(x)
            with torch.no_grad():
                t_logits = teacher(x)
            loss, ce_val, kl_val = kd_loss(s_logits, t_logits, y, alpha, temperature)
            loss.backward()
            optimizer.step()
            bs = x.size(0)
            n += bs
            sum_total += loss.item() * bs
            sum_ce += ce_val * bs
            sum_kl += kl_val * bs
        ve = evaluate(student, val_loader_noaug, device)
        scheduler.step()
        print(f"  ep {ep:02d} | total={sum_total/n:.4f} ce={sum_ce/n:.4f} "
              f"kl={sum_kl/n:.4f} | val_AUC={ve['AUC']:.4f} acc={ve['acc']:.4f}")
        history.append({"epoch": ep, "total": sum_total/n, "ce": sum_ce/n,
                        "kl": sum_kl/n, **ve})
        if ve["AUC"] > best_val_auc:
            best_val_auc = ve["AUC"]
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            best_epoch = ep
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    student.load_state_dict(best_state)
    return best_state, best_val_auc, best_epoch, history


def refold_scales_inplace(model: PolynomialCNN, profile: dict,
                          margin: float) -> tuple[dict, dict]:
    """Tighten each layer's scale so polynomial input lands inside [-1, 1].

    For each activation k whose pre-activation has max(|x|) > 1.0:
      k_shrink = max(|x|) * margin
      preceding conv's W, b *= 1 / k_shrink
      next conv's input weights *= k_shrink (or classifier weights, for the last act)
    Returns the new scale_per_layer and the list of applied shrinks.
    """
    convs = model.conv_modules()
    # Targets to absorb 1/k_shrink: for activation i, the next layer is either
    # the next conv (i+1) or the classifier (for the last activation).
    absorbers = convs[1:] + [model.classifier]
    new_scale = {k: float(model.scale_per_layer[k]) for k in ACTIVATION_KEYS}
    shrinks = {}
    with torch.no_grad():
        for i, k in enumerate(ACTIVATION_KEYS):
            p100 = profile[k]["p100_abs"]
            if p100 <= 1.0:
                shrinks[k] = 1.0
                continue
            k_shrink = float(p100 * margin)
            convs[i].weight.mul_(1.0 / k_shrink)
            convs[i].bias.mul_(1.0 / k_shrink)
            absorbers[i].weight.mul_(k_shrink)
            new_scale[k] = float(model.scale_per_layer[k]) / k_shrink
            shrinks[k] = k_shrink
    model.scale_per_layer = new_scale
    return new_scale, shrinks


def build_polynomial(baseline_sd, scale_per_layer, degree, device):
    m = PolynomialCNN.init_from_baseline(baseline_sd,
                                         scale_per_layer=scale_per_layer,
                                         degree=degree).to(device)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--degree", type=int, required=True,
                    help="Chebyshev degree for the polynomial-CNN student (13 or 27)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--alpha", type=float, default=0.5,
                    help="weight on CE; KD gets (1-alpha)")
    ap.add_argument("--temperature", type=float, default=5.0)
    ap.add_argument("--margin", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  degree={args.degree}")
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    # Reuse the baseline profile + scale_per_layer from the polynomial-CNN
    # training metrics (margin must match).
    s1 = json.load(open(POLY_TRAINING_METRICS))
    if abs(s1["margin"] - args.margin) > 1e-9:
        print(f"WARN: polynomial-training margin {s1['margin']} != --margin "
              f"{args.margin}; recomputing scale_per_layer from baseline "
              f"profile at the requested margin")
        scale_per_layer = {
            k: 1.0 / (args.margin * s1["baseline_profile_per_layer"][k]["p100_abs"])
            for k in ACTIVATION_KEYS
        }
    else:
        scale_per_layer = {k: float(s1["scale_per_layer"][k]) for k in ACTIVATION_KEYS}

    baseline = BaselineCNN(num_classes=2)
    baseline.load_state_dict(torch.load(BASELINE_CKPT, map_location="cpu"))
    baseline_sd = baseline.state_dict()

    teacher = BaselineCNN(num_classes=2).to(device)
    teacher.load_state_dict(torch.load(BASELINE_CKPT, map_location=device))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = build_polynomial(baseline_sd, scale_per_layer, args.degree, device)

    train_loader, _, _, _ = get_dataloaders(
        "pneumoniamnist", batch_size=128, num_workers=0, augment=False
    )
    _, val_loader_noaug, test_loader_noaug, _ = get_dataloaders(
        "pneumoniamnist", batch_size=128, num_workers=0, augment=False
    )

    # Pre-FT eval (sanity, should match the no-FT cell)
    pre_val = evaluate(student, val_loader_noaug, device)
    pre_test = evaluate(student, test_loader_noaug, device)
    pre_profile = profile_polynomial(student, val_loader_noaug, device)
    print(f"pre-FT: val_AUC={pre_val['AUC']:.4f} test_AUC={pre_test['AUC']:.4f} "
          f"test_acc={pre_test['acc']:.4f}")

    print(f"KD+FT: alpha={args.alpha} T={args.temperature} lr={args.lr} "
          f"epochs={args.epochs}")
    best_state, best_val, best_ep, history = train_kd(
        student, teacher, train_loader, val_loader_noaug, device,
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
        alpha=args.alpha, temperature=args.temperature,
    )
    student.load_state_dict(best_state)

    # Post-FT eval (best epoch already restored). Refold decisions use the
    # val profile only; test is reported but never drives selection.
    post_val = evaluate(student, val_loader_noaug, device)
    post_test = evaluate(student, test_loader_noaug, device)
    post_profile = profile_polynomial(student, val_loader_noaug, device)
    print(f"post-FT (best ep {best_ep}): val_AUC={post_val['AUC']:.4f} "
          f"test_AUC={post_test['AUC']:.4f} test_acc={post_test['acc']:.4f}")
    for k in ACTIVATION_KEYS:
        p = post_profile[k]
        print(f"  {k:10s}  (val) p100={p['p100_abs']:.4f}  "
              f"frac_inside_1={p['frac_inside_1']:.6f}")

    # Re-fold if any layer drifted outside [-1, 1] on val.
    needs_refold = any(p["p100_abs"] > 1.0 for p in post_profile.values())
    refold_block = None
    if needs_refold:
        print(f"Refolding scales (val-driven) with margin={args.margin}...")
        new_scale, shrinks = refold_scales_inplace(student, post_profile, args.margin)
        refold_profile = profile_polynomial(student, val_loader_noaug, device)
        refold_val = evaluate(student, val_loader_noaug, device)
        refold_test = evaluate(student, test_loader_noaug, device)
        for k in ACTIVATION_KEYS:
            p = refold_profile[k]
            print(f"  refold {k:10s} k={shrinks[k]:.4f}  "
                  f"(val) p100={p['p100_abs']:.4f}  "
                  f"frac_inside_1={p['frac_inside_1']:.6f}")
        print(f"post-refold: val_AUC={refold_val['AUC']:.4f} "
              f"test_AUC={refold_test['AUC']:.4f} test_acc={refold_test['acc']:.4f}")
        refold_block = {
            "shrinks": shrinks,
            "new_scale_per_layer": new_scale,
            "profile": refold_profile,
            "val": refold_val,
            "test": refold_test,
        }
        final_test = refold_test
        final_val = refold_val
        final_profile = refold_profile
        final_scale = new_scale
    else:
        final_test = post_test
        final_val = post_val
        final_profile = post_profile
        final_scale = scale_per_layer
        print("All layers already inside [-1, 1]; no refold needed.")

    # Save checkpoint + sidecar JSON
    ckpt_path = f"checkpoints/cnn_polynomial_ft_deg{args.degree}.pt"
    torch.save(student.state_dict(), ckpt_path)
    print(f"Saved {ckpt_path}")

    gap = BASELINE_TEST_AUC - final_test["AUC"]
    out = {
        "degree": args.degree,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "alpha": args.alpha,
        "temperature": args.temperature,
        "margin": args.margin,
        "seed": args.seed,
        "scale_per_layer_init": scale_per_layer,
        "scale_per_layer_final": final_scale,
        "baseline_test_AUC": BASELINE_TEST_AUC,
        "primary_bar_test_AUC": BASELINE_TEST_AUC - 0.01,
        "fallback_bar_test_AUC": BASELINE_TEST_AUC - 0.02,
        "best_epoch_by_val_AUC": best_ep,
        "best_val_AUC": best_val,
        "pre_ft": {"val": pre_val, "test": pre_test, "profile": pre_profile},
        "post_ft": {"val": post_val, "test": post_test, "profile": post_profile},
        "refold": refold_block,
        "final": {
            "val": final_val,
            "test": final_test,
            "profile": final_profile,
            "scale_per_layer": final_scale,
            "test_AUC": final_test["AUC"],
            "test_acc": final_test["acc"],
            "gap_to_baseline_AUC": gap,
            "passes_primary": final_test["AUC"] >= (BASELINE_TEST_AUC - 0.01),
            "passes_fallback": final_test["AUC"] >= (BASELINE_TEST_AUC - 0.02),
            "frac_inside_1_min": min(p["frac_inside_1"] for p in final_profile.values()),
        },
        "training_history": history,
        "checkpoint": ckpt_path,
    }
    out_path = os.path.join(OUT_DIR, f"sweep_ft_deg{args.degree}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")
    print(f"FINAL: deg {args.degree} +FT  test_AUC={final_test['AUC']:.4f} "
          f"(gap={gap:+.4f})  primary={out['final']['passes_primary']} "
          f"fallback={out['final']['passes_fallback']}")


if __name__ == "__main__":
    main()
