"""Aggregate completed per-image JSONs from the batch encrypted-inference run
into a single summary.

Reads:
  outputs/4_inference/per_image/img*.json     — written by batch_inference.py
  outputs/3_he_packed/inputs/auc_ref.txt      — NumPy reference AUC over the full
                                              test set (written by
                                              compute_reference_auc.py)
  outputs/3_he_packed/inputs/full_labels.npy  — ground-truth labels
  outputs/3_he_packed/inputs/full_logits.npy  — NumPy reference logits per image

Writes:
  outputs/4_inference/batch_eval_summary.json — the full aggregate.

Prints a compact human-readable table to stdout. Safe to run any time during
the batch — it ignores in-progress images (those without "completed": true).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "2_numpy_reference"))
from compute_reference_auc import compute_auc_trapezoidal  # noqa: E402

INFERENCE_DIR = PROJECT_ROOT / "outputs" / "4_inference"
PER_IMAGE_DIR = INFERENCE_DIR / "per_image"
SUMMARY_PATH  = INFERENCE_DIR / "batch_eval_summary.json"

FULL_LABELS_PATH = PROJECT_ROOT / "outputs" / "3_he_packed" / "inputs" / "full_labels.npy"
FULL_LOGITS_PATH = PROJECT_ROOT / "outputs" / "3_he_packed" / "inputs" / "full_logits.npy"
AUC_REF_PATH     = PROJECT_ROOT / "outputs" / "3_he_packed" / "inputs" / "auc_ref.txt"


def _roc_auc(labels: np.ndarray, scores: np.ndarray) -> tuple[float, str]:
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(labels, scores)), "sklearn"
    except Exception:
        return compute_auc_trapezoidal(scores, labels), "trapezoidal-fallback"


def _load_per_image() -> list[dict]:
    if not PER_IMAGE_DIR.exists():
        return []
    out = []
    for p in sorted(PER_IMAGE_DIR.glob("img*.json")):
        try:
            data = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if data.get("completed"):
            out.append(data)
    return out


def _parse_auc_ref() -> float | None:
    if not AUC_REF_PATH.exists():
        return None
    first = AUC_REF_PATH.read_text().splitlines()[0].strip()
    try:
        return float(first)
    except ValueError:
        return None


def _percentile(arr: np.ndarray, q: float) -> float:
    if arr.size == 0:
        return float("nan")
    return float(np.percentile(arr, q))


def _argmax_of(arr: np.ndarray, indices: np.ndarray) -> tuple[float, int]:
    """Return (max value, the original img_idx at which it occurred)."""
    if arr.size == 0:
        return float("nan"), -1
    i = int(np.argmax(arr))
    return float(arr[i]), int(indices[i])


def main() -> int:
    entries = _load_per_image()
    n_completed = len(entries)
    if n_completed == 0:
        print(f"No completed per-image JSONs in {PER_IMAGE_DIR}. Nothing to "
              "aggregate.", file=sys.stderr)
        return 1

    img_idx_arr = np.array([e["img_idx"] for e in entries], dtype=np.int64)
    labels      = np.array([e["label"]   for e in entries], dtype=np.int64)
    he_logits   = np.array([e["he_logits"] for e in entries], dtype=np.float64)
    np_logits   = np.array([e["np_logits"] for e in entries], dtype=np.float64)
    abs_diff    = np.array([e["abs_diff_per_class"] for e in entries], dtype=np.float64)
    he_pred     = np.array([e["he_pred"] for e in entries], dtype=np.int64)
    np_pred     = np.array([e["np_pred"] for e in entries], dtype=np.int64)
    walls       = np.array([e["wall_clock_s"] for e in entries], dtype=np.float64)

    # Optional sanity vs full_labels.npy / full_logits.npy (don't fail —
    # just note any drift).
    drift_count = 0
    if FULL_LABELS_PATH.exists() and FULL_LOGITS_PATH.exists():
        full_labels = np.load(FULL_LABELS_PATH)
        full_logits = np.load(FULL_LOGITS_PATH)
        for i, idx in enumerate(img_idx_arr):
            if idx >= full_labels.shape[0]:
                drift_count += 1
                continue
            if int(full_labels[idx]) != int(labels[i]):
                drift_count += 1
            if not np.allclose(full_logits[idx], np_logits[i], atol=1e-9):
                drift_count += 1

    # ---------- HE-side metrics ----------
    he_correct = (he_pred == labels)
    accuracy_he = float(he_correct.mean())
    he_scores = he_logits[:, 1] - he_logits[:, 0]
    auc_he, auc_src = _roc_auc(labels, he_scores)

    # ---------- NumPy reference (on the same subset of images) ----------
    np_correct = (np_pred == labels)
    accuracy_np = float(np_correct.mean())
    np_scores = np_logits[:, 1] - np_logits[:, 0]
    auc_np_subset, _ = _roc_auc(labels, np_scores)
    auc_np_full = _parse_auc_ref()

    # ---------- Per-class accuracy (split by ground-truth label) ----------
    per_class = {}
    for c in (0, 1):
        mask = (labels == c)
        support = int(mask.sum())
        per_class[str(c)] = {
            "support": support,
            "he_accuracy": float(he_correct[mask].mean()) if support else float("nan"),
            "np_accuracy": float(np_correct[mask].mean()) if support else float("nan"),
        }

    # ---------- Confusion matrix (HE prediction vs label) ----------
    # Positive class is 1 (pneumonia).
    tp = int(((he_pred == 1) & (labels == 1)).sum())
    fp = int(((he_pred == 1) & (labels == 0)).sum())
    tn = int(((he_pred == 0) & (labels == 0)).sum())
    fn = int(((he_pred == 0) & (labels == 1)).sum())
    eps = 1e-12
    precision_1 = tp / (tp + fp + eps)
    recall_1    = tp / (tp + fn + eps)
    f1_1        = 2 * precision_1 * recall_1 / (precision_1 + recall_1 + eps)
    precision_0 = tn / (tn + fn + eps)
    recall_0    = tn / (tn + fp + eps)
    f1_0        = 2 * precision_0 * recall_0 / (precision_0 + recall_0 + eps)

    # ---------- Worst-case logit errors ----------
    max_abs_diff_per_image = abs_diff.max(axis=1)
    overall_worst, overall_worst_idx = _argmax_of(max_abs_diff_per_image,
                                                  img_idx_arr)
    worst_logit0, worst_logit0_idx = _argmax_of(abs_diff[:, 0], img_idx_arr)
    worst_logit1, worst_logit1_idx = _argmax_of(abs_diff[:, 1], img_idx_arr)

    # Per-class (split by ground-truth label): worst |Δ| of the entire logit
    # vector for the images of that class.
    per_class_worst = {}
    for c in (0, 1):
        mask = (labels == c)
        if mask.sum() == 0:
            per_class_worst[str(c)] = {"worst_max_abs_diff": float("nan"),
                                       "img_idx": -1}
            continue
        worst_v, worst_i = _argmax_of(max_abs_diff_per_image[mask],
                                      img_idx_arr[mask])
        per_class_worst[str(c)] = {"worst_max_abs_diff": worst_v,
                                   "img_idx": worst_i}

    # ---------- Argmax-agreement rate (HE vs NumPy ref) ----------
    argmax_agreement = float((he_pred == np_pred).mean())

    summary = {
        "n_completed": n_completed,
        "n_total_test_set": int(np.load(FULL_LABELS_PATH).shape[0])
            if FULL_LABELS_PATH.exists() else None,
        "drift_vs_full_logits_labels": drift_count,

        "auc_he":                 auc_he,
        "auc_np_subset":          auc_np_subset,
        "auc_np_full_testset":    auc_np_full,
        "auc_drop_np_minus_he":   (auc_np_subset - auc_he),
        "auc_source":             auc_src,

        "accuracy_he":            accuracy_he,
        "accuracy_np":            accuracy_np,
        "accuracy_drop_np_minus_he": (accuracy_np - accuracy_he),
        "argmax_agreement_he_vs_np": argmax_agreement,

        "per_class":              per_class,
        "confusion_matrix": {
            "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        },
        "precision_recall_f1": {
            "class_0": {"precision": precision_0, "recall": recall_0, "f1": f1_0},
            "class_1": {"precision": precision_1, "recall": recall_1, "f1": f1_1},
        },

        "logit_error": {
            "worst_overall": {"max_abs_diff": overall_worst,
                              "img_idx": overall_worst_idx},
            "worst_logit0":  {"abs_diff":     worst_logit0,
                              "img_idx":     worst_logit0_idx},
            "worst_logit1":  {"abs_diff":     worst_logit1,
                              "img_idx":     worst_logit1_idx},
            "per_class_worst": per_class_worst,
            "max_abs_diff_distribution": {
                "mean":   float(max_abs_diff_per_image.mean()),
                "median": float(np.median(max_abs_diff_per_image)),
                "p95":    _percentile(max_abs_diff_per_image, 95),
                "p99":    _percentile(max_abs_diff_per_image, 99),
                "max":    float(max_abs_diff_per_image.max()),
            },
        },

        "timing_s": {
            "total":  float(walls.sum()),
            "mean":   float(walls.mean()),
            "median": float(np.median(walls)),
            "min":    float(walls.min()),
            "max":    float(walls.max()),
        },
    }

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n")

    # ---------- Human-readable table ----------
    print(f"\n=== batch_eval_summary  (n_completed={n_completed}"
          f"{'/' + str(summary['n_total_test_set']) if summary['n_total_test_set'] else ''}) ===")
    if drift_count:
        print(f"  [warn] {drift_count} images drift vs full_labels/full_logits — investigate")
    print(f"  HE   AUC  = {auc_he:.6f}   ({auc_src})")
    print(f"  NP   AUC  = {auc_np_subset:.6f}   (same subset)")
    if auc_np_full is not None:
        print(f"  NP   AUC  = {auc_np_full:.6f}   (full test set, from auc_ref.txt)")
    print(f"  AUC drop  = {summary['auc_drop_np_minus_he']:+.6f}  (NP - HE)")
    print(f"  Accuracy HE = {accuracy_he:.4f}    NP = {accuracy_np:.4f}")
    print(f"  Accuracy drop = {summary['accuracy_drop_np_minus_he']:+.4f}  (NP - HE)")
    print(f"  Argmax agreement HE-vs-NP = {argmax_agreement:.4f}")
    print(f"  Per-class accuracy:")
    for c in ("0", "1"):
        pc = per_class[c]
        print(f"    class {c} (support={pc['support']:4d}):  "
              f"HE={pc['he_accuracy']:.4f}   NP={pc['np_accuracy']:.4f}")
    print(f"  Confusion (positive=1):  TP={tp}  FP={fp}  TN={tn}  FN={fn}")
    print(f"  Precision/Recall/F1  class 1: "
          f"{precision_1:.4f} / {recall_1:.4f} / {f1_1:.4f}")
    print(f"  Precision/Recall/F1  class 0: "
          f"{precision_0:.4f} / {recall_0:.4f} / {f1_0:.4f}")
    print(f"  Worst |Δlogit| overall  = {overall_worst:.3e}  (img{overall_worst_idx:04d})")
    print(f"  Worst |Δ| on logit[0]   = {worst_logit0:.3e}  (img{worst_logit0_idx:04d})")
    print(f"  Worst |Δ| on logit[1]   = {worst_logit1:.3e}  (img{worst_logit1_idx:04d})")
    dist = summary["logit_error"]["max_abs_diff_distribution"]
    print(f"  max|Δ| distribution:    mean={dist['mean']:.3e}  "
          f"median={dist['median']:.3e}  p95={dist['p95']:.3e}  "
          f"p99={dist['p99']:.3e}")
    print(f"  Timing per image:       mean={summary['timing_s']['mean']:.0f}s  "
          f"median={summary['timing_s']['median']:.0f}s  "
          f"min={summary['timing_s']['min']:.0f}s  "
          f"max={summary['timing_s']['max']:.0f}s")
    print(f"  Total wall:             {summary['timing_s']['total']:.0f} s "
          f"({summary['timing_s']['total']/3600:.1f} h)")
    print(f"\n  wrote {SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
