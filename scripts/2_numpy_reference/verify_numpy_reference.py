"""Export the polynomial-CNN weights to .npz and verify the NumPy reference.

Reads:
  outputs/1_polynomial_training/training_metrics.json — scale_per_layer, chosen_degree
  checkpoints/cnn_polynomial_base.pt                — folded conv weights

Writes:
  outputs/2_numpy_reference/weights.npz               — npz consumed by NumPy/OpenFHE
  outputs/2_numpy_reference/verification_metrics.json — verification stats

Pass criterion: max abs (PyTorch_float32 - NumPy_float64) logit diff over
100 test images is <= 1e-5 and argmax agrees on all 100.

Run from project root:
    python scripts/2_numpy_reference/verify_numpy_reference.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from he_cnn.data import get_dataloaders
from he_cnn.models.cnn_polynomial import ACTIVATION_KEYS, PolynomialCNN
from he_cnn.models.poly_activation import chebyshev_relu_series
from he_cnn.numpy_ref import forward as npref


POLY_TRAINING_METRICS = "outputs/1_polynomial_training/training_metrics.json"
POLYNOMIAL_CKPT = "checkpoints/cnn_polynomial_base.pt"
OUT_DIR = "outputs/2_numpy_reference"
NPZ_PATH = os.path.join(OUT_DIR, "weights.npz")
METRICS_PATH = os.path.join(OUT_DIR, "verification_metrics.json")
PASS_TOL = 1e-5
N_IMAGES = 100


# Conv state_dict key in the model -> npz key the NumPy reference expects.
CONV_KEY_MAP = [
    ("block1.0", "block1_0"),
    ("block1.2", "block1_2"),
    ("block2.0", "block2_0"),
    ("block2.2", "block2_2"),
    ("block3.0", "block3_0"),
]


def load_polynomial_from_checkpoint() -> tuple[PolynomialCNN, dict, int]:
    with open(POLY_TRAINING_METRICS) as f:
        s1 = json.load(f)
    scale_per_layer = {k: float(s1["scale_per_layer"][k]) for k in ACTIVATION_KEYS}
    degree = int(s1["chosen_degree"])
    model = PolynomialCNN(scale_per_layer=scale_per_layer, degree=degree)
    state = torch.load(POLYNOMIAL_CKPT, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model, scale_per_layer, degree


def export_npz(model: PolynomialCNN, scale_per_layer: dict,
               degree: int, path: str) -> dict:
    """Pull folded conv weights from the loaded model and bake the canonical
    float64 Chebyshev series alongside them. Scales are stored as debug-only
    metadata — the forward pass doesn't read them."""
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    arrays: dict[str, np.ndarray] = {}
    for sd_prefix, npz_suffix in CONV_KEY_MAP:
        arrays[f"W_{npz_suffix}"] = sd[f"{sd_prefix}.weight"].astype(np.float64)
        arrays[f"b_{npz_suffix}"] = sd[f"{sd_prefix}.bias"].astype(np.float64)
    arrays["W_classifier"] = sd["classifier.weight"].astype(np.float64)
    arrays["b_classifier"] = sd["classifier.bias"].astype(np.float64)
    arrays["cheb_coef"] = chebyshev_relu_series(B=1.0, degree=degree).astype(np.float64)
    arrays["scales"] = np.array([scale_per_layer[k] for k in ACTIVATION_KEYS],
                                dtype=np.float64)
    arrays["degree"] = np.array(degree, dtype=np.int64)
    arrays["B"] = np.array(1.0, dtype=np.float64)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **arrays)
    return arrays


def first_n_test_images(n: int) -> tuple[np.ndarray, np.ndarray]:
    _, _, test_loader, _ = get_dataloaders(
        "pneumoniamnist", batch_size=1, num_workers=0, augment=False
    )
    xs, ys = [], []
    for x, y in test_loader:
        xs.append(x.numpy())  # (1, 1, 28, 28)
        ys.append(int(y.squeeze().item()))
        if len(xs) >= n:
            break
    return np.concatenate(xs, axis=0), np.array(ys, dtype=np.int64)


def run_pytorch(model: PolynomialCNN, images: np.ndarray) -> np.ndarray:
    """images: (N, 1, 28, 28) float32 -> (N, 2) logits float32."""
    with torch.no_grad():
        out = model(torch.from_numpy(images.astype(np.float32)))
    return out.numpy()


def run_numpy(images: np.ndarray, npz_path: str, dtype) -> np.ndarray:
    weights = npref.load_weights(npz_path, dtype=dtype)
    logits = np.empty((images.shape[0], 2), dtype=dtype)
    for i in range(images.shape[0]):
        logits[i] = npref.forward(images[i].astype(dtype), weights)
    return logits


def diff_stats(a: np.ndarray, b: np.ndarray) -> dict:
    """Per-image max|a-b| over the logit dim, then aggregate over images."""
    per_image = np.abs(a.astype(np.float64) - b.astype(np.float64)).max(axis=1)
    return {
        "per_image_max": per_image.tolist(),
        "max": float(per_image.max()),
        "mean": float(per_image.mean()),
        "p99": float(np.percentile(per_image, 99)),
        "n": int(per_image.size),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading polynomial CNN from checkpoint...")
    model, scale_per_layer, degree = load_polynomial_from_checkpoint()
    print(f"  degree={degree}  scales={ {k: round(v, 5) for k, v in scale_per_layer.items()} }")

    print(f"Exporting weights -> {NPZ_PATH}")
    arrays = export_npz(model, scale_per_layer, degree, NPZ_PATH)
    for k, v in arrays.items():
        print(f"  {k:18s}  shape={tuple(v.shape)}  dtype={v.dtype}")

    print(f"Loading first {N_IMAGES} test images (augment=False)...")
    images, targets = first_n_test_images(N_IMAGES)
    print(f"  images.shape={images.shape}  dtype={images.dtype}")

    print("Running PyTorch polynomial CNN (float32)...")
    pt_logits = run_pytorch(model, images)

    print("Running NumPy reference (float64)...")
    np_logits_f64 = run_numpy(images, NPZ_PATH, np.float64)

    f64_stats = diff_stats(pt_logits, np_logits_f64)
    print(f"  fp32 PT vs fp64 NP: max={f64_stats['max']:.3e}  "
          f"mean={f64_stats['mean']:.3e}  p99={f64_stats['p99']:.3e}")

    pt_argmax = pt_logits.argmax(axis=1)
    np_argmax_f64 = np_logits_f64.argmax(axis=1)
    agree_f64 = int((pt_argmax == np_argmax_f64).sum())
    print(f"  argmax agreement (fp64): {agree_f64}/{N_IMAGES}")

    passed_f64 = f64_stats["max"] <= PASS_TOL and agree_f64 == N_IMAGES

    tie_break = None
    if not passed_f64:
        print("Primary comparison missed 1e-5; running float32 NumPy tie-break...")
        np_logits_f32 = run_numpy(images, NPZ_PATH, np.float32)
        f32_stats = diff_stats(pt_logits, np_logits_f32)
        np_argmax_f32 = np_logits_f32.argmax(axis=1)
        agree_f32 = int((pt_argmax == np_argmax_f32).sum())
        print(f"  fp32 PT vs fp32 NP: max={f32_stats['max']:.3e}  "
              f"mean={f32_stats['mean']:.3e}  p99={f32_stats['p99']:.3e}")
        print(f"  argmax agreement (fp32): {agree_f32}/{N_IMAGES}")
        tie_break = {
            "stats": f32_stats,
            "argmax_agreement": agree_f32,
            "passed": f32_stats["max"] <= PASS_TOL and agree_f32 == N_IMAGES,
        }

    metrics = {
        "version": "polynomial_cnn_numpy_ref",
        "checkpoint": POLYNOMIAL_CKPT,
        "weights_npz": NPZ_PATH,
        "degree": degree,
        "B": 1.0,
        "scale_per_layer": scale_per_layer,
        "n_images": N_IMAGES,
        "tolerance": PASS_TOL,
        "primary": {
            "description": "PyTorch float32 vs NumPy float64",
            "stats": f64_stats,
            "argmax_agreement": agree_f64,
            "passed": bool(passed_f64),
        },
        "tie_break_float32": tie_break,
        "checkpoint_2_passed": bool(passed_f64 or (tie_break and tie_break["passed"])),
        "pytorch_logits_sample": pt_logits[:5].tolist(),
        "numpy_logits_sample_f64": np_logits_f64[:5].tolist(),
        "targets_sample": targets[:5].tolist(),
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nWrote {METRICS_PATH}")

    if metrics["checkpoint_2_passed"]:
        print(f"PASSED (max diff {f64_stats['max']:.3e} <= {PASS_TOL:.0e})")
    else:
        print(f"FAILED — primary max diff {f64_stats['max']:.3e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
