"""Pure-NumPy forward pass for PolynomialCNN.

The PolynomialCNN checkpoint already has BN folded into the preceding
Conv2d and the per-layer scale `s_l` folded into the conv weights/bias,
so this module only needs five ops: Conv2d (no flip, padding=1),
AvgPool2d(2), AdaptiveAvgPool2d(1), Linear, and a single
Chebyshev-basis polynomial activation on [-1, 1] (B=1).

Everything runs in float64 by default. Pass `dtype=np.float32` for the
tie-break comparison against PyTorch float32.
"""

from __future__ import annotations

import numpy as np


# ---------- ops ----------

def clenshaw_chebyshev(x: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Evaluate Σ_k coef[k] · T_k(x) by Clenshaw recurrence (B=1, so u = x).

    Mirrors ChebyshevReLUClenshaw.forward in poly_activation.py.
    """
    n = coef.shape[0] - 1
    if n == 0:
        return np.full_like(x, coef[0])
    if n == 1:
        return coef[0] + coef[1] * x
    two_x = 2.0 * x
    b_kp2 = np.zeros_like(x)
    b_kp1 = np.full_like(x, coef[n])
    for k in range(n - 1, 0, -1):
        b_k = coef[k] + two_x * b_kp1 - b_kp2
        b_kp2 = b_kp1
        b_kp1 = b_k
    return coef[0] + x * b_kp1 - b_kp2


def conv2d(x: np.ndarray, W: np.ndarray, b: np.ndarray, padding: int = 1) -> np.ndarray:
    """Cross-correlation with bias (matches torch.nn.Conv2d, no kernel flip).

    x: (C_in, H, W) -> out: (C_out, H_out, W_out) with the same dtype as x.
    Stride 1 only — sufficient for PolynomialCNN, which uses AvgPool
    for downsampling.
    """
    C_out, C_in_w, kH, kW = W.shape
    C_in, H, W_in = x.shape
    if C_in != C_in_w:
        raise ValueError(f"conv2d: x channels {C_in} != W in-channels {C_in_w}")
    if padding > 0:
        xp = np.pad(x, ((0, 0), (padding, padding), (padding, padding)))
    else:
        xp = x
    H_out = xp.shape[1] - kH + 1
    W_out = xp.shape[2] - kW + 1
    # Build im2col tensor (C_in, kH, kW, H_out, W_out) via shifted views.
    cols = np.empty((C_in, kH, kW, H_out, W_out), dtype=x.dtype)
    for i in range(kH):
        for j in range(kW):
            cols[:, i, j, :, :] = xp[:, i:i + H_out, j:j + W_out]
    out = np.einsum("ocij,cijhw->ohw", W, cols, optimize=True)
    return out + b[:, None, None]


def avg_pool2x2(x: np.ndarray) -> np.ndarray:
    """Non-overlapping 2x2 mean pool. x: (C, H, W) with H, W even."""
    C, H, W = x.shape
    if H % 2 or W % 2:
        raise ValueError(f"avg_pool2x2 expects even H, W; got ({H}, {W})")
    return x.reshape(C, H // 2, 2, W // 2, 2).mean(axis=(2, 4))


def adaptive_avg_pool1(x: np.ndarray) -> np.ndarray:
    """Spatial mean to (C,). x: (C, H, W)."""
    return x.mean(axis=(-2, -1))


def linear(x: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """W @ x + b. x: (in,), W: (out, in), b: (out,)."""
    return W @ x + b


# ---------- model ----------

CONV_KEYS = [
    ("W_block1_0", "b_block1_0"),
    ("W_block1_2", "b_block1_2"),
    ("W_block2_0", "b_block2_0"),
    ("W_block2_2", "b_block2_2"),
    ("W_block3_0", "b_block3_0"),
]


def load_weights(npz_path: str, dtype=np.float64) -> dict:
    """Load the polynomial CNN's exported .npz and cast arrays to `dtype`
    for the forward pass."""
    with np.load(npz_path) as z:
        weights = {k: z[k] for k in z.files}
    cast_keys = [k for pair in CONV_KEYS for k in pair] + [
        "W_classifier", "b_classifier", "cheb_coef",
    ]
    for k in cast_keys:
        weights[k] = weights[k].astype(dtype, copy=False)
    return weights


def forward(image: np.ndarray, weights: dict) -> np.ndarray:
    """Run one image through PolynomialCNN.

    Returns logits (num_classes,) in the same dtype as the cast weights.
    Block structure mirrors PolynomialCNN:
      block1: conv -> cheb -> conv -> cheb -> avgpool
      block2: conv -> cheb -> conv -> cheb -> avgpool
      block3: conv -> cheb
      gap -> classifier
    """
    if image.ndim == 2:
        image = image[None, :, :]
    elif image.ndim != 3 or image.shape[0] != 1:
        raise ValueError(f"forward expects (1, 32, 32); got {image.shape}")

    dtype = weights["W_block1_0"].dtype
    x = image.astype(dtype, copy=False)
    coef = weights["cheb_coef"]

    # block1
    x = conv2d(x, weights["W_block1_0"], weights["b_block1_0"])
    x = clenshaw_chebyshev(x, coef)
    x = conv2d(x, weights["W_block1_2"], weights["b_block1_2"])
    x = clenshaw_chebyshev(x, coef)
    x = avg_pool2x2(x)

    # block2
    x = conv2d(x, weights["W_block2_0"], weights["b_block2_0"])
    x = clenshaw_chebyshev(x, coef)
    x = conv2d(x, weights["W_block2_2"], weights["b_block2_2"])
    x = clenshaw_chebyshev(x, coef)
    x = avg_pool2x2(x)

    # block3
    x = conv2d(x, weights["W_block3_0"], weights["b_block3_0"])
    x = clenshaw_chebyshev(x, coef)

    # head
    x = adaptive_avg_pool1(x)
    return linear(x, weights["W_classifier"], weights["b_classifier"])
