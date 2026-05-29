"""Chebyshev-basis polynomial approximation of ReLU as a PyTorch module.

Coefficients are baked in as a buffer (not learnable): the interval B is
fixed at construction.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from numpy.polynomial import Chebyshev


def chebyshev_relu_series(B: float, degree: int) -> np.ndarray:
    """Chebyshev-basis coefficients (low to high) of ReLU on [-B, B].

    Returned as a length-(degree+1) array c with f(x) ≈ Σ_k c_k T_k(x/B)
    in the standard numpy.polynomial.Chebyshev convention. Pair with a
    Clenshaw evaluator — monomial form is numerically unusable past
    degree ~30 in float32.
    """
    if B <= 0:
        raise ValueError(f"B must be positive, got {B}")
    cheb = Chebyshev.interpolate(lambda x: np.maximum(0.0, x), degree, domain=[-B, B])
    return cheb.coef.astype(np.float64)


def chebyshev_series_error(B: float, degree: int, n_samples: int = 10_001) -> dict:
    """Max/mean abs error of the Chebyshev-basis polynomial vs true ReLU on [-B, B]."""
    coef = chebyshev_relu_series(B, degree)
    xs = np.linspace(-B, B, n_samples)
    cheb = Chebyshev(coef, domain=[-B, B])
    err = np.abs(np.maximum(0.0, xs) - cheb(xs))
    return {
        "B": float(B),
        "degree": int(degree),
        "coeffs": coef.tolist(),
        "max_abs_err": float(err.max()),
        "mean_abs_err": float(err.mean()),
    }


class ChebyshevReLUClenshaw(nn.Module):
    """Pure-ReLU Chebyshev approximation on [-B, B] evaluated via Clenshaw.

    Stores coefficients in the Chebyshev basis (not monomial) so float32
    evaluation stays stable at high degrees. The polynomial CNN uses
    B=1.0 and folds a per-layer scale into the preceding Conv2d's
    weights/bias, so the polynomial input always lands inside [-1, 1].
    """

    def __init__(self, degree: int, B: float = 1.0):
        super().__init__()
        self.degree = int(degree)
        self.B = float(B)
        coef = chebyshev_relu_series(self.B, self.degree).astype(np.float32)
        self.register_buffer("coef", torch.from_numpy(coef))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x if self.B == 1.0 else x / self.B
        c = self.coef
        n = self.degree
        if n == 0:
            return c[0].expand_as(x).clone()
        if n == 1:
            return c[0] + c[1] * u
        two_u = 2.0 * u
        b_kp2 = torch.zeros_like(x)
        b_kp1 = c[n].expand_as(x).clone()
        for k in range(n - 1, 0, -1):
            b_k = c[k] + two_u * b_kp1 - b_kp2
            b_kp2 = b_kp1
            b_kp1 = b_k
        return c[0] + u * b_kp1 - b_kp2

    def extra_repr(self) -> str:
        return f"degree={self.degree}, B={self.B}, basis=chebyshev"
