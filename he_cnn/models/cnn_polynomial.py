"""HE-friendly polynomial CNN for PneumoniaMNIST.

Construction:
  * Activation target is ReLU, approximated by a Chebyshev basis polynomial on [-1, 1].
  * Each conv is rescaled so its output lands inside [-1, 1] before the
    polynomial: a per-layer `scale_l` is folded into the conv weights and
    bias the same way BatchNorm's γ / √(σ² + ε) is folded in. The next
    conv absorbs `1 / scale_l` so the network's logits remain (modulo
    polynomial error) identical to the baseline's.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import torch
import torch.nn as nn

from .poly_activation import ChebyshevReLUClenshaw


# Baseline-CNN conv prefix → matching BN prefix. Ordered to match
# `conv_modules()`.
BASELINE_CONV_BN_PAIRS = [
    ("block1.0", "block1.1"),
    ("block1.3", "block1.4"),
    ("block2.0", "block2.1"),
    ("block2.3", "block2.4"),
    ("block3.0", "block3.1"),
]


# Module names of the baseline CNN's ReLUs — used to key the per-layer
# scale dict and to locate the activations during BN-folded weight transfer.
ACTIVATION_KEYS = ["block1.2", "block1.5", "block2.2", "block2.5", "block3.2"]


def fold_conv_bn(conv_w, conv_b, gamma, beta, running_mean, running_var, eps=1e-5):
    """Return (W_new, b_new) for a Conv2d followed by BatchNorm2d in eval mode.

    y_bn = γ · (W·x + b - μ) / √(σ² + ε) + β
         = (γ / √(σ² + ε)) · W · x + γ · (b - μ) / √(σ² + ε) + β
    """
    scale = gamma / np.sqrt(running_var + eps)
    W_new = conv_w * scale.reshape(-1, 1, 1, 1)
    b_new = scale * (conv_b - running_mean) + beta
    return W_new.astype(np.float32), b_new.astype(np.float32)


class PolynomialCNN(nn.Module):
    def __init__(self, scale_per_layer: Mapping[str, float], degree: int = 59,
                 num_classes: int = 2):
        super().__init__()
        for k in ACTIVATION_KEYS:
            if k not in scale_per_layer:
                raise KeyError(f"scale_per_layer missing key {k!r}")
        self.scale_per_layer = {k: float(scale_per_layer[k]) for k in ACTIVATION_KEYS}
        self.degree = int(degree)

        def act():
            return ChebyshevReLUClenshaw(degree=degree, B=1.0)

        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), act(),
            nn.Conv2d(32, 32, 3, padding=1), act(),
            nn.AvgPool2d(2),  # 32 -> 16
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), act(),
            nn.Conv2d(64, 64, 3, padding=1), act(),
            nn.AvgPool2d(2),  # 16 -> 8
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), act(),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap(x).flatten(1)
        return self.classifier(x)

    def conv_modules(self) -> list[nn.Conv2d]:
        return [
            self.block1[0], self.block1[2],
            self.block2[0], self.block2[2],
            self.block3[0],
        ]

    def activation_modules(self) -> list[ChebyshevReLUClenshaw]:
        return [
            self.block1[1], self.block1[3],
            self.block2[1], self.block2[3],
            self.block3[1],
        ]

    @classmethod
    def init_from_baseline(cls, baseline_state_dict: Mapping[str, torch.Tensor],
                           scale_per_layer: Mapping[str, float], degree: int = 59,
                           num_classes: int = 2, bn_eps: float = 1e-5) -> "PolynomialCNN":
        """Build a PolynomialCNN whose pre-activation distribution is
        `scale_l · z_l`.

        Two transforms are composed per conv layer (1, 2), plus a classifier
        adjustment (3):
          1. BN folding (γ, β, μ, σ²) into the preceding Conv2d.
          2. Per-layer scale propagation. With s_0 = 1 (the input is already
             roughly in [-1, 1] from mean=0.5/std=0.5 normalization):
               W'_l = (s_l / s_{l-1}) · W_fold_l
               b'_l = s_l · b_fold_l
             so the conv outputs `s_l · z_l`, the polynomial approximates
             ReLU on [-1, 1], and the next conv's `1/s_l` absorption undoes
             the scaling exactly.
          3. Classifier: W_cls' = W_cls / s_5; bias unchanged. GAP is linear
             so the s_5 factor on the last activation passes through.
        """
        model = cls(scale_per_layer=scale_per_layer, degree=degree,
                    num_classes=num_classes)

        sd = {k: v.detach().cpu().numpy() for k, v in baseline_state_dict.items()}
        convs = model.conv_modules()
        scales = [model.scale_per_layer[k] for k in ACTIVATION_KEYS]
        # s_prev for the first conv is 1.0 — the input image is unscaled.
        prev_scales = [1.0] + scales[:-1]
        assert len(convs) == len(BASELINE_CONV_BN_PAIRS) == len(scales)

        for conv_mod, (conv_pref, bn_pref), s_in, s_out in zip(
                convs, BASELINE_CONV_BN_PAIRS, prev_scales, scales):
            W = sd[f"{conv_pref}.weight"]
            b = sd[f"{conv_pref}.bias"]
            gamma = sd[f"{bn_pref}.weight"]
            beta = sd[f"{bn_pref}.bias"]
            rm = sd[f"{bn_pref}.running_mean"]
            rv = sd[f"{bn_pref}.running_var"]
            W_fold, b_fold = fold_conv_bn(W, b, gamma, beta, rm, rv, eps=bn_eps)
            ratio = s_out / s_in
            W_new = (W_fold * ratio).astype(np.float32)
            b_new = (b_fold * s_out).astype(np.float32)
            with torch.no_grad():
                conv_mod.weight.copy_(torch.from_numpy(W_new))
                conv_mod.bias.copy_(torch.from_numpy(b_new))

        s_last = scales[-1]
        with torch.no_grad():
            W_cls = sd["classifier.1.weight"] / s_last
            b_cls = sd["classifier.1.bias"]
            model.classifier.weight.copy_(torch.from_numpy(W_cls.astype(np.float32)))
            model.classifier.bias.copy_(torch.from_numpy(b_cls.astype(np.float32)))

        return model
