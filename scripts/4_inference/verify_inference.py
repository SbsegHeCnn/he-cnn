"""Verify encrypted inference — compare HE-decrypted logits to the
polynomial-CNN NumPy reference.

By default operates on image 0 (img0000). Pass --img-idx N to verify a
different image. Two upstream paths produce the per-image logits files
this script picks up by name:

  * single-host all-in-one (dev/eval):
        ./he_cnn_batch_eval --range=N:N+1
  * three-binary production split:
        ./he_cnn_client_encrypt --image=imgNNNN.npy --out=imgNNNN_input.ct
        ./he_cnn               --input=imgNNNN_input.ct --output=imgNNNN_logits.ct
        ./he_cnn_client_decrypt --ciphertext=imgNNNN_logits.ct \
                                --out=outputs/4_inference/imgNNNN_logits.bin

Reads:
  outputs/4_inference/img{NNNN}_logits.bin             (one float per line, 8192 slots)
  outputs/3_he_packed/inputs/logits_ref/img{NNNN}.npy  (2-element NumPy reference)
  outputs/4_inference/img{NNNN}_timing.txt             (per-image timing dropped by
                                                      he_cnn_batch_eval; key value
                                                      per line — optional, skipped
                                                      if absent)

Writes:
  outputs/4_inference/inference_img{NNNN}.json — params + per-class |Δlogit|
                                               + argmax agreement + wall
                                               clock + passed/failed.

Pass criterion:
  max |HE_logit - NP_logit| <= 2e-2  AND  argmax(HE) == argmax(NP)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

INFERENCE_DIR = Path("outputs/4_inference")
LOGITS_REF_DIR = Path("outputs/3_he_packed/inputs/logits_ref")

# FC layout from he_cnn_cpp/src/constants.h (kFcLogit0Slot / kFcLogit1Slot).
LOGIT0_SLOT = 0
LOGIT1_SLOT = 128

# Chosen CKKS configuration — mirrors the current CkksContext::Settings
# defaults in he_cnn_cpp/src/ckks/CkksContext.h.
PARAMS = {
    "variant": "deg-27 polynomial CNN with an extra pre-b23-avgpool bootstrap",
    "mult_depth": 25,
    "levels_before_bootstrap": 13,
    "level_budget": [3, 3],
    "scaling_mod_size": 47,
    "first_mod_size": 52,
    "ring_dim": 65536,
    "batch_size": 32768,
    "secret_key_dist": "SPARSE_TERNARY",
    "scaling_technique": "FLEXIBLEAUTO",
    "security_level": "HEStd_128_classic",
    "polynomial_degree": 27,
    "bootstrap_count_per_image": 6,
    "extra_boot_placement": "between block2-act2 and b23-avgpool",
}
GATE_VALUE = 2e-2


def load_timing(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    out: dict[str, float] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        k, _, v = line.partition(" ")
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = v  # type: ignore[assignment]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--img-idx", type=int, default=0,
        help="image index to verify (default 0). Must match the index used "
             "to mint outputs/4_inference/img{NNNN}_logits.bin (via "
             "./he_cnn_batch_eval --range=N:N+1, or the "
             "client_encrypt/he_cnn/client_decrypt split).",
    )
    args = parser.parse_args()
    if args.img_idx < 0:
        print(f"--img-idx must be non-negative, got {args.img_idx}",
              file=sys.stderr)
        return 2
    img_tag = f"img{args.img_idx:04d}"
    logits_bin = INFERENCE_DIR / f"{img_tag}_logits.bin"
    logits_ref = LOGITS_REF_DIR / f"{img_tag}.npy"
    out_json = INFERENCE_DIR / f"inference_{img_tag}.json"

    if not logits_bin.exists():
        print(f"missing {logits_bin}; run "
              f"./he_cnn_batch_eval --range={args.img_idx}:{args.img_idx + 1} "
              f"first (or the client_encrypt/he_cnn/client_decrypt split for "
              f"the production three-binary path)",
              file=sys.stderr)
        return 2
    if not logits_ref.exists():
        print(f"missing {logits_ref}; regenerate with "
              f"scripts/3_packing/generate_head_reference.py",
              file=sys.stderr)
        return 2

    decrypted = np.loadtxt(logits_bin)
    if decrypted.size < LOGIT1_SLOT + 1:
        print(f"{logits_bin}: size {decrypted.size} < {LOGIT1_SLOT + 1}",
              file=sys.stderr)
        return 2
    he = np.array([decrypted[LOGIT0_SLOT], decrypted[LOGIT1_SLOT]])

    np_ref = np.load(logits_ref)
    if np_ref.shape != (2,):
        print(f"{logits_ref}: shape {np_ref.shape} != (2,)", file=sys.stderr)
        return 2

    diffs = np.abs(he - np_ref)
    max_diff = float(diffs.max())
    he_pred = int(he[1] > he[0])
    np_pred = int(np_ref[1] > np_ref[0])
    argmax_match = he_pred == np_pred

    passed = (max_diff <= GATE_VALUE) and argmax_match

    timing = load_timing(INFERENCE_DIR / f"{img_tag}_timing.txt")
    total_s = float(timing.get("full_total_s", 0.0))

    result = {
        "image": img_tag,
        "img_idx": args.img_idx,
        "passed": passed,
        "gate_value": GATE_VALUE,
        "gate_note": ("2e-2 tolerance accounts for the worst observed |Δ| "
                      "of an FC logit through the GAP+FC head after the "
                      "deg-27 polynomial pipeline (~1.99e-2)."),
        "params": PARAMS,
        "he_logits": [float(he[0]), float(he[1])],
        "np_logits": [float(np_ref[0]), float(np_ref[1])],
        "abs_diff_per_class": [float(diffs[0]), float(diffs[1])],
        "max_abs_diff": max_diff,
        "he_pred": he_pred,
        "np_pred": np_pred,
        "argmax_match": argmax_match,
        "wall_clock_total_s": total_s,
        "wall_clock_per_phase_s": {
            k: v for k, v in timing.items() if k.startswith("phase_")
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2) + "\n")

    print(f"image: {img_tag}")
    print(f"HE logits = [{he[0]:+.6f}, {he[1]:+.6f}]  pred={he_pred}")
    print(f"NP logits = [{np_ref[0]:+.6f}, {np_ref[1]:+.6f}]  pred={np_pred}")
    print(f"|Δ| per class = [{diffs[0]:.3e}, {diffs[1]:.3e}]"
          f"  max={max_diff:.3e}  gate={GATE_VALUE:.0e}")
    print(f"argmax match: {argmax_match}")
    if total_s > 0:
        print(f"wall clock total: {total_s:.0f} s ({total_s / 60:.1f} min)")
    print(f"wrote {out_json}")
    print(f"\n=== inference verify ({img_tag}): {'PASS' if passed else 'FAIL'} ===")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
