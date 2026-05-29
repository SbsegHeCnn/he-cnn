#!/usr/bin/env python3
"""Reduce the full he_cnn_inference_bench JSON to the minimal per-primitive
schema used by the OpenFHE primitives cost report.

Input  (from he_cnn_inference_bench --out=...):  full schema with phases,
                                                  layers, ops_breakdown, etc.
Output (this script):                             config + per-primitive
                                                  count/stats + inference
                                                  total only.

Usage:
    python3 scripts/5_bench/openfhe_primitives_report.py \\
        --in /path/to/full_bench.json \\
        --out outputs/5_reports/openfhe_primitives_report/bench_n5.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Internal op_profiler key -> OpenFHE primitive name (final schema).
NAME_MAP = {
    "rotate":              "EvalRotate",
    "fast_rot":            "EvalFastRotation",
    "fast_rot_precompute": "EvalFastRotationPrecompute",
    "mult_ct_pt":          "EvalMult_ct_ptxt",
    "bootstrap":           "EvalBootstrap",
    "chebyshev":           "EvalChebyshevSeries",
}
ORDER = [
    "EvalRotate", "EvalFastRotation", "EvalFastRotationPrecompute",
    "EvalMult_ct_ptxt", "EvalBootstrap", "EvalChebyshevSeries",
]

# Static cryptocontext config — hard-coded to match the production
# settings the bench uses (CkksContext::Settings defaults at the time
# this report was generated). Update if those defaults move.
STATIC_CONFIG = {
    "ring_dim":         65536,
    "security":         "HEStd_128_classic",
    "level_budget":     [3, 3],
    "num_large_digits": 3,
    "scaling_mod_size": 47,
    "first_mod_size":   52,
    "variant":          "F (extra bootstrap before block 2->3 avgpool)",
}


def reduce_stats(stats):
    return {
        "min":    stats["min"],
        "median": stats["median"],
        "mean":   stats["mean"],
        "max":    stats["max"],
        "stddev": stats["stddev"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in",  dest="src",  required=True, type=Path)
    p.add_argument("--out", dest="dst",  required=True, type=Path)
    args = p.parse_args()

    src = json.loads(args.src.read_text())

    primitives = {}
    for internal_key, op_name in NAME_MAP.items():
        ob = src["ops_breakdown"][internal_key]
        primitives[op_name] = {
            "count_per_iter": int(ob["per_iter_count"][0]),
            "stats_ms":       reduce_stats(ob["stats_ms"]),
        }
    primitives = {k: primitives[k] for k in ORDER}

    out = {
        "config": {
            "n_iters": src["config"]["iters"],
            "img_idx": src["config"]["img_idx"],
            **STATIC_CONFIG,
        },
        "primitives":         primitives,
        "inference_total_ms": reduce_stats(src["totals"]["stats_ms"]),
    }
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    args.dst.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.dst}")


if __name__ == "__main__":
    main()
