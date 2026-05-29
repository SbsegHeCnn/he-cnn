"""Generate Markdown tables from a server-inference benchmark JSON.

Reads a JSON produced by ``scripts/5_bench/bench_inference.py`` and emits seven
GitHub-flavored Markdown tables ready to paste into the article:

  1. Host info
  2. Headline (totals + bootstrap fraction + peak RAM + key load)
  3. Per phase (A-F)
  4. Per layer (with type column and bootstrap marker)
  5. Aggregate by operation type (Bootstrapping / Convolution / …)
  6. Convolution breakdown (per-conv rows + sum row)
  7. Bootstrap breakdown (per-bootstrap rows + sum row)

Times are reported in seconds with 3 decimals (so 0.009 s and 25.604 s
both render cleanly in the same column). RAM in GiB. Percentages
relative to the total inference mean.

Usage (from project root):
    python scripts/5_bench/bench_inference_report.py
        # picks the most recent JSON in outputs/5_bench/server_inference/,
        # writes a .md sibling, and echoes to stdout
    python scripts/5_bench/bench_inference_report.py path/to/bench.json
    python scripts/5_bench/bench_inference_report.py --no-write  # stdout only
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = PROJECT_ROOT / "outputs" / "5_bench" / "server_inference"

# Map layer name → article-ready display type. Falls back to pattern
# matching for the per-block layers (b1c1, b1a1, etc.). Terms follow
# FHE-CNN literature conventions: "Bootstrapping", "Activation function",
# "Global average pool", "Fully connected".
LAYER_TYPE = {
    "gap": "Global average pool",
    "fc":  "Fully connected",
}

# Article-ready per-layer labels. Used by the per-type breakdown tables
# (Convolution / Bootstrap) when the reader wants a descriptive label
# rather than the internal code. The Per-layer inventory table still
# uses the raw code (in backticks) for cross-referencing with the JSON.
# Layers not in this dict fall back to the code-styled identifier.
LAYER_LABELS = {
    # Convolutions — shown as: "Block N — conv M (Cin→Cout ch @ HxW)"
    "b1c1": "Block 1 — conv 1 (32→32 ch @ 32×32)",
    "b1c2": "Block 1 — conv 2 (32→32 ch @ 32×32)",
    "b2c1": "Block 2 — conv 1 (32→64 ch @ 16×16)",
    "b2c2": "Block 2 — conv 2 (64→64 ch @ 16×16)",
    "b3c1": "Block 3 — conv 1 (64→128 ch @ 8×8)",
}


def layer_label(name: str) -> str:
    """Article-ready label for a layer, falling back to the raw code in
    backticks when no friendly label is registered."""
    if name in LAYER_LABELS:
        return LAYER_LABELS[name]
    return f"`{name}`"


def layer_type(name: str, is_bootstrap: bool) -> str:
    if is_bootstrap:
        return "Bootstrapping"
    if name in LAYER_TYPE:
        return LAYER_TYPE[name]
    if name.endswith("_pool"):
        return "Average pool + repack"
    if name.endswith("_mask"):
        return "Slot masking"
    # Pattern: b{N}{op}{...}  where op = 'c' (conv) or 'a' (activation).
    # Examples: b1c1, b1c2, b2c1, b3c1 → convolution;
    #           b1a1, b2a2, b3a       → activation function.
    if len(name) >= 3 and name[0] == "b" and name[1].isdigit():
        op = name[2]
        if op == "c":
            return "Convolution"
        if op == "a":
            return "Activation function"
    return "Other"


def s(ms: float) -> str:
    return f"{ms / 1000:.3f}"


def gib(kib: int) -> str:
    return f"{kib / 1024 / 1024:.2f}"


def pct(part_ms: float, total_ms: float) -> str:
    if total_ms <= 0:
        return "—"
    return f"{part_ms / total_ms * 100:.1f}%"


def aggregate_stats(per_iter_ms: list[float]) -> dict:
    n = len(per_iter_ms)
    if n == 0:
        return {"min": 0.0, "median": 0.0, "mean": 0.0, "max": 0.0, "stddev": 0.0}
    sorted_v = sorted(per_iter_ms)
    median = sorted_v[n // 2] if n % 2 else 0.5 * (sorted_v[n // 2 - 1] + sorted_v[n // 2])
    return {
        "min":    min(per_iter_ms),
        "median": median,
        "mean":   sum(per_iter_ms) / n,
        "max":    max(per_iter_ms),
        "stddev": statistics.stdev(per_iter_ms) if n >= 2 else 0.0,
    }


def emit_host_table(host: dict) -> list[str]:
    out = ["## Host", ""]
    out.append("| Field | Value |")
    out.append("|---|---|")
    out.append(f"| CPU | {host.get('cpu_model', '?')} |")
    out.append(f"| Threads (nproc) | {host.get('nproc', '?')} |")
    mem_kib = host.get("mem_total_kib")
    if mem_kib:
        out.append(f"| RAM | {gib(mem_kib)} GiB |")
    out.append(f"| Kernel | {host.get('uname', '?')} |")
    out.append("")
    return out


def emit_headline_table(cfg: dict, totals: dict, key_load_ms: float,
                        peak_rss_kib_global: int,
                        logits: dict | None) -> list[str]:
    s_t = totals["stats_ms"]
    s_b = totals["bootstrap_stats_ms"]
    boot_frac = s_b["mean"] / s_t["mean"] * 100 if s_t["mean"] > 0 else 0
    out = ["## Headline", ""]
    out.append("| Metric | Value |")
    out.append("|---|---|")
    out.append(f"| Iterations | {cfg['iters']} |")
    out.append(f"| Image index | {cfg['img_idx']} |")
    if "input_ct" in cfg:
        out.append(f"| Input ciphertext | `{cfg['input_ct']}` |")
    if "output_ct" in cfg:
        out.append(f"| Output ciphertext | `{cfg['output_ct']}` |")
    out.append(f"| Total inference (mean) | **{s(s_t['mean'])} s** |")
    out.append(f"| Total inference (median) | {s(s_t['median'])} s |")
    out.append(f"| Total inference (min / max) | {s(s_t['min'])} s / {s(s_t['max'])} s |")
    out.append(f"| Total inference (stddev) | {s(s_t['stddev'])} s |")
    out.append(f"| Bootstrap total (mean) | **{s(s_b['mean'])} s** |")
    out.append(f"| Bootstrap fraction of total | **{boot_frac:.1f}%** |")
    out.append(f"| Peak RAM (global VmHWM) | **{gib(peak_rss_kib_global)} GiB** |")
    out.append(f"| Key load (one-shot, excluded from totals) | {s(key_load_ms)} s |")
    if logits is not None:
        out.append(
            f"| Logits (last iter) | [{logits['logit0']:+.4f}, "
            f"{logits['logit1']:+.4f}] → pred {logits['pred']} |"
        )
    out.append("")
    return out


def emit_phase_table(phases: dict, total_mean_ms: float) -> list[str]:
    out = ["## Per phase", ""]
    out.append("| Phase | Mean (s) | Median (s) | Min (s) | Max (s) | Stddev (s) | % of total | Peak RAM (GiB) |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for pname, prec in phases.items():
        st = prec["stats_ms"]
        out.append(
            f"| {pname} | {s(st['mean'])} | {s(st['median'])} | "
            f"{s(st['min'])} | {s(st['max'])} | {s(st['stddev'])} | "
            f"{pct(st['mean'], total_mean_ms)} | {gib(prec['peak_rss_kib'])} |"
        )
    out.append("")
    return out


def emit_layer_table(layers: dict, total_mean_ms: float) -> list[str]:
    out = ["## Per layer", ""]
    out.append("Bootstrap layers are marked with **★**.")
    out.append("")
    out.append("| Layer | Type | Mean (s) | Median (s) | Min (s) | Max (s) | Stddev (s) | % of total | Peak RAM (GiB) |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for lname, lrec in layers.items():
        st = lrec["stats_ms"]
        is_boot = lrec["is_bootstrap"]
        tname = layer_type(lname, is_boot)
        marker = " ★" if is_boot else ""
        out.append(
            f"| `{lname}`{marker} | {tname} | {s(st['mean'])} | {s(st['median'])} | "
            f"{s(st['min'])} | {s(st['max'])} | {s(st['stddev'])} | "
            f"{pct(st['mean'], total_mean_ms)} | "
            f"{gib(lrec['peak_rss_kib'])} |"
        )
    out.append("")
    return out


def emit_type_aggregate_table(layers: dict, totals_stats: dict) -> list[str]:
    """For each operation type, sum the per-iter timings of every layer of
    that type → a per-iter aggregate series, then compute stats on that
    series. Gives the article-relevant "all bootstraps", "all convs",
    "all activations" totals in one table, with the actual total
    inference time as the last row for reference."""
    total_mean_ms = totals_stats["mean"]
    # type → list of layers' per_iter_ms lists
    by_type: dict[str, list[list[float]]] = {}
    iters = 0
    for name, rec in layers.items():
        t = layer_type(name, rec["is_bootstrap"])
        by_type.setdefault(t, []).append(rec["per_iter_ms"])
        iters = max(iters, len(rec["per_iter_ms"]))

    rows = []
    for t, per_layer_lists in by_type.items():
        # per_iter_sum[i] = sum over all layers of that type at iter i
        per_iter_sum = [
            sum(lst[i] for lst in per_layer_lists)
            for i in range(iters)
        ]
        rows.append({
            "type":  t,
            "count": len(per_layer_lists),
            "stats": aggregate_stats(per_iter_sum),
        })
    rows.sort(key=lambda r: -r["stats"]["mean"])

    out = ["## Aggregate by operation type", ""]
    out.append("Sum of all layers of each type, per inference. "
               "Sorted by mean descending.")
    out.append("")
    out.append("| Type | Layers | Mean (s) | Median (s) | Min (s) | Max (s) | Stddev (s) | % of total |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        st = r["stats"]
        out.append(
            f"| {r['type']} | {r['count']} | {s(st['mean'])} | "
            f"{s(st['median'])} | {s(st['min'])} | {s(st['max'])} | "
            f"{s(st['stddev'])} | "
            f"{pct(st['mean'], total_mean_ms)} |"
        )
    # Total inference time as the reference row — this is the actual
    # wall-clock total per iter (from totals.stats_ms), not the sum of
    # the rows above, which omits inter-layer overhead.
    out.append(
        f"| **Total inference** | — | **{s(totals_stats['mean'])}** | "
        f"**{s(totals_stats['median'])}** | **{s(totals_stats['min'])}** | "
        f"**{s(totals_stats['max'])}** | **{s(totals_stats['stddev'])}** | "
        f"**100.0%** |"
    )
    out.append("")
    return out


def emit_type_breakdown_table(layers: dict, total_mean_ms: float,
                              type_filter: str, header_singular: str,
                              header_plural: str) -> list[str]:
    """Per-layer rows for every layer whose ``layer_type()`` equals
    ``type_filter``, followed by a bold sum row. Both the per-row stats
    and the sum row's stats are computed from the layer per_iter_ms in
    this JSON — no reliance on pre-computed totals — so this works for
    any operation type uniformly."""
    matching = [(n, r) for n, r in layers.items()
                if layer_type(n, r["is_bootstrap"]) == type_filter]
    if not matching:
        return []

    iters = max(len(r["per_iter_ms"]) for _, r in matching)
    per_iter_sum = [
        sum(r["per_iter_ms"][i] for _, r in matching)
        for i in range(iters)
    ]
    sum_stats = aggregate_stats(per_iter_sum)

    out = [f"## {header_singular} breakdown", ""]
    out.append(f"| {header_singular} | Mean (s) | Median (s) | Min (s) | "
               f"Max (s) | Stddev (s) | % of total |")
    out.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, rec in matching:
        st = rec["stats_ms"]
        out.append(
            f"| {layer_label(name)} | {s(st['mean'])} | {s(st['median'])} | "
            f"{s(st['min'])} | {s(st['max'])} | {s(st['stddev'])} | "
            f"{pct(st['mean'], total_mean_ms)} |"
        )
    out.append(
        f"| **Sum (all {header_plural})** | **{s(sum_stats['mean'])}** | "
        f"**{s(sum_stats['median'])}** | **{s(sum_stats['min'])}** | "
        f"**{s(sum_stats['max'])}** | **{s(sum_stats['stddev'])}** | "
        f"**{pct(sum_stats['mean'], total_mean_ms)}** |"
    )
    out.append("")
    return out


def build_report(data: dict, source_path: Path) -> str:
    cfg = data["config"]
    totals = data["totals"]
    total_mean_ms = totals["stats_ms"]["mean"]

    lines: list[str] = []
    lines.append(f"# Server inference benchmark")
    lines.append("")
    lines.append(f"_Source: `{source_path.name}`_")
    lines.append("")

    lines += emit_host_table(data.get("host", {}))
    lines += emit_headline_table(
        cfg, totals,
        data["key_load_ms"],
        data["peak_rss_kib_global"],
        data.get("logits"),
    )
    lines += emit_phase_table(data["phases"], total_mean_ms)
    lines += emit_layer_table(data["layers"], total_mean_ms)
    lines += emit_type_aggregate_table(data["layers"], totals["stats_ms"])
    lines += emit_type_breakdown_table(
        data["layers"], total_mean_ms,
        type_filter="Convolution",
        header_singular="Convolution",
        header_plural="convolutions",
    )
    lines += emit_type_breakdown_table(
        data["layers"], total_mean_ms,
        type_filter="Bootstrapping",
        header_singular="Bootstrap",
        header_plural="bootstraps",
    )
    return "\n".join(lines)


def pick_latest_json(directory: Path) -> Path:
    if not directory.is_dir():
        sys.exit(f"no benchmark directory found at {directory} — run "
                 f"scripts/5_bench/bench_inference.py first")
    candidates = sorted(directory.glob("*.json"))
    if not candidates:
        sys.exit(f"no JSON files in {directory} — run "
                 f"scripts/5_bench/bench_inference.py first")
    return candidates[-1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json_path", nargs="?", type=Path,
                   help="Path to a bench JSON. If omitted, picks the most "
                        f"recent JSON in {DEFAULT_DIR.relative_to(PROJECT_ROOT)}.")
    p.add_argument("--no-write", action="store_true",
                   help="Don't write the .md sibling file; only print to stdout.")
    p.add_argument("--out", type=Path,
                   help="Explicit .md output path. Default: same basename as "
                        "the JSON, with .md extension.")
    args = p.parse_args()

    json_path = args.json_path or pick_latest_json(DEFAULT_DIR)
    if not json_path.exists():
        sys.exit(f"not found: {json_path}")

    with open(json_path) as f:
        data = json.load(f)

    report = build_report(data, json_path)
    print(report)

    if not args.no_write:
        out_path = args.out or json_path.with_suffix(".md")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report)
        print(f"\n[report] wrote {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
