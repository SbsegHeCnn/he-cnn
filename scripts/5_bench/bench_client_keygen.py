"""Drive ``he_cnn_keygen_bench`` to benchmark client-side key generation on
the high-tier client (notebook).

For each phase, the orchestrator runs the C++ binary, captures its
per-iter timings, then emits one combined JSON with host info +
per-phase aggregate stats (min/median/mean/max/stddev).

Iteration model:

  * Cheap phases (keygen, evalmult, encrypt, decrypt): one subprocess
    that internally loops ``--iters=N``.
  * Expensive phases (rot-cnn, boot-16384, boot-8192): N subprocesses
    each with ``--iters=1``. Required because OpenFHE 1.5.1's bootstrap
    precomp tables cannot be released through the public API, and the
    rotation-key state mutates across calls — in-process iteration would
    yield non-representative timings. The C++ binary enforces iters=1
    for these phases.

Usage (from project root):
    python scripts/5_bench/bench_client_keygen.py                    # iters=1, all phases
    python scripts/5_bench/bench_client_keygen.py --iters=3          # 3 iters per phase
    python scripts/5_bench/bench_client_keygen.py --phases=keygen,encrypt

Output:
    outputs/5_bench/client_keygen/<UTC-timestamp>.json
Minimal schema: per-phase per_iter_ms + stats_ms (min/median/mean/max/stddev)
+ peak_rss_kib, plus a top-level host block. The combined JSON is rewritten
after each phase, so progress survives even if a later phase hangs.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASES_DEFAULT = [
    "keygen", "evalmult", "rot-cnn", "boot-16384", "boot-8192",
    "encrypt", "decrypt",
]

# Phases that must run as one subprocess per iter (see module docstring).
SUBPROCESS_ONLY = {"rot-cnn", "boot-16384", "boot-8192"}


def read_host_info() -> dict:
    info = {
        "uname": " ".join(platform.uname()),
        "nproc": os.cpu_count(),
    }
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    info["mem_total_kib"] = int(line.split()[1])
                    break
    except OSError:
        pass
    return info


def aggregate(per_iter_ms: list[float]) -> dict:
    n = len(per_iter_ms)
    sorted_v = sorted(per_iter_ms)
    median = sorted_v[n // 2] if n % 2 else 0.5 * (sorted_v[n // 2 - 1] + sorted_v[n // 2])
    return {
        "min": min(per_iter_ms),
        "median": median,
        "mean": sum(per_iter_ms) / n,
        "max": max(per_iter_ms),
        "stddev": statistics.stdev(per_iter_ms) if n >= 2 else 0.0,
    }


def run_phase(binary: Path, phase: str, iters: int, work_dir: Path) -> dict:
    """Run one phase end-to-end. Returns a dict ready to drop into the
    combined JSON's ``phases`` map."""
    per_iter: list[float] = []
    peak_rss_kib = 0

    if phase in SUBPROCESS_ONLY:
        for i in range(iters):
            out_path = work_dir / f"{phase}.{i}.json"
            cmd = [str(binary), f"--phase={phase}", "--iters=1", f"--out={out_path}"]
            print(f"  [{phase}] iter {i+1}/{iters} starting (subprocess)...", flush=True)
            t0 = time.time()
            subprocess.run(cmd, check=True, cwd=binary.parent)
            print(f"  [{phase}] iter {i+1}/{iters} done in {time.time()-t0:.1f}s wall", flush=True)
            with open(out_path) as f:
                data = json.load(f)
            per_iter.extend(data["per_iter_ms"])
            peak_rss_kib = max(peak_rss_kib, data["peak_rss_kib"])
    else:
        out_path = work_dir / f"{phase}.json"
        cmd = [str(binary), f"--phase={phase}", f"--iters={iters}", f"--out={out_path}"]
        print(f"  [{phase}] running with {iters} in-process iter(s)...", flush=True)
        t0 = time.time()
        subprocess.run(cmd, check=True, cwd=binary.parent)
        print(f"  [{phase}] done in {time.time()-t0:.1f}s wall", flush=True)
        with open(out_path) as f:
            data = json.load(f)
        per_iter = data["per_iter_ms"]
        peak_rss_kib = data["peak_rss_kib"]

    return {
        "per_iter_ms": per_iter,
        "stats_ms": aggregate(per_iter),
        "peak_rss_kib": peak_rss_kib,
    }


def print_summary(combined: dict, wall_seconds: float) -> None:
    print(f"\n=== summary ({wall_seconds:.1f}s wall) ===")
    header = (f"{'phase':<14}  {'iters':>5}  {'min(ms)':>12}  "
              f"{'median(ms)':>12}  {'mean(ms)':>12}  {'max(ms)':>12}  "
              f"{'stddev(ms)':>12}  {'peak_rss(MiB)':>14}")
    print(header)
    print("-" * len(header))
    for ph, r in combined["phases"].items():
        s = r["stats_ms"]
        print(f"{ph:<14}  {len(r['per_iter_ms']):>5}  {s['min']:>12.1f}  "
              f"{s['median']:>12.1f}  {s['mean']:>12.1f}  {s['max']:>12.1f}  "
              f"{s['stddev']:>12.1f}  {r['peak_rss_kib']/1024:>14.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iters", type=int, default=1,
                        help="Iterations per phase (default 1). Applies "
                             "uniformly to every phase.")
    parser.add_argument("--phases", default=",".join(PHASES_DEFAULT),
                        help="Comma-separated phase list. Default: all 7.")
    parser.add_argument("--out-dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / "5_bench" / "client_keygen",
                        help="Directory for the combined JSON output.")
    parser.add_argument("--build-dir", type=Path,
                        default=PROJECT_ROOT / "he_cnn_cpp" / "build",
                        help="Directory holding the he_cnn_keygen_bench binary.")
    args = parser.parse_args()

    binary = args.build_dir / "he_cnn_keygen_bench"
    if not binary.exists():
        sys.exit(f"binary not found: {binary}\n"
                 f"build it first: cd {args.build_dir} && cmake --build . --target he_cnn_keygen_bench")

    phases = [s.strip() for s in args.phases.split(",") if s.strip()]
    for ph in phases:
        if ph not in PHASES_DEFAULT:
            sys.exit(f"unknown phase: {ph!r} (valid: {PHASES_DEFAULT})")
    if args.iters < 1:
        sys.exit(f"--iters must be >= 1, got {args.iters}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    out_path = args.out_dir / f"{timestamp}.json"
    work_dir = Path(tempfile.mkdtemp(prefix="bench_client_keygen_"))

    combined = {
        "host": read_host_info(),
        "phases": {},
    }

    print(f"[bench] iters={args.iters}, phases={phases}")
    print(f"[bench] binary={binary}")
    print(f"[bench] writing to {out_path}", flush=True)

    overall_start = time.time()
    try:
        for phase in phases:
            print(f"\n=== {phase} ===", flush=True)
            result = run_phase(binary, phase, args.iters, work_dir)
            combined["phases"][phase] = result
            # Persist after every phase so a hang in a later phase doesn't
            # destroy the earlier data.
            with open(out_path, "w") as f:
                json.dump(combined, f, indent=2)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    print_summary(combined, time.time() - overall_start)
    print(f"\n[bench] wrote {out_path}")


if __name__ == "__main__":
    main()
