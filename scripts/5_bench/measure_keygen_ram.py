"""Measure peak RAM (and per-phase breakdown) of ``./he_cnn_keygen``.

Two independent signals are captured per run:

  1. The kernel-tracked per-process peak resident-set size (``VmHWM``)
     read from ``/proc/<pid>/status`` during polling. ``VmHWM`` is
     monotone non-decreasing, so the highest value observed before
     the process exits is the authoritative peak — up to a
     ``poll_interval``-wide blind spot in the final sub-poll window.
     This is per-process, unlike ``getrusage(RUSAGE_CHILDREN)`` which
     would be max-across-all-terminated-children (wrong for --sweep).

  2. A ``VmRSS`` timeseries polled in the same loop. Polling can miss
     sub-interval spikes, but it lets us correlate keygen's
     ``[keygen/<phase>] minting`` / ``[keygen/<phase>] wrote`` stdout
     markers with resident size, and attribute peak RAM per phase
     when running all-in-one.

Usage (from project root):
    python scripts/5_bench/measure_keygen_ram.py                       # all-in-one
    python scripts/5_bench/measure_keygen_ram.py cnn                   # cnn only
    python scripts/5_bench/measure_keygen_ram.py boot16384 --force     # rm rot-bootstrap-16384.bin first
    python scripts/5_bench/measure_keygen_ram.py --json out.json       # also write JSON
    python scripts/5_bench/measure_keygen_ram.py --sweep               # all 4 modes → one JSON

``--force`` deletes the rotation/bootstrap key file(s) the requested
mode would write, so the idempotent binary actually does work rather
than short-circuiting. The cryptocontext + secret/public/EvalMult
triplet are NEVER touched (so the resulting keys remain compatible
with any caller that still trusts the May-20 secret key).

``--sweep`` runs four measurements back-to-back — all-in-one, then
cnn, boot16384, boot8192 individually — each with --force applied to
its own target(s) only. Writes one combined JSON keyed by mode and
prints a comparison table. Useful for capturing the full keygen
memory profile in a single command.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR    = PROJECT_ROOT / "he_cnn_cpp" / "build"
BINARY       = BUILD_DIR / "he_cnn_keygen"
KEYS_DIR     = PROJECT_ROOT / "he_cnn_cpp" / "keys"

PHASE_OUTPUTS = {
    "cnn":       "rot-cnn.bin",
    "boot16384": "rot-bootstrap-16384.bin",
    "boot8192":  "rot-bootstrap-8192.bin",
}

SWEEP_MODES   = ["", "cnn", "boot16384", "boot8192"]
SWEEP_DEFAULT_JSON = PROJECT_ROOT / "outputs" / "5_measurements" / "keygen_ram_sweep.json"

POLL_INTERVAL  = 0.05  # seconds between /proc/<pid>/status reads
PHASE_MARKER   = re.compile(r"\[keygen/(\w+)\]\s+(\w+)")


def files_for_mode(mode: str) -> list[Path]:
    if mode == "":
        return [KEYS_DIR / name for name in PHASE_OUTPUTS.values()]
    return [KEYS_DIR / PHASE_OUTPUTS[mode]]


def read_proc_mem(pid: int) -> tuple[int | None, int | None]:
    """Return (VmRSS, VmHWM) in KiB from /proc/<pid>/status.

    VmHWM is the kernel-tracked high-water mark of resident pages for
    this specific process, monotone non-decreasing. Returns (None, None)
    if /proc/<pid> has already disappeared.
    """
    rss = hwm = None
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1])
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1])
                if rss is not None and hwm is not None:
                    break
    except (FileNotFoundError, ProcessLookupError):
        pass
    return rss, hwm


def fmt_gib(kib: int) -> str:
    return f"{kib / 1024**2:.2f} GiB"


def measure_one(mode: str, force: bool, poll_interval: float) -> dict:
    """Run ``./he_cnn_keygen [mode]`` once, capture peak RSS + timeseries.

    Returns a dict suitable for direct JSON serialization. Also prints a
    per-run summary to stdout. Caller is responsible for choosing
    ``force``; this function does not prompt.
    """
    targets = files_for_mode(mode)
    if force:
        for f in targets:
            if f.exists():
                size_gib = f.stat().st_size / 1024**3
                print(f"[setup] rm {f.relative_to(PROJECT_ROOT)}  ({size_gib:.1f} GiB)")
                f.unlink()
    else:
        present = [f for f in targets if f.exists()]
        if present:
            print(f"[warn] {len(present)} target file(s) already exist; "
                  "keygen will short-circuit. Pass force=True to actually "
                  "re-mint (and measure real cost).")

    # stdbuf -oL forces line buffering on the child's stdout. Without
    # it, std::cout is block-buffered when connected to a pipe (even
    # with std::endl flushes) and phase-marker lines emerge in bursts
    # at unrelated wall times, making per-phase attribution garbage.
    cmd = ["stdbuf", "-oL", str(BINARY)] + ([mode] if mode else [])
    print(f"[run] {' '.join(cmd)}   (cwd={BUILD_DIR.relative_to(PROJECT_ROOT)})")

    wall_start = time.monotonic()
    proc = subprocess.Popen(
        cmd, cwd=BUILD_DIR,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        bufsize=1, text=True,
    )

    timeseries:    list[tuple[float, int]] = []
    events:        list[tuple[float, str]]  = []
    peak_kib       = 0
    last_hwm_poll  = 0.0

    # Stdout reader on its own thread so each line is timestamped at
    # arrival. select() on the raw fd misses data that's already in
    # TextIOWrapper's user-space buffer, which caused phase markers to
    # cluster at drain time instead of print time.
    def reader() -> None:
        for raw in iter(proc.stdout.readline, ''):
            t = time.monotonic() - wall_start
            events.append((t, raw.rstrip()))
            print(f"  [{t:6.2f}s] {events[-1][1]}", flush=True)

    reader_thread = threading.Thread(target=reader, daemon=True)
    reader_thread.start()

    while proc.poll() is None:
        t = time.monotonic() - wall_start
        rss, hwm = read_proc_mem(proc.pid)
        if rss is not None:
            timeseries.append((t, rss))
        if hwm is not None and hwm > peak_kib:
            peak_kib = hwm
            last_hwm_poll = t
        time.sleep(poll_interval)

    reader_thread.join(timeout=2.0)

    wall = time.monotonic() - wall_start
    # peak_kib is the highest VmHWM observed during polling. VmHWM is
    # monotone non-decreasing per process, so the last successful poll
    # is authoritative up to ~poll_interval before exit — any spike in
    # the final sub-poll window is missed. last_hwm_poll tells the
    # caller how close to wall-end the last sample was.

    # Per-phase peak: bracket each phase by its "minting" → "wrote"
    # stdout markers, then take max VmRSS within that bracket.
    phase_peaks:  dict[str, int]   = {}
    phase_starts: dict[str, float] = {}
    for t, line in events:
        m = PHASE_MARKER.search(line)
        if not m:
            continue
        phase, verb = m.group(1), m.group(2)
        if verb == "minting":
            phase_starts[phase] = t
        elif verb == "wrote" and phase in phase_starts:
            t0 = phase_starts.pop(phase)
            # Pad bracket by one poll interval so fast phases (whose
            # minting+wrote markers fall inside a single polling bucket)
            # still get a sample attributed.
            lo, hi = t0 - poll_interval, t + poll_interval
            window = [r for tt, r in timeseries if lo <= tt <= hi]
            if window:
                phase_peaks[phase] = max(window)

    label = mode or "all-in-one"
    print()
    print(f"== {label} ==")
    print(f"  wall:         {wall:6.2f} s")
    print(f"  peak RSS:     {peak_kib:>12,} KiB   ({fmt_gib(peak_kib)})"
          f"   [VmHWM last advanced @ {last_hwm_poll:.2f}s of {wall:.2f}s]")
    if phase_peaks:
        print(f"  per-phase peak VmRSS (from /proc polling @ {int(poll_interval*1000)} ms):")
        for phase, kib in phase_peaks.items():
            print(f"    {phase:10s}  {kib:>12,} KiB   ({fmt_gib(kib)})")
    print(f"  samples:      {len(timeseries)}     exit: {proc.returncode}")

    return {
        "mode":           label,
        "wall_s":         wall,
        "exit":           proc.returncode,
        "peak_rss_kib":   peak_kib,
        "last_hwm_poll":  last_hwm_poll,
        "phase_peaks":    phase_peaks,
        "timeseries":     [{"t": t, "vmrss_kib": r} for t, r in timeseries],
        "events":         [{"t": t, "line": ln} for t, ln in events],
    }


def render_sweep_table(runs: list[dict]) -> str:
    lines = []
    lines.append(f"{'mode':<12}  {'wall':>8}  {'peak RSS':>14}  {'peak':>10}")
    lines.append("-" * 50)
    for r in runs:
        lines.append(
            f"{r['mode']:<12}  {r['wall_s']:>6.2f} s  "
            f"{r['peak_rss_kib']:>10,} KiB  {fmt_gib(r['peak_rss_kib']):>10}"
        )
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "mode", nargs="?", default="",
        choices=["", "cnn", "boot16384", "boot8192"],
        help='keygen mode; "" (default) runs all three phases in one process',
    )
    p.add_argument(
        "--force", action="store_true",
        help="delete the rotation/bootstrap file(s) the chosen mode would "
             "write before running (cryptocontext + secret/public/EvalMult "
             "are never touched)",
    )
    p.add_argument(
        "--sweep", action="store_true",
        help="run all four modes (all-in-one + cnn + boot16384 + boot8192) "
             "with --force, aggregate into one JSON. Overrides positional mode.",
    )
    p.add_argument(
        "--json", dest="json_out", type=Path, default=None,
        help="write a minimal JSON of {mode: peak_rss_kib}. For --sweep, "
             f"defaults to {SWEEP_DEFAULT_JSON.relative_to(PROJECT_ROOT)}.",
    )
    p.add_argument(
        "--poll-ms", type=int, default=int(POLL_INTERVAL * 1000),
        help=f"/proc/<pid>/status poll interval in ms (default {int(POLL_INTERVAL*1000)})",
    )
    args = p.parse_args()
    poll_interval = max(args.poll_ms, 1) / 1000.0

    if not BINARY.is_file():
        print(f"error: {BINARY} not found; build with "
              "`cd he_cnn_cpp && cmake --build build -j`", file=sys.stderr)
        return 1

    if args.sweep:
        if args.mode:
            print(f"error: --sweep ignores the positional mode arg "
                  f"(got '{args.mode}'); drop it.", file=sys.stderr)
            return 2
        runs: list[dict] = []
        worst_exit = 0
        for m in SWEEP_MODES:
            print()
            print(f"========== measuring: {m or 'all-in-one'} ==========")
            r = measure_one(m, force=True, poll_interval=poll_interval)
            runs.append(r)
            worst_exit = max(worst_exit, r["exit"])

        # Minimal: {mode: peak_rss_kib}. Values are KiB (1024 bytes).
        out_path = args.json_out or SWEEP_DEFAULT_JSON
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(
            {r["mode"]: r["peak_rss_kib"] for r in runs}, indent=2,
        ) + "\n")

        print()
        print("========== sweep summary ==========")
        print(render_sweep_table(runs))
        print()
        print(f"wrote {out_path.relative_to(PROJECT_ROOT)}")
        return worst_exit

    result = measure_one(args.mode, force=args.force, poll_interval=poll_interval)

    if args.json_out is not None:
        # Minimal: {mode: peak_rss_kib}. Values are KiB (1024 bytes).
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(
            {result["mode"]: result["peak_rss_kib"]}, indent=2,
        ) + "\n")
        print(f"  wrote {args.json_out.relative_to(PROJECT_ROOT)}")

    return result["exit"]


if __name__ == "__main__":
    sys.exit(main())
