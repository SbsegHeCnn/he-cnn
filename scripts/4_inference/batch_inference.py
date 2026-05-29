"""Run encrypted inference over a contiguous range of test images.

Drives the local batch-evaluation binary `he_cnn_batch_eval`, which
combines client encrypt + server inference + client decrypt in a single
process. The whole pending range runs as one subprocess — keys (~7s
rotation bundles + bootstrap precomp) load exactly once, and no .ct
files touch disk.

This script is a bench / accuracy-aggregation tool; the production
split-process binaries (he_cnn / he_cnn_client_encrypt /
he_cnn_client_decrypt) remain the artifacts shipped to a real deployment
and stay untouched.

Per image, writes a self-contained JSON to outputs/4_inference/per_image/img{NNNN}.json
(atomic write — safe under Ctrl-C). Re-running skips any image whose JSON
already has `"completed": true`. Mid-batch interruption leaves completed
logits.bin files on disk; the binary's own resume logic (skip if logits.bin
exists) picks up where it left off on the next invocation.

Logs one structured line per image to outputs/4_inference/batch_eval.log.

Aggregate metrics (AUC, accuracy, per-class, worst |Δlogit|) are produced by
`scripts/4_inference/aggregate_inference_results.py`, run on demand at any point.

Prerequisites:
  * `python scripts/2_numpy_reference/compute_reference_auc.py` was run once to populate
    outputs/3_he_packed/inputs/full_logits.npy, full_labels.npy, auc_ref.txt,
    and outputs/3_he_packed/inputs_full/img{NNNN}.npy for every test image.
  * `he_cnn_cpp/keys/` contains the 3 rotation+boot bundles plus
    context/EvalMult; `he_cnn_cpp/keys_client/` holds cryptocontext + pk + sk.
  * `he_cnn_cpp/build/he_cnn_batch_eval` is built.

Usage (from project root):
    python scripts/4_inference/batch_inference.py                  # resume on, full range
    python scripts/4_inference/batch_inference.py --start 0 --end 5
    python scripts/4_inference/batch_inference.py --force-redo     # ignore resume
    python scripts/4_inference/batch_inference.py --reverse        # iterate END-1 → START
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_inference import LOGIT0_SLOT, LOGIT1_SLOT, PARAMS, load_timing

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BINARY_CWD   = PROJECT_ROOT / "he_cnn_cpp" / "build"
BINARY_NAME  = "./he_cnn_batch_eval"

INFERENCE_DIR   = PROJECT_ROOT / "outputs" / "4_inference"
PER_IMAGE_DIR   = INFERENCE_DIR / "per_image"
LOG_PATH        = INFERENCE_DIR / "batch_eval.log"
LOGITS_BIN_FMT  = INFERENCE_DIR / "img{idx:04d}_logits.bin"
PER_IMAGE_TIMING_FMT = INFERENCE_DIR / "img{idx:04d}_timing.txt"

INPUTS_DIR      = PROJECT_ROOT / "outputs" / "3_he_packed" / "inputs"
INPUTS_FULL_DIR = PROJECT_ROOT / "outputs" / "3_he_packed" / "inputs_full"
FULL_LOGITS     = INPUTS_DIR / "full_logits.npy"
FULL_LABELS     = INPUTS_DIR / "full_labels.npy"


def _ts() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def _is_completed(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    return bool(data.get("completed"))


def _stage_input(idx: int) -> None:
    """Ensure outputs/3_he_packed/inputs/img{NNNN}.npy exists (the path the
    client_encrypt binary reads). Copies from inputs_full/ if missing."""
    src = INPUTS_FULL_DIR / f"img{idx:04d}.npy"
    dst = INPUTS_DIR / f"img{idx:04d}.npy"
    if dst.exists():
        return
    if not src.exists():
        raise FileNotFoundError(
            f"missing input pack {src}; run scripts/compute_reference_auc.py first"
        )
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _log_line(line: str, fh) -> None:
    fh.write(line + "\n")
    fh.flush()
    print(line, flush=True)


def _run_batch_eval(start: int, end: int, log_fh, reverse: bool) -> int:
    cmd = [BINARY_NAME, f"--range={start}:{end}"]
    if reverse:
        cmd.append("--reverse")
    return subprocess.run(cmd, cwd=str(BINARY_CWD),
                          stdout=log_fh, stderr=subprocess.STDOUT,
                          check=False).returncode


def _record_image(idx: int, full_logits: np.ndarray,
                  full_labels: np.ndarray) -> dict:
    """Read decrypted logits.bin + per-image timing, write per_image JSON.
    Returns the payload (with completed=False on missing/malformed files)."""
    img_tag = f"img{idx:04d}"
    out_json = PER_IMAGE_DIR / f"{img_tag}.json"
    label = int(full_labels[idx])
    np_logits = [float(full_logits[idx, 0]), float(full_logits[idx, 1])]

    logits_bin = Path(str(LOGITS_BIN_FMT).format(idx=idx))
    if not logits_bin.exists():
        payload = {
            "img_idx": idx, "image": img_tag, "label": label,
            "completed": False, "error": "missing logits.bin",
            "np_logits": np_logits,
        }
        _atomic_write_json(out_json, payload)
        return payload

    decrypted = np.loadtxt(logits_bin)
    if decrypted.size < LOGIT1_SLOT + 1:
        payload = {
            "img_idx": idx, "image": img_tag, "label": label,
            "completed": False,
            "error": f"{logits_bin.name}: size {decrypted.size} < {LOGIT1_SLOT + 1}",
            "np_logits": np_logits,
        }
        _atomic_write_json(out_json, payload)
        return payload

    he0 = float(decrypted[LOGIT0_SLOT])
    he1 = float(decrypted[LOGIT1_SLOT])
    abs_diff = [abs(he0 - np_logits[0]), abs(he1 - np_logits[1])]
    max_abs_diff = max(abs_diff)
    he_pred = int(he1 > he0)
    np_pred = int(np_logits[1] > np_logits[0])

    timing_path = Path(str(PER_IMAGE_TIMING_FMT).format(idx=idx))
    timing_clean: dict[str, float] = {}
    wall_s = 0.0
    if timing_path.exists():
        timing = load_timing(timing_path)
        timing_clean = {k: v for k, v in timing.items()
                        if isinstance(v, (int, float)) and (
                            k.startswith("phase_")
                            or k.endswith("_total_s")
                            or k.endswith("_ms")
                        )}
        wall_s = float(timing.get("full_total_s", 0.0))

    payload = {
        "img_idx": idx,
        "image": img_tag,
        "label": label,
        "completed": True,
        "params": PARAMS,
        "he_logits": [he0, he1],
        "np_logits": np_logits,
        "abs_diff_per_class": abs_diff,
        "max_abs_diff": max_abs_diff,
        "he_pred": he_pred,
        "np_pred": np_pred,
        "he_correct": he_pred == label,
        "np_correct": np_pred == label,
        "argmax_match": he_pred == np_pred,
        "wall_clock_s": wall_s,
        "timing": timing_clean,
    }
    _atomic_write_json(out_json, payload)
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", type=int, default=0,
                    help="first image index (inclusive)")
    ap.add_argument("--end", type=int, default=None,
                    help="last image index (exclusive); default: N_test")
    ap.add_argument("--force-redo", action="store_true",
                    help="ignore existing per-image JSONs and re-run all")
    ap.add_argument("--reverse", action="store_true",
                    help="iterate pending images from END-1 down to START "
                         "(same set; useful for running two workers from "
                         "opposite ends of the range)")
    args = ap.parse_args()

    if not FULL_LOGITS.exists() or not FULL_LABELS.exists():
        print(f"missing {FULL_LOGITS} or {FULL_LABELS}; run "
              "scripts/compute_reference_auc.py first", file=sys.stderr)
        return 2
    if not (BINARY_CWD / BINARY_NAME.lstrip("./")).exists():
        print(f"missing binary at {BINARY_CWD/BINARY_NAME.lstrip('./')}; "
              "build with `cd he_cnn_cpp && mkdir -p build && cd build && "
              "cmake .. && cmake --build . -j`", file=sys.stderr)
        return 2

    full_logits = np.load(FULL_LOGITS)
    full_labels = np.load(FULL_LABELS)
    n_total = int(full_logits.shape[0])
    if full_labels.shape != (n_total,) or full_logits.shape != (n_total, 2):
        print(f"shape mismatch: logits {full_logits.shape}, "
              f"labels {full_labels.shape}", file=sys.stderr)
        return 2

    start = max(0, args.start)
    end   = n_total if args.end is None else min(args.end, n_total)
    if start >= end:
        print(f"empty range [{start}, {end})", file=sys.stderr)
        return 2

    PER_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    INFERENCE_DIR.mkdir(parents=True, exist_ok=True)

    idxs = list(range(start, end))
    if args.force_redo:
        # Wipe stale completion artifacts so the binary actually re-runs.
        for i in idxs:
            Path(str(LOGITS_BIN_FMT).format(idx=i)).unlink(missing_ok=True)
            (PER_IMAGE_DIR / f"img{i:04d}.json").unlink(missing_ok=True)
            Path(str(PER_IMAGE_TIMING_FMT).format(idx=i)).unlink(missing_ok=True)
        idxs_pending = list(idxs)
        n_skipped = 0
    else:
        idxs_pending = [
            i for i in idxs
            if not _is_completed(PER_IMAGE_DIR / f"img{i:04d}.json")
        ]
        n_skipped = len(idxs) - len(idxs_pending)

    if args.reverse:
        idxs_pending.reverse()

    if not idxs_pending:
        print(f"all {len(idxs)} images in [{start}, {end}) are already "
              "complete; nothing to do")
        return 0

    n_done = n_failed = 0
    with open(LOG_PATH, "a", buffering=1) as log_fh:
        _log_line(
            f"\n[{_ts()}] === batch_eval start: range=[{start}, {end}) "
            f"of N={n_total}, pending={len(idxs_pending)} "
            f"skipped={n_skipped} force_redo={args.force_redo} "
            f"reverse={args.reverse} ===",
            log_fh,
        )

        # ---- 1. Stage all input .npy files (encrypt happens in-process) ----
        for idx in idxs_pending:
            _stage_input(idx)

        # ---- 2. Run he_cnn_batch_eval ONCE for the pending range ----
        srv_start = min(idxs_pending)
        srv_end   = max(idxs_pending) + 1
        _log_line(
            f"[{_ts()}] running ./he_cnn_batch_eval --range={srv_start}:{srv_end}"
            f"{' --reverse' if args.reverse else ''} "
            f"(inline encrypt+infer+decrypt; single key load; "
            f"binary's own resume skips existing logits.bin)",
            log_fh,
        )
        t_srv = time.monotonic()
        rc = _run_batch_eval(srv_start, srv_end, log_fh, args.reverse)
        srv_wall = time.monotonic() - t_srv
        _log_line(
            f"[{_ts()}] he_cnn_batch_eval returned rc={rc} after {srv_wall:.0f}s "
            f"({srv_wall / max(len(idxs_pending), 1):.1f}s/img avg)",
            log_fh,
        )
        if rc != 0:
            _log_line(
                f"[{_ts()}] he_cnn_batch_eval FAILED rc={rc}; aborting",
                log_fh,
            )
            return 1

        # ---- 3. Write per-image JSON for each pending idx ----
        t_rec_phase = time.monotonic()
        for k, idx in enumerate(idxs_pending, 1):
            payload = _record_image(idx, full_logits, full_labels)
            if not payload.get("completed"):
                n_failed += 1
                _log_line(
                    f"[{_ts()}] [{k}/{len(idxs_pending)}] img{idx:04d} "
                    f"FAILED ({payload.get('error')})", log_fh,
                )
                continue
            n_done += 1
            _log_line(
                f"[{_ts()}] [{k}/{len(idxs_pending)}] img{idx:04d} "
                f"label={payload['label']} he_pred={payload['he_pred']} "
                f"np_pred={payload['np_pred']} "
                f"max|Δ|={payload['max_abs_diff']:.2e} "
                f"wall={payload['wall_clock_s']:.0f}s  OK",
                log_fh,
            )
        _log_line(
            f"[{_ts()}] record phase done in "
            f"{time.monotonic() - t_rec_phase:.1f}s",
            log_fh,
        )

        _log_line(
            f"[{_ts()}] === batch_eval end: ran={n_done} skipped={n_skipped} "
            f"failed={n_failed} of {end - start} ===\n"
            f"Run `python scripts/4_inference/aggregate_inference_results.py` to refresh "
            f"the summary.",
            log_fh,
        )
    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
