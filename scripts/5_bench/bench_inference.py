"""Drive ``he_cnn_inference_bench`` to benchmark server-side encrypted
inference. Wraps the C++ binary's JSON output with a host info block
and prints a summary table (totals, phases, layers, bootstrap aggregate).

The C++ bench reads an already-encrypted input ciphertext and writes
the encrypted result ciphertext — encryption and decryption are
client-side steps. This driver:

  1. Ensures ``outputs/4_he_ciphertexts/img%04d_input.ct`` exists,
     minting it once via ``he_cnn_client_encrypt`` if missing.
  2. Invokes ``he_cnn_inference_bench`` with ``--iters=N`` so keys load
     only once.
  3. Invokes ``he_cnn_client_decrypt`` on the result ciphertext to
     recover the logits for the JSON sanity block. Skippable when the
     client secret key isn't available on this host.

Usage (from project root):
    python scripts/5_bench/bench_inference.py                    # 1 iter on img 0
    python scripts/5_bench/bench_inference.py --iters=3
    python scripts/5_bench/bench_inference.py --img-idx=42
    python scripts/5_bench/bench_inference.py --skip-decrypt     # no sk on host

Output:
    outputs/5_bench/server_inference/<UTC-timestamp>.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CIPHERTEXTS_DIR = PROJECT_ROOT / "outputs" / "4_he_ciphertexts"
PACKED_INPUTS_DIR = PROJECT_ROOT / "outputs" / "3_he_packed" / "inputs"

LOGIT0_SLOT = 0
LOGIT1_SLOT = 128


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


def ensure_input_ciphertext(*, build_dir: Path, keys_dir: Path,
                            img_idx: int, force: bool) -> Path:
    """Make sure outputs/4_he_ciphertexts/imgNNNN_input.ct exists. Mint it
    via he_cnn_client_encrypt if missing (or if force=True). Returns the
    absolute ciphertext path."""
    ct_path = CIPHERTEXTS_DIR / f"img{img_idx:04d}_input.ct"
    if ct_path.exists() and not force:
        return ct_path

    image_path = PACKED_INPUTS_DIR / f"img{img_idx:04d}.npy"
    if not image_path.exists():
        sys.exit(f"missing image .npy: {image_path}")

    encrypt_binary = build_dir / "he_cnn_client_encrypt"
    if not encrypt_binary.exists():
        sys.exit(f"missing binary {encrypt_binary} — build with: "
                 f"cmake --build {build_dir} --target he_cnn_client_encrypt")

    ct_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(encrypt_binary),
           f"--keys-dir={keys_dir}",
           f"--image={image_path}",
           f"--out={ct_path}"]
    print(f"[encrypt] minting {ct_path}")
    subprocess.run(cmd, check=True, cwd=build_dir)
    return ct_path


def client_decrypt(*, build_dir: Path, keys_dir: Path,
                   ct_path: Path) -> dict | None:
    """Run he_cnn_client_decrypt and return {"logit0", "logit1", "pred"}.
    Returns None if the client decrypt binary or the secret key isn't
    available (e.g. when benchmarking on a server without sk on disk)."""
    decrypt_binary = build_dir / "he_cnn_client_decrypt"
    if not decrypt_binary.exists():
        print(f"[decrypt] skipping — {decrypt_binary} not built",
              file=sys.stderr)
        return None
    sk_path = Path(keys_dir) / "key-secret.bin"
    if not (build_dir / sk_path).exists() and not Path(sk_path).is_absolute():
        # keys_dir is given relative to build_dir
        sk_full = build_dir / sk_path
    else:
        sk_full = sk_path
    if not sk_full.exists():
        print(f"[decrypt] skipping — no secret key at {sk_full}",
              file=sys.stderr)
        return None

    with tempfile.NamedTemporaryFile(prefix="bench_decrypt_",
                                     suffix=".txt", delete=False) as tf:
        out_path = Path(tf.name)
    try:
        cmd = [str(decrypt_binary),
               f"--keys-dir={keys_dir}",
               f"--ciphertext={ct_path}",
               f"--out={out_path}"]
        subprocess.run(cmd, check=True, cwd=build_dir)
        with open(out_path) as f:
            values = [float(line.strip()) for line in f if line.strip()]
        if max(LOGIT0_SLOT, LOGIT1_SLOT) >= len(values):
            print(f"[decrypt] result file has only {len(values)} slots",
                  file=sys.stderr)
            return None
        logit0 = values[LOGIT0_SLOT]
        logit1 = values[LOGIT1_SLOT]
        return {"logit0": logit0,
                "logit1": logit1,
                "pred": 1 if logit1 > logit0 else 0}
    finally:
        out_path.unlink(missing_ok=True)


def print_summary(combined: dict, wall_seconds: float) -> None:
    cfg = combined["config"]
    totals = combined["totals"]
    phases = combined["phases"]
    layers = combined["layers"]

    print(f"\n=== summary ({wall_seconds:.1f}s wall) ===")
    print(f"  config: iters={cfg['iters']}, img_idx={cfg['img_idx']}")
    print(f"  input_ct:  {cfg.get('input_ct', '(?)')}")
    print(f"  output_ct: {cfg.get('output_ct', '(?)')}")
    print(f"  key_load_ms: {combined['key_load_ms']:.1f}  (excluded from totals)")
    print(f"  peak_rss_kib_global: {combined['peak_rss_kib_global']} "
          f"({combined['peak_rss_kib_global']/1024/1024:.2f} GiB)")
    if "logits" in combined:
        print(f"  logits: {combined['logits']}  (from client decrypt)")
    else:
        print("  logits: (not decrypted — client sk not available)")

    s = totals["stats_ms"]
    bs = totals["bootstrap_stats_ms"]
    boot_frac_mean = bs["mean"] / s["mean"] * 100 if s["mean"] > 0 else 0
    print(f"\n  TOTAL per-iter (ms):     min={s['min']:.1f}  median={s['median']:.1f}  "
          f"mean={s['mean']:.1f}  max={s['max']:.1f}  stddev={s['stddev']:.1f}")
    print(f"  BOOTSTRAP per-iter (ms): min={bs['min']:.1f}  median={bs['median']:.1f}  "
          f"mean={bs['mean']:.1f}  max={bs['max']:.1f}  stddev={bs['stddev']:.1f}")
    print(f"  bootstrap fraction of total (mean): {boot_frac_mean:.1f}%")

    def _row(name, per_iter, stats, peak_kib, extra=""):
        return (f"  {name:<24}  {len(per_iter):>4}  "
                f"{stats['min']:>10.1f}  {stats['median']:>10.1f}  "
                f"{stats['mean']:>10.1f}  {stats['max']:>10.1f}  "
                f"{stats['stddev']:>10.1f}  {peak_kib/1024:>10.1f}{extra}")

    header = (f"  {'name':<24}  {'iters':>4}  "
              f"{'min(ms)':>10}  {'median(ms)':>10}  "
              f"{'mean(ms)':>10}  {'max(ms)':>10}  "
              f"{'stddev(ms)':>10}  {'peak_rss(MiB)':>10}")

    print("\n  --- per phase ---")
    print(header)
    for pname, prec in phases.items():
        print(_row(pname, prec["per_iter_ms"], prec["stats_ms"], prec["peak_rss_kib"]))

    print("\n  --- per layer (* = bootstrap) ---")
    print(header)
    for lname, lrec in layers.items():
        marker = " *" if lrec["is_bootstrap"] else ""
        print(_row(lname, lrec["per_iter_ms"], lrec["stats_ms"],
                   lrec["peak_rss_kib"], extra=marker))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iters", type=int, default=1,
                        help="Inferences to run on the chosen image (default 1).")
    parser.add_argument("--img-idx", type=int, default=0,
                        help="Image index to load from outputs/3_he_packed/inputs/imgNNNN.npy.")
    parser.add_argument("--out-dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / "5_bench" / "server_inference",
                        help="Directory for the combined JSON output.")
    parser.add_argument("--build-dir", type=Path,
                        default=PROJECT_ROOT / "he_cnn_cpp" / "build",
                        help="Directory holding the bench/client binaries.")
    parser.add_argument("--client-keys-dir", type=str, default="../keys_client",
                        help="Client keys dir (relative to build/), holds "
                             "cryptocontext.bin + key-public.bin + key-secret.bin.")
    parser.add_argument("--force-reencrypt", action="store_true",
                        help="Re-mint the input ciphertext even if it exists.")
    parser.add_argument("--skip-decrypt", action="store_true",
                        help="Don't invoke he_cnn_client_decrypt after the bench.")
    args = parser.parse_args()

    binary = args.build_dir / "he_cnn_inference_bench"
    if not binary.exists():
        sys.exit(f"binary not found: {binary}\n"
                 f"build it first: cd {args.build_dir} && cmake --build . --target he_cnn_inference_bench")
    if args.iters < 1:
        sys.exit(f"--iters must be >= 1, got {args.iters}")

    # ---- 1) client encrypt (cache-hit if ciphertext already exists) -------
    input_ct = ensure_input_ciphertext(build_dir=args.build_dir,
                                       keys_dir=args.client_keys_dir,
                                       img_idx=args.img_idx,
                                       force=args.force_reencrypt)
    output_ct = CIPHERTEXTS_DIR / f"img{args.img_idx:04d}_logits.ct"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    out_path = args.out_dir / f"{timestamp}.json"

    with tempfile.NamedTemporaryFile(prefix="bench_inference_", suffix=".json",
                                     delete=False) as tf:
        cpp_out = Path(tf.name)

    cmd = [str(binary),
           f"--iters={args.iters}",
           f"--img-idx={args.img_idx}",
           f"--input-ct={input_ct}",
           f"--output-ct={output_ct}",
           f"--out={cpp_out}"]

    print(f"[bench] iters={args.iters}, img_idx={args.img_idx}")
    print(f"[bench] binary={binary}")
    print(f"[bench] writing to {out_path}", flush=True)

    overall_start = time.time()
    # ---- 2) server inference bench ---------------------------------------
    subprocess.run(cmd, check=True, cwd=binary.parent)

    with open(cpp_out) as f:
        combined = json.load(f)
    cpp_out.unlink(missing_ok=True)

    # ---- 3) client decrypt (for the logits sanity block) -----------------
    if not args.skip_decrypt:
        logits = client_decrypt(build_dir=args.build_dir,
                                keys_dir=args.client_keys_dir,
                                ct_path=output_ct)
        if logits is not None:
            combined["logits"] = logits

    combined["host"] = read_host_info()
    # Reorder so host comes first in the dict; json preserves insertion order
    combined = {"host": combined.pop("host"), **combined}

    with open(out_path, "w") as f:
        json.dump(combined, f, indent=2)

    print_summary(combined, time.time() - overall_start)
    print(f"\n[bench] wrote {out_path}")


if __name__ == "__main__":
    main()
