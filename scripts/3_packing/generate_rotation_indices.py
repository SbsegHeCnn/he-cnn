"""Generate rotation-index lists per key bundle.

Writes one JSON file per bundle under outputs/3_he_packed/rotations/. Each
file is consumed by `HEEngine::load_*_keys()` to call
`EvalRotateKeyGen(secretKey, indices)`. This script produces *only* the
index lists — no OpenFHE key generation happens here.

A polynomial CNN without residual / SX / DX splits:

  * Each bundle covers exactly one CNN block (e.g. 32-channel block 1 in
    one ctxt at 32768 slots).
  * The conv rotation set per block is `{±1, ±img_width, -channel_stride}`,
    shifted to this network's img/stride.
  * The downsample bundles include the AvgPool rotations (`{1, img_width}`)
    plus the spatial-halve + slot-shrink set for 32->16 and 16->8.

If an index turns out wrong, the symptom is an
"Eval{Rotate,FastRotation} key for index N missing" runtime error from
OpenFHE — easy to bisect; rebuild this script and re-keygen.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


OUT_DIR = "outputs/3_he_packed/rotations"


# Per-block conv rotation set is `{±1, ±img_width, -channel_stride}`.
BLOCK1 = dict(
    img_width=32,
    channel_stride=1024,
    # 3x3 kernel at img=32: row neighbours ±1, column neighbours ±32.
    conv_kernel=[-32, -1, 1, 32],
    # Cross-channel accumulator in convbn goes rightward by channel_stride
    # after each output-channel iteration: -1024 (rotate "downwards" to
    # bring the next channel block into slot 0).
    cross_channel=[-1024],
)

BLOCK2 = dict(
    img_width=16,
    channel_stride=256,
    conv_kernel=[-16, -1, 1, 16],
    cross_channel=[-256],
)

BLOCK3 = dict(
    img_width=8,
    channel_stride=64,
    conv_kernel=[-8, -1, 1, 8],
    cross_channel=[-64],
)


# Downsample bundles. `compact_then_repack` is the spatial-halve +
# slot-shrink set for the 1024->256 and 256->64 cases. We additionally
# need {1, img_width} for the explicit AvgPool stage that this network has.
#
# Derivations (1024->256, img 32->16, 32 channels):
#   Within-row compact: {1, 2, 4, 8}
#   Row collect step:   64 - 16 = 48   (per row iteration)
#   Channel compact:    -(1024 - 256) = -768
#   Realign:            (1024 - 256) * 32 = 24576
#   Final fan/clip:     -8192
#
# Derivations (256->64, img 16->8, 64 channels):
#   Within-row compact: {1, 2, 4}      (one fewer level than 32->16.)
#   Row collect step:   32 - 8 = 24
#   Channel compact:    -(256 - 64) = -192
#   Realign:            (256 - 64) * 64 = 12288
#   Final fan/clip:     -4096

BLOCK1_TO_2_DOWNSAMPLE = dict(
    img_in=32, img_out=16,
    avgpool=[1, 32],            # AvgPool stride-2 on 32x32
    compact_then_repack=[1, 2, 4, 8, 48, -768, 24576, -8192],
)

BLOCK2_TO_3_DOWNSAMPLE = dict(
    img_in=16, img_out=8,
    avgpool=[1, 16],            # AvgPool stride-2 on 16x16
    compact_then_repack=[1, 2, 4, 24, -192, 12288, -4096],
)

# GAP + FC rotation set, split across three phases:
#
#   (1) GAP rotsum within each 8x8=64-slot channel block: {1, 2, 4, 8, 16, 32}.
#   (2) GAP channel compaction (channel c's scalar at slot c*spatial → slot c).
#       Mirrors the channel-compaction loop in avgpool_downsample:
#         ch_rot = -(spatial - 1)         = -63  (per-iteration rotate)
#         realign = (spatial - 1) * C     = 8064 (post-loop align)
#         fan_rot = -(C * compacted)      = -128 (3-rotation fan/clip)
#       For block 3: spatial=64, C=128, compacted=1.
#   (3) FC `repeat(in, 2)` + class-contiguous fc.bin mult + rotsum_padded.
#       Repeat uses -128 (re-uses GAP fan_rot — same key). The
#       rotsum_padded over [0..256) with stride 1, doublings 7 deep, sums
#       each 128-slot block: {1, 2, 4, 8, 16, 32, 64}.
#       Class-contiguous fc.bin layout: slot c = W[0,c], slot 128+c = W[1,c]
#       for c in [0..128), zeros elsewhere — see C++ HEEngine::fc().
#       Output: slot 0 = logit[0], slot 128 = logit[1].
#
# fc.bin is re-packed at load time from its disk layout
# (`W.T.reshape(-1)`, alternating-class per channel) into a class-
# contiguous 8192-slot ptxt — see HEEngine::fc(). That keeps the
# rotation set down to {64, 128}.
FINAL = dict(
    gap_rotsum=[1, 2, 4, 8, 16, 32],
    gap_compact=[-63, 8064, -128],
    fc=[64, 128],
)


def collect(*pieces) -> list[int]:
    """Union of integer rotation indices, sorted, deduped, zeros removed."""
    seen: set[int] = set()
    for piece in pieces:
        for x in piece:
            if x != 0:
                seen.add(int(x))
    return sorted(seen)


def build_bundles() -> dict[str, dict]:
    bundles: dict[str, dict] = {}

    bundles["rot-block1"] = dict(
        description="block1 apply_conv_bn_32 kernel + cross-channel accumulator",
        provenance="conv set `{1,-1,32,-32,-1024}`",
        rotations=collect(BLOCK1["conv_kernel"], BLOCK1["cross_channel"]),
    )

    bundles["rot-block1-to-2-downsample"] = dict(
        description="AvgPool 32->16 (stride 2) + spatial repack + slot shrink "
                    "(32768 used slots -> 8192 used in 16384-slot ctxt)",
        provenance="downsample 1024to256. AvgPool keys added because this "
                   "network uses a separate AvgPool layer (rather than "
                   "folding the pool into a stride-2 conv).",
        rotations=collect(BLOCK1_TO_2_DOWNSAMPLE["avgpool"],
                          BLOCK1_TO_2_DOWNSAMPLE["compact_then_repack"]),
    )

    bundles["rot-block2"] = dict(
        description="block2 apply_conv_bn_16 kernel + cross-channel accumulator",
        provenance="conv set `{1,-1,16,-16,-256}`",
        rotations=collect(BLOCK2["conv_kernel"], BLOCK2["cross_channel"]),
    )

    bundles["rot-block2-to-3-downsample"] = dict(
        description="AvgPool 16->8 (stride 2) + spatial repack + slot shrink "
                    "(16384 used slots -> 4096 used in 8192-slot ctxt)",
        provenance="downsample 256to64.",
        rotations=collect(BLOCK2_TO_3_DOWNSAMPLE["avgpool"],
                          BLOCK2_TO_3_DOWNSAMPLE["compact_then_repack"]),
    )

    bundles["rot-block3"] = dict(
        description="block3 apply_conv_bn_8 kernel + cross-channel accumulator",
        provenance="conv set `{1,-1,8,-8,-64}`",
        rotations=collect(BLOCK3["conv_kernel"], BLOCK3["cross_channel"]),
    )

    bundles["rot-final"] = dict(
        description="GAP rotsum + channel compaction (slot c*64 → slot c) + "
                    "FC repeat + 128-block rotsum_padded",
        provenance="Compaction indices (-63, 8064, -128) mirror "
                   "avgpool_downsample's channel loop; FC repeat re-uses "
                   "the -128 key; rotsum_padded uses {1,2,4,8,16,32,64} "
                   "for the 128-block sum. Compact GAP keeps the readout "
                   "consistent with the on-disk fc.bin export.",
        rotations=collect(FINAL["gap_rotsum"], FINAL["gap_compact"], FINAL["fc"]),
    )

    return bundles


def write(bundles: dict[str, dict], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name, payload in bundles.items():
        path = os.path.join(out_dir, f"{name}.json")
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        # Also write a plain text index list (one int per line) so the
        # C++ loader can use the same `load_csv_doubles` pattern as the
        # weight slabs — keeps a JSON parser off the C++ dependency list.
        txt_path = os.path.join(out_dir, f"{name}.txt")
        with open(txt_path, "w") as f:
            for r in payload["rotations"]:
                f.write(f"{r}\n")
        print(f"  {name:32s}: {len(payload['rotations']):>3d} rotations  -> {path}")
        print(f"  {' ':32s}  rotations={payload['rotations']}")

    # rot-indices-union.txt: sorted set-union of every bundle's indices.
    # Consumed by the keygen binary (he_cnn_cpp/src/runners/keygen.cpp).
    union = sorted({r for payload in bundles.values() for r in payload["rotations"]})
    union_txt = os.path.join(out_dir, "rot-indices-union.txt")
    with open(union_txt, "w") as f:
        for r in union:
            f.write(f"{r}\n")
    print(f"  {'rot-indices-union':32s}: {len(union):>3d} rotations  -> {union_txt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DIR)
    args = ap.parse_args()
    bundles = build_bundles()
    print(f"writing rotation-index bundles to {args.out}/")
    write(bundles, args.out)
    print("done.")


if __name__ == "__main__":
    main()
