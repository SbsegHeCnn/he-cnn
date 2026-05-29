// Project-wide constants for the he_cnn_cpp pipeline.
//
// Everything here is `inline constexpr` so any number of translation
// units (main.cpp, runners.cpp, gates.cpp, pipeline.cpp) can include
// this header without ODR violations and without forcing each .cpp
// file to re-declare its own copy of the layout.
//
// Three groups:
//   1. On-disk paths — keys, packed inputs, packed weights, reference
//      tensors. All relative to the build/ directory (run binaries from
//      build/).
//   2. Bootstrap slot counts — 16384 for block 1/2 layouts, 8192 for
//      block 2-pool / block 3 layouts.
//   3. Per-block ciphertext layout — channels, img width, spatial
//      (img_width²), used slots (channels × spatial), and full ctxt
//      slot count (used slots padded to the next power of 2 the
//      bootstrap slot count expects).
//
// None of these are intended to be tunable. They are dictated by the
// model architecture (channels & img_width per block) and the OpenFHE
// 1.5.1 bootstrap-precomputation slot counts.

#ifndef HE_CNN_CPP_COMMON_CONSTANTS_H
#define HE_CNN_CPP_COMMON_CONSTANTS_H

#include <cstdint>

// ---------------------------------------------------------------------
// 1. On-disk paths.
// ---------------------------------------------------------------------

// Cryptocontext + secret / public / EvalMult keys.
inline constexpr const char* kKeysDir          = "../keys";
// Client-side (cryptocontext, sk, pk) directory. Source of truth for
// the single key origin: he_cnn_keygen adopts these and derives every
// other key from the same sk, so the client encrypt/decrypt binaries
// and the server's rotation/bootstrap/EvalMult bundles all share one
// (sk, pk) pair.
inline constexpr const char* kClientKeysDir    = "../keys_client";
// Packed inputs, packed weights, rotation-index bundles, Chebyshev coef.
inline constexpr const char* kPackedInputsDir  = "../../outputs/3_he_packed/inputs";
inline constexpr const char* kPackedWeightsDir = "../../outputs/3_he_packed/weights";
inline constexpr const char* kRotationsDir     = "../../outputs/3_he_packed/rotations";
inline constexpr const char* kChebCoefPath     = "../../outputs/3_he_packed/chebyshev_coefficients.bin";

// Rotation-key bundle layout. The rotation keys are split into three
// independently-minted files so each keygen phase can run in its own
// subprocess and free its peak working set (especially the bootstrap
// precomp tables, which OpenFHE 1.5.1 cannot release via the public API)
// by process exit. `load_for_inference` deserializes all three into one
// in-memory EvalAutomorphismKeyMap before any inference op runs.
//
//   * kRotCnnKeyPath       — every CNN rotation index, union of the per-
//                            block .txt files emitted by
//                            scripts/3_packing/generate_rotation_indices.py.
//   * kRotBoot16384KeyPath — bootstrap automorphisms for the 16384-slot
//                            setup (blocks 1 ↔ 2).
//   * kRotBoot8192KeyPath  — bootstrap automorphisms for the 8192-slot
//                            setup (block 2-pool / block 3).
//
// kCnnRotIndicesPath is the on-disk index list (one int per line) the
// CNN-phase keygen feeds to EvalRotateKeyGen.
inline constexpr const char* kCnnRotIndicesPath =
    "../../outputs/3_he_packed/rotations/rot-indices-union.txt";
inline constexpr const char* kRotCnnKeyPath =
    "../keys/rot-cnn.bin";
inline constexpr const char* kRotBoot16384KeyPath =
    "../keys/rot-bootstrap-16384.bin";
inline constexpr const char* kRotBoot8192KeyPath =
    "../keys/rot-bootstrap-8192.bin";

// NumPy reference tensors, consumed by the verification gates.
inline constexpr const char* kBlock1RefDir     = "../../outputs/3_he_packed/inputs/block1_out";
inline constexpr const char* kBlock1PoolRefDir = "../../outputs/3_he_packed/inputs/block1_pool_out";
inline constexpr const char* kBlock2RefDir     = "../../outputs/3_he_packed/inputs/block2_out";
inline constexpr const char* kBlock2PoolRefDir = "../../outputs/3_he_packed/inputs/block2_pool_out";
inline constexpr const char* kBlock3RefDir     = "../../outputs/3_he_packed/inputs/block3_out";
inline constexpr const char* kGapRefDir        = "../../outputs/3_he_packed/inputs/gap_out";
inline constexpr const char* kLogitsRefDir     = "../../outputs/3_he_packed/inputs/logits_ref";

// On-disk handoff dir — gate_blocks_23_part1 (and bisect_blocks_23_part1)
// serialize the b2_act2 ciphertext here so the matching part2 and
// gate_head can pick it up between stages.
inline constexpr const char* kIntermediateDir = "../../outputs/4_he_intermediate";

// Inference output directory (single-image end-to-end). The server
// production binary writes timing files here; the client decrypt
// binary writes the per-image logits.bin (text, 8192 slots) that
// scripts/4_inference/verify_inference.py consumes.
inline constexpr const char* kInferenceDir = "../../outputs/4_inference";

// Encrypted-handoff directory for the split-process inference path:
//   <dir>/img%04d_input.ct   — client encrypt → server inference
//   <dir>/img%04d_logits.ct  — server inference → client decrypt
// The server binaries never touch the plaintext image or the secret
// key, only these ciphertext files.
inline constexpr const char* kCiphertextsDir = "../../outputs/4_he_ciphertexts";

// ---------------------------------------------------------------------
// 2. Bootstrap slot counts.
// ---------------------------------------------------------------------

inline constexpr uint32_t kBlock2BootstrapSlots = 16384;
inline constexpr uint32_t kBlock3BootstrapSlots = 8192;

// ---------------------------------------------------------------------
// 3. Per-block ciphertext layout.
// ---------------------------------------------------------------------

// Layout-dictated. The input ctxt has 32768 slots (block 1's 32 ch × 32×32
// layout); only the first kBlock1Conv1NonZeroLen are non-zero, the rest
// correspond to the 31 zero-padded input channels of the initial conv
// (the input image is single-channel, so 31 of the 32 input-channel
// slabs are all-zero).
inline constexpr uint32_t kInputSlots            = 32768;
inline constexpr uint32_t kBlock1ConvSlabLen     = 32768;
inline constexpr uint32_t kBlock1Conv1NonZeroLen = 1024;

// Block 1: 32 channels × 32×32 = 32768 used slots in a 32768-slot ctxt.
inline constexpr uint32_t kBlock1Channels = 32;
inline constexpr uint32_t kBlock1ImgWidth = 32;
inline constexpr uint32_t kBlock1Spatial  = kBlock1ImgWidth * kBlock1ImgWidth;   // 1024
inline constexpr uint32_t kBlock1OutSlots = kBlock1Channels * kBlock1Spatial;    // 32768

// Block 1-pool: 32 channels × 16×16 = 8192 used in 16384 (half-sparse;
// the second 8192 reserved for block 2-conv1 to fill with doubled channels).
inline constexpr uint32_t kBlock1PoolChannels  = 32;
inline constexpr uint32_t kBlock1PoolImgWidth  = 16;
inline constexpr uint32_t kBlock1PoolSpatial   =
    kBlock1PoolImgWidth * kBlock1PoolImgWidth;                                   // 256
inline constexpr uint32_t kBlock1PoolUsedSlots =
    kBlock1PoolChannels * kBlock1PoolSpatial;                                    // 8192
inline constexpr uint32_t kBlock1PoolCtxtSlots = 16384;

// Block 2: 64 channels × 16×16 = 16384 used in 16384 (dense).
inline constexpr uint32_t kBlock2Channels  = 64;
inline constexpr uint32_t kBlock2ImgWidth  = 16;
inline constexpr uint32_t kBlock2Spatial   = kBlock2ImgWidth * kBlock2ImgWidth;  // 256
inline constexpr uint32_t kBlock2UsedSlots = kBlock2Channels * kBlock2Spatial;   // 16384
inline constexpr uint32_t kBlock2CtxtSlots = 16384;

// Block 2-pool: 64 channels × 8×8 = 4096 used in 8192 (half-sparse).
inline constexpr uint32_t kBlock2PoolChannels  = 64;
inline constexpr uint32_t kBlock2PoolImgWidth  = 8;
inline constexpr uint32_t kBlock2PoolSpatial   =
    kBlock2PoolImgWidth * kBlock2PoolImgWidth;                                   // 64
inline constexpr uint32_t kBlock2PoolUsedSlots =
    kBlock2PoolChannels * kBlock2PoolSpatial;                                    // 4096
inline constexpr uint32_t kBlock2PoolCtxtSlots = 8192;

// Block 3: 128 channels × 8×8 = 8192 used in 8192 (dense).
inline constexpr uint32_t kBlock3Channels  = 128;
inline constexpr uint32_t kBlock3ImgWidth  = 8;
inline constexpr uint32_t kBlock3Spatial   = kBlock3ImgWidth * kBlock3ImgWidth;  // 64
inline constexpr uint32_t kBlock3UsedSlots = kBlock3Channels * kBlock3Spatial;   // 8192
inline constexpr uint32_t kBlock3CtxtSlots = 8192;

// GAP + FC output layout.
inline constexpr uint32_t kGapUsedSlots = 128;        // 128 channel scalars.
inline constexpr uint32_t kFcLogit0Slot = 0;
inline constexpr uint32_t kFcLogit1Slot = 128;

#endif  // HE_CNN_CPP_COMMON_CONSTANTS_H
