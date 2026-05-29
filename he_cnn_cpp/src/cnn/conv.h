// CNN conv-bn primitive — 3x3 conv with bias (BN folded in).
//
// Free-function form: callers pass the CkksContext explicitly. The four
// public entry points (b1 / b2 / b3 / doubling) share a single body; the
// only thing that changes between them is the image width, the output
// channel count, and the on-disk slab indexing (which is baked into the
// slab files by scripts/3_packing/pack_weights.py).

#ifndef HE_CNN_CPP_CNN_CONV_H
#define HE_CNN_CPP_CNN_CONV_H

#include "ckks/CkksContext.h"

#include <cstdint>
#include <string>

// 3x3 kernel tap positions in the order they appear in the on-disk
// weight slab files (top row left-to-right, middle row, bottom row).
enum KernelTap : uint32_t {
    TAP_TL = 0, TAP_T  = 1, TAP_TR = 2,
    TAP_L  = 3, TAP_C  = 4, TAP_R  = 5,
    TAP_BL = 6, TAP_B  = 7, TAP_BR = 8,
    TAP_COUNT = 9,
};

// Same-channel 3x3 conv + folded-in BN. img_width and n_out_channels
// select the block layout:
//
//   block 1: img_width=32, n_out_channels=32
//   block 2: img_width=16, n_out_channels=64
//   block 3: img_width=8,  n_out_channels=128
//
// The layer-doubling variant (block2-conv1, block3-conv1) shares the
// same body — the cyclic-shift indexing required for the half-sparse-
// input case is baked into the on-disk slabs at packing time.
Ctxt conv_block_b1(CkksContext& ctx,
                   const std::string& layer_tag,
                   const Ctxt& encrypted_input);
Ctxt conv_block_b2(CkksContext& ctx,
                   const std::string& layer_tag,
                   const Ctxt& encrypted_input);
Ctxt conv_block_b3(CkksContext& ctx,
                   const std::string& layer_tag,
                   const Ctxt& encrypted_input);
Ctxt conv_doubling(CkksContext& ctx,
                   const std::string& layer_tag,
                   uint32_t img_width,
                   uint32_t n_out_channels,
                   const Ctxt& encrypted_input);

#endif  // HE_CNN_CPP_CNN_CONV_H
