// CNN AvgPool + spatial repack into the next block's slot layout.
//
// One public entry point: pool_repack_stride2. Internally it's a
// four-stage pipeline (2x2 pool, within-row compact, row collect,
// channel compact) — all stages are file-static implementation
// details.

#ifndef HE_CNN_CPP_CNN_POOL_H
#define HE_CNN_CPP_CNN_POOL_H

#include "ckks/CkksContext.h"

#include <cstdint>

// AvgPool stride 2 followed by the spatial repack into the next block's
// slot layout. Returns a ciphertext whose slot count has been resized
// to 2 * n_channels * (img_width/2)^2 (the doubling accommodates the
// next block's channel-doubling conv writing into the upper half).
Ctxt pool_repack_stride2(CkksContext& ctx,
                         uint32_t src_img_width,
                         uint32_t src_channel_stride,
                         uint32_t n_channels,
                         const Ctxt& encrypted_input);

#endif  // HE_CNN_CPP_CNN_POOL_H
