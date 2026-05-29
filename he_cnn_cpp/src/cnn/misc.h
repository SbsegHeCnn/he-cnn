// Small CNN primitives that don't belong to conv / pool / head:
//   - cheb_activation: polynomial activation on [-1, 1].
//   - zero_slots_at_or_above: post-bootstrap mask to scrub noise out of
//     the upper-half "zero" region before the next channel-doubling conv.

#ifndef HE_CNN_CPP_CNN_MISC_H
#define HE_CNN_CPP_CNN_MISC_H

#include "ckks/CkksContext.h"

#include <cstdint>

// Chebyshev polynomial activation evaluated on [-1, 1]. The input is
// assumed to already lie in [-1, 1] because the preceding conv absorbed
// the per-layer scale factor.
Ctxt cheb_activation(CkksContext& ctx, const Ctxt& encrypted_input);

// Multiply by an indicator that's 1 in slots [0, prefix_len) and 0
// elsewhere. Used after the boundary-bootstrap to scrub bootstrap-
// introduced noise out of the half-sparse "zero" region that the next
// channel-doubling conv would otherwise pick up via ~0.3-magnitude
// weights. Costs one level.
Ctxt zero_slots_at_or_above(CkksContext& ctx,
                            uint32_t prefix_len,
                            const Ctxt& encrypted_input);

#endif  // HE_CNN_CPP_CNN_MISC_H
