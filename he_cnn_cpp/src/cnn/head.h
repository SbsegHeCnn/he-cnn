// CNN network head — global average pool + fully-connected readout.

#ifndef HE_CNN_CPP_CNN_HEAD_H
#define HE_CNN_CPP_CNN_HEAD_H

#include "ckks/CkksContext.h"

#include <cstdint>

// Global average pool: collapse each `spatial_size`-slot channel block
// to its mean and compact channel c's mean into slot c.
Ctxt global_avg_pool(CkksContext& ctx,
                     uint32_t spatial_size,
                     uint32_t n_channels,
                     const Ctxt& encrypted_input);

// FC + readout. The output is the 2-class logit vector with class 0 at
// slot 0 and class 1 at slot kFcLogit1Slot = 128. The on-disk fc.bin
// layout is re-packed at call time into the class-contiguous layout
// the rotsum step expects.
Ctxt linear_readout(CkksContext& ctx, const Ctxt& encrypted_input);

#endif  // HE_CNN_CPP_CNN_HEAD_H
