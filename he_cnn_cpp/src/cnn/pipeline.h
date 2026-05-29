// Pure HE forward-pass building blocks for the polynomial CNN.
//
// Each function consumes one ciphertext and returns the next stage of
// the network as another ciphertext. No I/O, no key swapping, no
// diagnostic dumps — the caller (a runner in runners.cpp) is
// responsible for loading the right rotation bundle before each call.
//
// Forward order on one image:
//
//   input → run_block_1_one          → b1_act2
//        → run_b12_transition_one    → b12_out  (avgpool + bootstrap + mask)
//        → run_block_2_one           → b2_act2  (channel-doubling 32→64)
//        → run_b23_transition_one    → b23_out  (avgpool + bootstrap + mask)
//        → run_block_3_one           → b3_act   (channel-doubling 64→128)
//   then GAP + FC are called directly on `b3_act` via the head primitives
//   global_avg_pool / linear_readout — no separate function here.
//
// The convenience wrapper `run_full_pipeline_one` chains all of the
// above plus GAP + FC into one call (with per-phase timing) — used by
// the server inference runner and the inline batch_eval binary.

#ifndef HE_CNN_CPP_CNN_PIPELINE_H
#define HE_CNN_CPP_CNN_PIPELINE_H

#include "ckks/CkksContext.h"

// Block 1: two same-channel (32→32) conv-bn + activation pairs at
// img=32. Caller supplies the already-encrypted input ciphertext
// (encryption is a client-side step in the split-process pipeline).
Ctxt run_block_1_one(CkksContext& ctx, const Ctxt& input);

// Block 1 → block 2 transition: AvgPool (stride 2) + repack into the
// 16384-slot ctxt, bootstrap, then zero the unused upper half so block
// 2's channel-doubling conv doesn't pick up bootstrap noise.
Ctxt run_b12_transition_one(CkksContext& ctx, const Ctxt& b1_act2);

// Block 2: channel-doubling conv (32→64) + bootstrap + activation, then
// same-channel conv (64→64) + bootstrap + activation. With
// `add_pre_avgpool_boot` true, append one extra refresh after the
// final activation — the chain-shrinking placement at deg-27.
Ctxt run_block_2_one(CkksContext& ctx, const Ctxt& b12_out,
                     bool add_pre_avgpool_boot = false);

// Block 2 → block 3 transition: AvgPool (stride 2), bootstrap, mask.
Ctxt run_b23_transition_one(CkksContext& ctx, const Ctxt& b2_act2);

// Block 3: channel-doubling conv (64→128) + bootstrap + activation.
Ctxt run_block_3_one(CkksContext& ctx, const Ctxt& b23_out);

// Per-phase wall-clock breakdown of one forward pass, filled by
// run_full_pipeline_one. Seconds (consistent with the per-image
// timing files written under outputs/4_inference/).
struct PipelinePhaseTiming {
    long long phase_a_block1_s;
    long long phase_b_b12_transition_s;
    long long phase_c_block2_s;
    long long phase_d_b23_transition_s;
    long long phase_e_block3_s;
    long long phase_f_gap_fc_s;
};

// Full encrypted forward pass on one image: block1 → b12 → block2 →
// b23 → block3 → GAP → FC. Caller supplies the already-encrypted input
// ciphertext; the FC output ciphertext is returned. Emits the standard
// per-phase progress lines on std::cout and (if non-null) fills
// `timing` with per-phase seconds.
Ctxt run_full_pipeline_one(CkksContext& ctx,
                           const Ctxt& input_ct,
                           bool add_pre_avgpool_boot,
                           PipelinePhaseTiming* timing);

#endif  // HE_CNN_CPP_CNN_PIPELINE_H
