// PASS/FAIL verification gates against the float64 NumPy reference.
//
// Each gate runs the same arithmetic the production pipeline runs and
// asserts the worst |decrypt − reference| sits below the documented
// tolerance for that stage. Called by do_gate_* runners in
// runners_gates / runners.cpp, which shape the GATE PASS/FAIL summary
// line from the bool returned here.
//
// Shared formatting and predicates (max_abs_diff, fmt_e, border-slot
// predicates, print_channel_spotcheck) live in gate_helpers.h.
// Bisect / per-op-dump diagnostic tools live in bisects.h.

#ifndef HE_CNN_CPP_VERIFY_GATES_H
#define HE_CNN_CPP_VERIFY_GATES_H

#include "ckks/CkksContext.h"

// Gate (i): round-trip 10 packed inputs encrypt → decrypt, tol 1e-6.
bool gate_roundtrip(CkksContext& ctx);

// Gate (ii): decode one weight slab and check vs the scalar Python printed.
bool gate_weight_spotcheck(CkksContext& ctx);

// Gate (3b): conv1 → act → conv2 → act on 10 images at block 1 layout.
// Partitions error into (a) full-ctxt worst (tol 1e-4) and (b) per-channel
// border-band worst (tol 1e-5). Both must hold on all 10 images.
bool gate_block1(CkksContext& ctx);

#endif  // HE_CNN_CPP_VERIFY_GATES_H
