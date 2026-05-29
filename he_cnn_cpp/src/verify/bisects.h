// Per-op bisect runners for hunting numerical divergences against the
// float64 NumPy reference. Each entry point runs img0000 only, decrypts
// every sub-op of its pipeline section, and dumps the result to
// outputs/4_he_bisect/ for the Python side to compare.
//
// These are dispatched from main_debug.cpp's mode table — they exist
// purely to localize the first sub-op that drifts past 1e-5; they're
// not part of the production inference path.

#ifndef HE_CNN_CPP_VERIFY_BISECTS_H
#define HE_CNN_CPP_VERIFY_BISECTS_H

// img0000 only: dump each sub-op of block 1 (conv1, act1, conv2, act2)
// to outputs/4_he_bisect/.
int do_bisect_block1();

// img0000 only: block 1 + AvgPool repack + bootstrap, dumps per sub-op.
int do_bisect_block1_pool();

// img0000 only: block 1 + b12 transition + block 2, per-op decrypt dumps
// + inline diff vs the NumPy reference where one exists. Saves
// img0000_b2_act2.ctxt for `bisect_blocks_23_part2` to load.
int do_bisect_blocks_23_part1();

// img0000 only: load b2_act2 ctxt + b23 transition + block 3, per-op dumps.
int do_bisect_blocks_23_part2();

// img0000 only: same as bisect_blocks_23_part2 but extended through GAP
// + FC + logit readout. Also dumps gap_out / fc_logits.
int do_bisect_head();

#endif  // HE_CNN_CPP_VERIFY_BISECTS_H
