// Per-stage gate runners — orchestrate key loading + pipeline execution
// and call into gates.h (the PASS/FAIL gate bodies) to assess each
// stage's output against the float64 NumPy reference. Each `do_*` is a
// CLI mode dispatched from main_debug.cpp.

#ifndef HE_CNN_CPP_RUNNERS_GATES_H
#define HE_CNN_CPP_RUNNERS_GATES_H

// Round-trip smoke test + weight-slab spot-check.
int do_gate_roundtrip();

// Block 1 forward pass + arithmetic gate vs NumPy reference.
int do_gate_block1();

// Block 1 + AvgPool + bootstrap, with key-bundle setup.
int do_gate_block1_pool();

// Blocks 2 and 3 split into two processes.
int do_gate_blocks_23_part1();
int do_gate_blocks_23_part2();

// GAP + FC head — logit precision + argmax preview.
int do_gate_head();

#endif  // HE_CNN_CPP_RUNNERS_GATES_H
