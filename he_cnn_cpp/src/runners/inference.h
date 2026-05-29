// Single-image encrypted-inference runner. Loads the three rotation-key
// bundles once (rot-cnn + boot16384 + boot8192 automorphism keys, all
// resident) and runs the full block1 → block2 → block3 → head pipeline
// in one process. Reads --input=<path> and writes --output=<path>;
// a per-run timing file is dropped at <output>.timing.txt.

#ifndef HE_CNN_CPP_RUNNERS_INFERENCE_H
#define HE_CNN_CPP_RUNNERS_INFERENCE_H

int do_inference(int argc, char** argv);

#endif  // HE_CNN_CPP_RUNNERS_INFERENCE_H
