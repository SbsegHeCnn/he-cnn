// Production he_cnn binary: runs encrypted single-image inference
// end-to-end.
//
//   ./he_cnn --input=<path-to-input.ct> --output=<path-to-output.ct>
//
// Reads the client-minted input ciphertext, runs the full encrypted
// forward pass (block1 → b12 → block2 → b23 → block3 → GAP + FC), and
// writes the encrypted logits ciphertext (overwriting if it exists). A
// per-run timing file is dropped next to the output as
// `<output>.timing.txt`. The server never sees plaintexts or sk.
//
// Key generation lives in the separate he_cnn_keygen binary
// (main_keygen.cpp); the numerical-verification gates and per-op bisect
// tools live in he_cnn_debug (main_debug.cpp).
//
// Run from build/. Relative paths in constants.h resolve from there.

#include "runners/inference.h"

#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    try {
        return do_inference(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 3;
    }
}
