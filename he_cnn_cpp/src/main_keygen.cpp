// Standalone keygen binary for the OpenFHE port.
//
// Mints the cryptocontext, the (secret, public, EvalMult) key triplet,
// and the three rotation-key bundles consumed by `./he_cnn` and
// `./he_cnn_debug`:
//
//   * rot-cnn.bin              — CNN rotation indices
//   * rot-bootstrap-16384.bin  — bootstrap automorphisms, 16384 slots
//   * rot-bootstrap-8192.bin   — bootstrap automorphisms, 8192 slots
//
// Invoked with no argument, mints all three phases in this process
// (fastest on hosts with ≥ 32 GB RAM). Invoked with a phase name as the
// first argv, mints only that phase and exits — the only way to release
// the bootstrap precomp tables OpenFHE 1.5.1 cannot free via its public
// API, and the recipe to use on low-RAM hosts:
//
//   ./he_cnn_keygen cnn
//   ./he_cnn_keygen boot16384
//   ./he_cnn_keygen boot8192
//
// Run from build/. Relative paths in constants.h resolve from there.

#include "runners/keygen.h"

#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    try {
        return do_keygen(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 3;
    }
}
