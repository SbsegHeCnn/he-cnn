// Key-bundle generation. The keygen runner mints, in three phases:
//
//   * CNN rotation keys     -> kRotCnnKeyPath
//   * Bootstrap 16384       -> kRotBoot16384KeyPath
//   * Bootstrap 8192        -> kRotBoot8192KeyPath
//
// Each phase clears the global automorphism table before minting, then
// serializes the freshly-minted keys to its own file. Bootstrap precomp
// tables that the public OpenFHE 1.5.1 API cannot release are freed by
// running each phase in its own subprocess (selectable via the argv
// mode). When invoked without a mode, all three phases run sequentially
// in one process.
//
// Modes:
//   ./he_cnn_keygen            -> all three phases in this process
//   ./he_cnn_keygen cnn        -> CNN rotations only
//   ./he_cnn_keygen boot16384  -> 16384-slot bootstrap automorphisms only
//   ./he_cnn_keygen boot8192   -> 8192-slot bootstrap automorphisms only
//
// Every phase is idempotent: if its target .bin already exists on disk
// it is reused, never overwritten.

#ifndef HE_CNN_CPP_RUNNERS_KEYGEN_H
#define HE_CNN_CPP_RUNNERS_KEYGEN_H

int do_keygen(int argc, char** argv);

#endif  // HE_CNN_CPP_RUNNERS_KEYGEN_H
