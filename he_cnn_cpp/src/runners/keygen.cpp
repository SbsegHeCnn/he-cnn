#include "runners/keygen.h"

#include "ckks/CkksContext.h"
#include "common/constants.h"

#include <filesystem>
#include <iostream>
#include <string>

namespace {

// Ensure the cryptocontext + (secret, public, EvalMult) triplet are
// loaded into `ctx`. Three cases, in priority order:
//
//   1. kKeysDir already has the full triplet — reuse (idempotent rerun).
//   2. kClientKeysDir has (cryptocontext, pk, sk) but kKeysDir doesn't —
//      adopt the client's keys, derive EvalMult on top, and persist the
//      full triplet to kKeysDir. This is the single-origin path: the
//      client mints sk once, the server inherits it.
//   3. Neither exists — mint a fresh triplet, persist to kKeysDir, AND
//      mirror (cryptocontext, pk, sk) to kClientKeysDir so the client
//      encrypt/decrypt binaries get matching keys without a second
//      keygen run.
void ensure_context_and_triplet(CkksContext& ctx) {
    const std::string server_ctx_path =
        std::string(kKeysDir) + "/cryptocontext.bin";
    const std::string client_sk_path =
        std::string(kClientKeysDir) + "/key-secret.bin";

    if (std::filesystem::exists(server_ctx_path)) {
        std::cout << "[keygen] reusing existing context + key triplet from "
                  << kKeysDir << std::endl;
        ctx.load_from(kKeysDir);
        return;
    }
    if (std::filesystem::exists(client_sk_path)) {
        std::cout << "[keygen] adopting client (cryptocontext, pk, sk) from "
                  << kClientKeysDir << " — single-origin keys" << std::endl;
        ctx.adopt_triplet_from(kClientKeysDir);
        ctx.persist(kKeysDir);
        return;
    }
    std::cout << "[keygen] initializing new context + key triplet → "
              << kKeysDir << " (and mirroring to " << kClientKeysDir << ")"
              << std::endl;
    ctx.initialize(CkksContext::Settings{});
    ctx.persist(kKeysDir);
    ctx.persist_client_subset(kClientKeysDir);
}

// Mint the CNN rotation set and serialize to kRotCnnKeyPath. Wipes the
// automorphism table on entry so the output file contains only CNN keys.
// Idempotent: skips work if the target file already exists.
void mint_cnn_phase(CkksContext& ctx) {
    if (std::filesystem::exists(kRotCnnKeyPath)) {
        std::cout << "[keygen/cnn] reusing " << kRotCnnKeyPath << std::endl;
        return;
    }
    std::cout << "[keygen/cnn] minting CNN rotation keys" << std::endl;
    ctx.wipe_rotation_keys();
    ctx.mint_rotation_keys(kCnnRotIndicesPath);
    ctx.serialize_automorphism_map(kRotCnnKeyPath);
    ctx.wipe_rotation_keys();
    std::cout << "[keygen/cnn] wrote " << kRotCnnKeyPath << std::endl;
}

// Mint the bootstrap automorphisms for one slot count and serialize.
// Idempotent: skips if the target file already exists.
//
// The bootstrap precomp tables that EvalBootstrapSetup builds inside
// mint_bootstrap_rot_keys are not freed by wipe_rotation_keys (OpenFHE
// 1.5.1 exposes no public API to release them). When running multiple
// bootstrap phases in one process, the precomp for each slot count
// accumulates — peak RAM equals the sum of all phases' working sets.
// For memory-constrained hosts, invoke this binary once per phase
// (subprocess tear-down is the only way to release precomp).
void mint_bootstrap_phase(CkksContext& ctx, uint32_t slots,
                          const char* out_path) {
    if (std::filesystem::exists(out_path)) {
        std::cout << "[keygen/boot" << slots << "] reusing " << out_path
                  << std::endl;
        return;
    }
    std::cout << "[keygen/boot" << slots
              << "] minting bootstrap automorphisms" << std::endl;
    ctx.wipe_rotation_keys();
    ctx.mint_bootstrap_rot_keys(slots);
    ctx.serialize_automorphism_map(out_path);
    ctx.wipe_rotation_keys();
    std::cout << "[keygen/boot" << slots << "] wrote " << out_path
              << std::endl;
}

void usage() {
    std::cerr <<
        "usage: ./he_cnn_keygen [mode]\n"
        "  modes:\n"
        "    (none)     — mint all three phases in this process\n"
        "    cnn        — mint CNN rotations only          → ../keys/rot-cnn.bin\n"
        "    boot16384  — mint 16384-slot bootstrap keys   → ../keys/rot-bootstrap-16384.bin\n"
        "    boot8192   — mint 8192-slot bootstrap keys    → ../keys/rot-bootstrap-8192.bin\n"
        "\n"
        "  For low-RAM hosts run each phase as a separate invocation:\n"
        "    ./he_cnn_keygen cnn\n"
        "    ./he_cnn_keygen boot16384\n"
        "    ./he_cnn_keygen boot8192\n";
}

}  // namespace

int do_keygen(int argc, char** argv) {
    const std::string mode = (argc >= 2) ? argv[1] : "";
    if (mode == "-h" || mode == "--help") {
        usage();
        return 0;
    }
    if (mode != "" && mode != "cnn" &&
        mode != "boot16384" && mode != "boot8192") {
        std::cerr << "error: unknown keygen mode '" << mode << "'\n";
        usage();
        return 2;
    }

    CkksContext ctx;
    ensure_context_and_triplet(ctx);

    if (mode == "" || mode == "cnn") {
        mint_cnn_phase(ctx);
    }
    if (mode == "" || mode == "boot16384") {
        mint_bootstrap_phase(ctx, kBlock2BootstrapSlots,
                             kRotBoot16384KeyPath);
    }
    if (mode == "" || mode == "boot8192") {
        mint_bootstrap_phase(ctx, kBlock3BootstrapSlots,
                             kRotBoot8192KeyPath);
    }
    return 0;
}
