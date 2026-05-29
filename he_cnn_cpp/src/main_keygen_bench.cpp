// Client-side keygen benchmark binary.
//
// One phase per invocation, structured JSON output, designed to be
// driven by scripts/5_bench/bench_client_keygen.py.
//
// Phases:
//   keygen        — crypto->KeyGen() (sk + pk)             [in-process loop OK]
//   evalmult      — crypto->EvalMultKeyGen(sk)             [in-process loop OK]
//   rot-cnn       — mint_rotation_keys(rot-indices-union.txt) [iters=1 enforced]
//   boot-16384    — mint_bootstrap_rot_keys(16384)         [iters=1 enforced]
//   boot-8192     — mint_bootstrap_rot_keys(8192)          [iters=1 enforced]
//   encrypt       — encrypt(32x32 image)                   [in-process loop OK]
//   decrypt       — decrypt(synthetic logits ctxt)         [in-process loop OK]
//
// rot-cnn / boot-* must run with --iters=1 because OpenFHE 1.5.1's
// bootstrap precomp tables (built by EvalBootstrapSetup) cannot be
// released through any public API, and the rotation-key minting mutates
// the cryptocontext's global automorphism table. To get a fair multi-iter
// reading of those phases the Python orchestrator launches N separate
// processes.
//
// JSON schema (intentionally minimal — only fields that go into the
// article's results table):
//   {
//     "per_iter_ms": [...],
//     "stats_ms": {"min": ..., "median": ..., "mean": ..., "max": ..., "stddev": ...},
//     "peak_rss_kib": ...
//   }

#include "ckks/CkksContext.h"
#include "common/constants.h"

#include <openfhe.h>
#include <scheme/ckksrns/ckksrns-cryptoparameters.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace lbcrypto;
namespace fs = std::filesystem;

namespace {

// ---------------------------------------------------------------------
// stats + timing helpers
// ---------------------------------------------------------------------

struct BenchStats {
    std::vector<double> per_iter_ms;

    double min_ms() const {
        return *std::min_element(per_iter_ms.begin(), per_iter_ms.end());
    }
    double max_ms() const {
        return *std::max_element(per_iter_ms.begin(), per_iter_ms.end());
    }
    double mean_ms() const {
        const double sum =
            std::accumulate(per_iter_ms.begin(), per_iter_ms.end(), 0.0);
        return sum / per_iter_ms.size();
    }
    double median_ms() const {
        std::vector<double> v = per_iter_ms;
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        if (n % 2 == 1) return v[n / 2];
        return 0.5 * (v[n / 2 - 1] + v[n / 2]);
    }
    // Sample standard deviation (N-1 in denominator). Returns 0.0 if
    // iters < 2 since the unbiased estimator is undefined for a single
    // sample.
    double stddev_ms() const {
        const size_t n = per_iter_ms.size();
        if (n < 2) return 0.0;
        const double m = mean_ms();
        double sq = 0.0;
        for (double x : per_iter_ms) sq += (x - m) * (x - m);
        return std::sqrt(sq / static_cast<double>(n - 1));
    }
};

template <typename Body>
BenchStats run_bench(const char* name, int iters, Body body) {
    BenchStats stats;
    stats.per_iter_ms.reserve(iters);
    std::printf("[bench] %s (%d iters)\n", name, iters);
    std::fflush(stdout);
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        body(i);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats.per_iter_ms.push_back(ms);
        std::printf("  iter %2d: %14.3f ms\n", i, ms);
        std::fflush(stdout);
    }
    std::printf("  min=%.3f  median=%.3f  mean=%.3f  max=%.3f  stddev=%.3f  (ms)\n",
                stats.min_ms(), stats.median_ms(), stats.mean_ms(),
                stats.max_ms(), stats.stddev_ms());
    std::fflush(stdout);
    return stats;
}

// ---------------------------------------------------------------------
// /proc/self/status RSS reader (matches main_client_keygen.cpp)
// ---------------------------------------------------------------------

long read_proc_status_kb(const char* field) {
    std::ifstream status("/proc/self/status");
    if (!status) return -1;
    const std::string needle = std::string(field) + ":";
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind(needle, 0) == 0) {
            std::istringstream iss(line.substr(needle.size()));
            long value_kb = -1;
            std::string unit;
            iss >> value_kb >> unit;
            return value_kb;
        }
    }
    return -1;
}

// ---------------------------------------------------------------------
// Raw CryptoContext builder, mirroring CkksContext::initialize but
// stopping before KeyGen so the keygen / evalmult phases can time those
// ops in isolation.
// ---------------------------------------------------------------------

CryptoContext<DCRTPoly> build_crypto_context(const CkksContext::Settings& cfg) {
    CCParams<CryptoContextCKKSRNS> params;
    params.SetSecretKeyDist(SPARSE_TERNARY);
    params.SetSecurityLevel(HEStd_128_classic);
    params.SetMultiplicativeDepth(cfg.levels_pre_bootstrap + cfg.depth_budget());
    params.SetNumLargeDigits(cfg.num_large_digits);
    params.SetScalingModSize(cfg.scaling_mod_size);
    params.SetFirstModSize(cfg.first_mod_size);
    params.SetScalingTechnique(FLEXIBLEAUTO);
    params.SetBatchSize(cfg.slot_budget);

    auto crypto = GenCryptoContext(params);
    crypto->Enable(PKE);
    crypto->Enable(KEYSWITCH);
    crypto->Enable(LEVELEDSHE);
    crypto->Enable(ADVANCEDSHE);
    crypto->Enable(FHE);

    const uint32_t ring = crypto->GetRingDimension();
    if (ring > cfg.ring_dimension_cap) {
        std::cerr << "error: ring dimension auto-grew to " << ring
                  << " > cap " << cfg.ring_dimension_cap << "\n";
        std::exit(1);
    }
    return crypto;
}

// ---------------------------------------------------------------------
// JSON writer. Hand-rolled because the schema is small and stable, and
// we don't want a JSON library dep.
// ---------------------------------------------------------------------

void write_phase_json(const std::string& path,
                      const BenchStats& stats,
                      long peak_rss_kib) {
    std::ofstream f(path);
    if (!f) {
        std::cerr << "error: cannot open " << path << " for writing\n";
        std::exit(4);
    }
    f.setf(std::ios::fixed);
    f.precision(6);

    f << "{\n";
    f << "  \"per_iter_ms\": [";
    for (size_t i = 0; i < stats.per_iter_ms.size(); ++i) {
        if (i) f << ", ";
        f << stats.per_iter_ms[i];
    }
    f << "],\n";
    f << "  \"stats_ms\": {"
      <<     "\"min\": "    << stats.min_ms()
      <<   ", \"median\": " << stats.median_ms()
      <<   ", \"mean\": "   << stats.mean_ms()
      <<   ", \"max\": "    << stats.max_ms()
      <<   ", \"stddev\": " << stats.stddev_ms()
      << "},\n";
    f << "  \"peak_rss_kib\": " << peak_rss_kib << "\n";
    f << "}\n";
}

// ---------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------

struct Args {
    std::string phase;
    int iters = 1;
    std::string out_path;
};

bool match_string_arg(const char* arg, const char* prefix, std::string* out) {
    const size_t plen = std::strlen(prefix);
    if (std::strncmp(arg, prefix, plen) == 0) {
        *out = std::string(arg + plen);
        return true;
    }
    return false;
}

bool match_int_arg(const char* arg, const char* prefix, int* out) {
    std::string s;
    if (match_string_arg(arg, prefix, &s)) {
        *out = std::atoi(s.c_str());
        return true;
    }
    return false;
}

void usage() {
    std::cerr <<
        "usage: he_cnn_keygen_bench --phase=<name> [--iters=N] --out=<path.json>\n"
        "  phases: keygen, evalmult, rot-cnn, boot-16384, boot-8192, "
        "encrypt, decrypt,\n"
        "          rot-keyswitch, fastrot-precompute, fastrot,\n"
        "          mult-ct-pt, relin, mult-ct-ct-tensor, mult-ct-ct-full\n"
        "  rot-cnn / boot-* must run with --iters=1 (in-process iteration\n"
        "  would reuse OpenFHE precomp tables and produce non-representative\n"
        "  timings; let the Python orchestrator spawn N subprocesses instead).\n"
        "  rot-keyswitch / fastrot* / mult-* / relin: per-call microbenchmarks\n"
        "  at level=0 (post-encrypt, max limbs); in-process iters are safe.\n";
}

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        if (match_string_arg(argv[i], "--phase=", &a.phase))    continue;
        if (match_int_arg(argv[i],    "--iters=", &a.iters))    continue;
        if (match_string_arg(argv[i], "--out=",   &a.out_path)) continue;
        if (std::strcmp(argv[i], "-h") == 0 ||
            std::strcmp(argv[i], "--help") == 0) {
            usage();
            std::exit(0);
        }
        std::cerr << "error: unknown arg '" << argv[i] << "'\n";
        usage();
        std::exit(2);
    }
    if (a.phase.empty() || a.out_path.empty()) {
        usage();
        std::exit(2);
    }
    if (a.iters < 1) {
        std::cerr << "error: --iters must be >= 1\n";
        std::exit(2);
    }
    return a;
}

bool phase_is_subprocess_only(const std::string& phase) {
    return phase == "rot-cnn" || phase == "boot-16384" || phase == "boot-8192";
}

}  // namespace


int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);

    if (phase_is_subprocess_only(args.phase) && args.iters > 1) {
        std::cerr << "error: phase '" << args.phase
                  << "' must be run with --iters=1.\n"
                  << "  in-process iteration would reuse precomp tables / "
                  << "mutated cryptocontext state\n"
                  << "  and yield non-representative timings. Let the Python "
                  << "orchestrator spawn\n"
                  << "  N subprocesses instead.\n";
        return 2;
    }

    CkksContext::Settings cfg;  // defaults match the cloud
    BenchStats stats;

    try {
        if (args.phase == "keygen") {
            auto crypto = build_crypto_context(cfg);
            KeyPair<DCRTPoly> kp;
            stats = run_bench("KeyGen", args.iters, [&](int){
                kp = crypto->KeyGen();
            });

        } else if (args.phase == "evalmult") {
            auto crypto = build_crypto_context(cfg);
            auto kp = crypto->KeyGen();  // setup, outside timing
            // OpenFHE caches the relinearization key in a global static
            // map keyed by secret-key tag (CryptoContextImpl<DCRTPoly>::
            // s_evalMultKeyMap). Without an explicit wipe between iters,
            // every call past the first is a sub-ms cache hit. Wipe is
            // cheap (~µs) and stays outside the timing window via the
            // run_bench loop split below.
            stats.per_iter_ms.reserve(args.iters);
            std::printf("[bench] EvalMultKeyGen (%d iters)\n", args.iters);
            std::fflush(stdout);
            for (int i = 0; i < args.iters; ++i) {
                CryptoContextImpl<DCRTPoly>::ClearEvalMultKeys();
                const auto t0 = std::chrono::steady_clock::now();
                crypto->EvalMultKeyGen(kp.secretKey);
                const auto t1 = std::chrono::steady_clock::now();
                const double ms =
                    std::chrono::duration<double, std::milli>(t1 - t0).count();
                stats.per_iter_ms.push_back(ms);
                std::printf("  iter %2d: %14.3f ms\n", i, ms);
                std::fflush(stdout);
            }
            std::printf("  min=%.3f  median=%.3f  mean=%.3f  max=%.3f  stddev=%.3f  (ms)\n",
                        stats.min_ms(), stats.median_ms(), stats.mean_ms(),
                        stats.max_ms(), stats.stddev_ms());
            std::fflush(stdout);

        } else if (args.phase == "rot-cnn") {
            CkksContext ctx;
            ctx.initialize(cfg);  // triplet outside timing
            stats = run_bench("rot-cnn", 1, [&](int){
                ctx.wipe_rotation_keys();
                ctx.mint_rotation_keys(kCnnRotIndicesPath);
            });

        } else if (args.phase == "boot-16384" || args.phase == "boot-8192") {
            const uint32_t slots = (args.phase == "boot-16384")
                ? kBlock2BootstrapSlots : kBlock3BootstrapSlots;
            CkksContext ctx;
            ctx.initialize(cfg);  // triplet outside timing
            stats = run_bench(args.phase.c_str(), 1, [&](int){
                ctx.wipe_rotation_keys();
                ctx.mint_bootstrap_rot_keys(slots);
            });

        } else if (args.phase == "encrypt") {
            CkksContext ctx;
            ctx.initialize(cfg);  // triplet outside timing
            std::vector<double> img(kInputSlots, 0.0);
            for (uint32_t y = 0; y < 32; ++y)
                for (uint32_t x = 0; x < 32; ++x)
                    img[y * 32 + x] = static_cast<double>(x + y) / 62.0;
            stats = run_bench("Encrypt(32x32 image)", args.iters, [&](int){
                ctx.encrypt_values(0, kInputSlots, img);
            });

        } else if (args.phase == "decrypt") {
            CkksContext ctx;
            ctx.initialize(cfg);  // triplet outside timing
            std::vector<double> logits(kBlock3CtxtSlots, 0.0);
            logits[kFcLogit0Slot] = -0.4321;
            logits[kFcLogit1Slot] =  0.6789;
            auto ct = ctx.encrypt_values(0, kBlock3CtxtSlots, logits);
            stats = run_bench("Decrypt(logits)", args.iters, [&](int){
                ctx.decrypt_to_real(ct, kBlock3CtxtSlots);
            });

        // -----------------------------------------------------------------
        // Per-call key-switching / relinearization microbenchmarks.
        //
        // All measured at level=0 (freshly-encrypted ciphertext, full
        // modulus chain) — the most expensive case, since key-switching
        // cost scales with limb count. To measure at lower levels, the
        // setup would have to consume a few mod-switches first; for now
        // we report the worst-case per-call number and let downstream
        // tooling multiply by call counts.
        // -----------------------------------------------------------------
        } else if (args.phase == "rot-keyswitch") {
            // Single EvalRotate at level=0. We register only the unit
            // rotation key {1} since the per-call cost is independent of
            // the rotation index (the key-switched component is the same
            // size regardless of which automorphism we apply).
            CkksContext ctx;
            ctx.initialize(cfg);  // triplet + (sk,pk,EvalMult); outside timing
            ctx.crypto()->EvalRotateKeyGen(ctx.keys().secretKey, {1});
            std::vector<double> img(kInputSlots, 0.0);
            for (uint32_t y = 0; y < 32; ++y)
                for (uint32_t x = 0; x < 32; ++x)
                    img[y * 32 + x] = static_cast<double>(x + y) / 62.0;
            auto ct = ctx.encrypt_values(0, kInputSlots, img);
            Ctxt sink;
            stats = run_bench("EvalRotate(ct,1) at level=0",
                              args.iters, [&](int){
                sink = ctx.crypto()->EvalRotate(ct, 1);
            });

        } else if (args.phase == "fastrot-precompute") {
            // EvalFastRotationPrecompute: the digit-decomposition step
            // shared by hoisted rotations. This is the bulk of a rotation's
            // cost; the per-tap EvalFastRotation is the lightweight half.
            CkksContext ctx;
            ctx.initialize(cfg);
            std::vector<double> img(kInputSlots, 0.0);
            for (uint32_t y = 0; y < 32; ++y)
                for (uint32_t x = 0; x < 32; ++x)
                    img[y * 32 + x] = static_cast<double>(x + y) / 62.0;
            auto ct = ctx.encrypt_values(0, kInputSlots, img);
            std::shared_ptr<std::vector<DCRTPoly>> sink;
            stats = run_bench("EvalFastRotationPrecompute at level=0",
                              args.iters, [&](int){
                sink = ctx.crypto()->EvalFastRotationPrecompute(ct);
            });

        } else if (args.phase == "fastrot") {
            // EvalFastRotation with pre-computed digits. This is the
            // per-tap inner cost when 9 conv taps share one decomposition.
            CkksContext ctx;
            ctx.initialize(cfg);
            ctx.crypto()->EvalRotateKeyGen(ctx.keys().secretKey, {1});
            std::vector<double> img(kInputSlots, 0.0);
            for (uint32_t y = 0; y < 32; ++y)
                for (uint32_t x = 0; x < 32; ++x)
                    img[y * 32 + x] = static_cast<double>(x + y) / 62.0;
            auto ct = ctx.encrypt_values(0, kInputSlots, img);
            const uint32_t cyclo = ctx.crypto()->GetCyclotomicOrder();
            auto digits = ctx.crypto()->EvalFastRotationPrecompute(ct);
            Ctxt sink;
            stats = run_bench("EvalFastRotation(ct,1) at level=0",
                              args.iters, [&](int){
                sink = ctx.crypto()->EvalFastRotation(ct, 1, cyclo, digits);
            });

        } else if (args.phase == "mult-ct-pt") {
            // ct*pt EvalMult — the dominant arithmetic in our CNN. NO
            // key-switching: ct*pt keeps degree 1, so there's no
            // relinearization step.
            CkksContext ctx;
            ctx.initialize(cfg);
            std::vector<double> img(kInputSlots, 0.0);
            for (uint32_t y = 0; y < 32; ++y)
                for (uint32_t x = 0; x < 32; ++x)
                    img[y * 32 + x] = static_cast<double>(x + y) / 62.0;
            auto ct = ctx.encrypt_values(0, kInputSlots, img);
            std::vector<double> slab(kInputSlots, 0.5);
            auto pt = ctx.encode_values(0, kInputSlots, slab);
            Ctxt sink;
            stats = run_bench("EvalMult(ct,ptxt) at level=0",
                              args.iters, [&](int){
                sink = ctx.crypto()->EvalMult(ct, pt);
            });

        } else if (args.phase == "mult-ct-ct-tensor") {
            // EvalMultNoRelin — the tensor-product half of a ct*ct mult.
            // Output is a degree-2 ciphertext; no key-switch. Pair this
            // phase with `relin` to attribute ct*ct cost between tensor
            // and key-switch.
            CkksContext ctx;
            ctx.initialize(cfg);
            std::vector<double> img(kInputSlots, 0.5);
            auto ct = ctx.encrypt_values(0, kInputSlots, img);
            ConstCiphertext<DCRTPoly> ct_const = ct;
            Ctxt sink;
            stats = run_bench("EvalMultNoRelin(ct,ct) at level=0",
                              args.iters, [&](int){
                sink = ctx.crypto()->EvalMultNoRelin(ct_const, ct_const);
            });

        } else if (args.phase == "relin") {
            // Standalone relinearization: takes a degree-2 ciphertext and
            // key-switches it back to degree 1. This is the pure
            // key-switching cost of a ct*ct mult (the tensor product is
            // measured by `mult-ct-ct-tensor`).
            CkksContext ctx;
            ctx.initialize(cfg);
            std::vector<double> img(kInputSlots, 0.5);
            auto ct = ctx.encrypt_values(0, kInputSlots, img);
            ConstCiphertext<DCRTPoly> ct_const = ct;
            auto ct_deg2 =
                ctx.crypto()->EvalMultNoRelin(ct_const, ct_const);
            ConstCiphertext<DCRTPoly> ct_deg2_const = ct_deg2;
            Ctxt sink;
            stats = run_bench("Relinearize(degree-2 ctxt) at level=0",
                              args.iters, [&](int){
                sink = ctx.crypto()->Relinearize(ct_deg2_const);
            });

        } else if (args.phase == "mult-ct-ct-full") {
            // EvalMult(ct,ct) — full ct*ct: tensor product + relin +
            // rescale, in OpenFHE's bundled implementation. Equal to
            // `mult-ct-ct-tensor` + `relin` + one rescale, within
            // measurement noise.
            CkksContext ctx;
            ctx.initialize(cfg);
            std::vector<double> img(kInputSlots, 0.5);
            auto ct = ctx.encrypt_values(0, kInputSlots, img);
            Ctxt sink;
            stats = run_bench("EvalMult(ct,ct) at level=0",
                              args.iters, [&](int){
                sink = ctx.crypto()->EvalMult(ct, ct);
            });

        } else {
            std::cerr << "error: unknown phase '" << args.phase << "'\n";
            usage();
            return 2;
        }

        const long peak_rss_kib = read_proc_status_kb("VmHWM");
        write_phase_json(args.out_path, stats, peak_rss_kib);
        std::printf("[bench] wrote %s  (peak_rss=%.1f MiB)\n",
                    args.out_path.c_str(), peak_rss_kib / 1024.0);
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 3;
    }
}
