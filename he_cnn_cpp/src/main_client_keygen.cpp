// Client-side keygen + per-op benchmark binary.
//
// Generates the (secret, public) key pair for the same CKKS
// cryptocontext used by the cloud-side inference pipeline, then runs
// three timing benchmarks that mirror the work a real client performs:
//
//   1. KeyGen × 10            — sk + pk generation only.
//   2. Encrypt(32×32) × 10    — encryption of one input image, packed
//                               into the 32768-slot input layout the
//                               cloud expects (1024 image pixels in the
//                               first slab, 31 zero-padded slabs after).
//   3. Decrypt(logits) × 10   — decryption of a 2-logit output, packed
//                               at slots 0 and 128 in an 8192-slot
//                               ciphertext (the FC output layout).
//
// Reports peak resident memory at exit so a deployer can confirm the
// binary fits inside the target client's RAM budget (e.g. 1 GB).
//
// Deliberately independent: links only against OpenFHE (no he_cnn_core),
// so it can be shipped as a self-contained client artifact.
//
// EvalMult, CNN-rotation, and bootstrap-rotation keys are all derivable
// from the secret key + cryptocontext alone, so the client can mint them
// at any later point without further interaction with the cloud.
//
// Usage:
//   ./he_cnn_client_keygen [out_dir] [iters]
// Defaults: out_dir = ../keys_client (relative to build/, matching the
// project's "run binaries from build/" convention), iters = 10.

#include <openfhe.h>
#include <cryptocontext-ser.h>
#include <key/key-ser.h>
#include <scheme/ckksrns/ckksrns-ser.h>

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace lbcrypto;
namespace fs = std::filesystem;

namespace {

// Mirror of CkksContext::Settings defaults. Kept in sync by hand because
// this binary is intentionally not linked against he_cnn_core — any drift
// must be applied here too so the resulting keys remain valid against the
// cloud's inference binary.
struct ClientSettings {
    uint32_t levels_pre_bootstrap                 = 13;
    std::vector<uint32_t> bootstrap_level_budget  = {3, 3};
    uint32_t scaling_mod_size                     = 47;
    uint32_t first_mod_size                       = 52;
    uint32_t num_large_digits                     = 3;
    uint32_t slot_budget                          = 32768;
    uint32_t ring_dimension_cap                   = 1u << 16;
};

// Layout constants — mirror common/constants.h. The input ciphertext
// carries 32 input-channel slabs of 1024 (32×32) slots each, with the
// real image occupying only the first 1024 slots. The FC output
// ciphertext is 8192-slot with the two logits at positions 0 and 128.
constexpr uint32_t kInputSlots          = 32768;
constexpr uint32_t kImagePixelCount     = 1024;   // 32×32
constexpr uint32_t kLogitsCtxtSlots     = 8192;
constexpr uint32_t kFcLogit0Slot        = 0;
constexpr uint32_t kFcLogit1Slot        = 128;

// Parse a single "Vm…: NNN kB" field out of /proc/self/status. Returns
// the value in KiB, or -1 if the field is absent / unparseable.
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

void log_mem(const char* tag) {
    const long rss_kb  = read_proc_status_kb("VmRSS");
    const long peak_kb = read_proc_status_kb("VmHWM");
    std::printf("[mem %-14s]  rss=%7.1f MiB   peak=%7.1f MiB\n",
                tag, rss_kb / 1024.0, peak_kb / 1024.0);
    std::fflush(stdout);
}

struct BenchStats {
    std::vector<double> per_iter_ms;

    double min_ms() const {
        return *std::min_element(per_iter_ms.begin(), per_iter_ms.end());
    }
    double max_ms() const {
        return *std::max_element(per_iter_ms.begin(), per_iter_ms.end());
    }
    double mean_ms() const {
        const double sum = std::accumulate(per_iter_ms.begin(),
                                           per_iter_ms.end(), 0.0);
        return sum / per_iter_ms.size();
    }
    double median_ms() const {
        std::vector<double> sorted = per_iter_ms;
        std::sort(sorted.begin(), sorted.end());
        const size_t n = sorted.size();
        if (n % 2 == 1) return sorted[n / 2];
        return 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    }
};

template <typename Body>
BenchStats run_bench(const char* name, int iters, Body body) {
    BenchStats stats;
    stats.per_iter_ms.reserve(iters);
    std::printf("\n[bench] %s (%d iters)\n", name, iters);
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        body(i);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats.per_iter_ms.push_back(ms);
        std::printf("  iter %2d:  %10.3f ms\n", i, ms);
    }
    std::printf("  min=%.3f  median=%.3f  mean=%.3f  max=%.3f  (ms)\n",
                stats.min_ms(), stats.median_ms(),
                stats.mean_ms(), stats.max_ms());
    std::fflush(stdout);
    return stats;
}

// Synthetic 32×32 image, deterministic so successive runs are
// reproducible. Values are in [0, 1] — a diagonal gradient. The encrypt
// benchmark only depends on slot count and scheme parameters, so the
// content is irrelevant for timing.
std::vector<double> make_input_packed() {
    std::vector<double> packed(kInputSlots, 0.0);
    for (uint32_t y = 0; y < 32; ++y) {
        for (uint32_t x = 0; x < 32; ++x) {
            packed[y * 32 + x] = static_cast<double>(x + y) / 62.0;
        }
    }
    return packed;
}

// Synthetic logits vector packed in the FC output layout: value at
// slot 0, value at slot 128, zeros elsewhere. Decryption cost is
// independent of the values; correctness of the decrypted result is
// checked after the bench loop.
std::vector<double> make_logits_packed(double logit0, double logit1) {
    std::vector<double> packed(kLogitsCtxtSlots, 0.0);
    packed[kFcLogit0Slot] = logit0;
    packed[kFcLogit1Slot] = logit1;
    return packed;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string out_dir = (argc >= 2) ? argv[1] : "../keys_client";
        const int iters = (argc >= 3) ? std::max(1, std::atoi(argv[2])) : 10;

        std::printf("[args] out_dir=%s  iters=%d\n", out_dir.c_str(), iters);
        log_mem("startup");

        ClientSettings cfg;

        // ---- build CKKS cryptocontext matching the cloud configuration ----
        CCParams<CryptoContextCKKSRNS> params;
        params.SetSecretKeyDist(SPARSE_TERNARY);
        params.SetSecurityLevel(HEStd_128_classic);

        const uint32_t boot_budget_sum =
            cfg.bootstrap_level_budget[0] + cfg.bootstrap_level_budget[1];
        const uint32_t boot_depth = FHECKKSRNS::GetBootstrapDepth(
            boot_budget_sum, cfg.bootstrap_level_budget, SPARSE_TERNARY);
        const uint32_t mult_chain_length =
            cfg.levels_pre_bootstrap + boot_depth;

        params.SetMultiplicativeDepth(mult_chain_length);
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

        const uint32_t actual_ring = crypto->GetRingDimension();
        if (actual_ring > cfg.ring_dimension_cap) {
            std::cerr << "error: ring dimension auto-grew to " << actual_ring
                      << " > cap " << cfg.ring_dimension_cap << "\n";
            return 1;
        }

        std::cout << "[ctx] ring_dim=" << actual_ring
                  << " mult_depth=" << mult_chain_length
                  << " (pre_boot=" << cfg.levels_pre_bootstrap
                  << " + boot=" << boot_depth << ")"
                  << " slot_budget=" << cfg.slot_budget
                  << " scaling_mod=" << cfg.scaling_mod_size
                  << " first_mod=" << cfg.first_mod_size << "\n";
        log_mem("post-context");

        // ---- 1. KeyGen × 10 -----------------------------------------------
        // Each iteration mints an independent (sk, pk) pair and discards
        // the previous one. The final pair survives the loop for use in
        // the encrypt / decrypt benchmarks and for persistence.
        KeyPair<DCRTPoly> key_pair;
        const BenchStats keygen_stats =
            run_bench("KeyGen", iters, [&](int) {
                key_pair = crypto->KeyGen();
            });
        log_mem("post-keygen");

        // ---- 2. Encrypt(32×32 image) × 10 ---------------------------------
        const std::vector<double> input_packed = make_input_packed();
        Ciphertext<DCRTPoly> sample_input_ct;
        const BenchStats encrypt_stats =
            run_bench("Encrypt(32x32 image)", iters, [&](int) {
                Plaintext pt = crypto->MakeCKKSPackedPlaintext(
                    input_packed, /*scaleDeg=*/1, /*level=*/0, nullptr,
                    kInputSlots);
                sample_input_ct = crypto->Encrypt(key_pair.publicKey, pt);
            });
        log_mem("post-encrypt");

        // ---- 3. Decrypt(logits) × 10 --------------------------------------
        // Build a representative logits ciphertext on the client side
        // (encrypt once, decrypt repeatedly). In production this is the
        // ciphertext the cloud returns; here we synthesize it so the
        // benchmark is self-contained. Decryption cost is dominated by
        // ring dimension and RNS digit count, both fixed by the
        // cryptocontext, so the synthetic ciphertext is representative.
        const double expected_logit0 = -0.4321;
        const double expected_logit1 =  0.6789;
        const std::vector<double> logits_packed =
            make_logits_packed(expected_logit0, expected_logit1);
        Plaintext logits_pt = crypto->MakeCKKSPackedPlaintext(
            logits_packed, /*scaleDeg=*/1, /*level=*/0, nullptr,
            kLogitsCtxtSlots);
        Ciphertext<DCRTPoly> logits_ct =
            crypto->Encrypt(key_pair.publicKey, logits_pt);

        Plaintext last_decrypted;
        const BenchStats decrypt_stats =
            run_bench("Decrypt(logits)", iters, [&](int) {
                crypto->Decrypt(key_pair.secretKey, logits_ct, &last_decrypted);
            });
        log_mem("post-decrypt");

        // Sanity-check the decrypted logits so the bench can't silently
        // be timing a degenerate no-op.
        last_decrypted->SetLength(kLogitsCtxtSlots);
        const auto& real_values = last_decrypted->GetRealPackedValue();
        std::printf("[decrypt-check]  logit0 = %+.6f (expected %+.6f)"
                    "   logit1 = %+.6f (expected %+.6f)\n",
                    real_values[kFcLogit0Slot], expected_logit0,
                    real_values[kFcLogit1Slot], expected_logit1);

        // ---- persist last (sk, pk) + context ------------------------------
        fs::create_directories(out_dir);
        const std::string ctx_path = out_dir + "/cryptocontext.bin";
        const std::string pk_path  = out_dir + "/key-public.bin";
        const std::string sk_path  = out_dir + "/key-secret.bin";

        if (!Serial::SerializeToFile(ctx_path, crypto, SerType::BINARY)) {
            std::cerr << "error: failed writing " << ctx_path << "\n";
            return 2;
        }
        if (!Serial::SerializeToFile(pk_path, key_pair.publicKey,
                                     SerType::BINARY)) {
            std::cerr << "error: failed writing " << pk_path << "\n";
            return 2;
        }
        if (!Serial::SerializeToFile(sk_path, key_pair.secretKey,
                                     SerType::BINARY)) {
            std::cerr << "error: failed writing " << sk_path << "\n";
            return 2;
        }
        std::cout << "[keys] persisted under " << out_dir << "/\n";
        log_mem("post-persist");

        // ---- summary ------------------------------------------------------
        const auto size_mib = [&](const std::string& path) {
            return fs::file_size(path) / (1024.0 * 1024.0);
        };

        const long peak_kb     = read_proc_status_kb("VmHWM");
        const double peak_mib  = peak_kb / 1024.0;
        const double peak_gib  = peak_mib / 1024.0;
        const bool fits_1gb    = (peak_kb >= 0) && (peak_kb < 1024 * 1024);

        std::cout << "\n=== client keygen summary ===\n";
        std::cout << "  out_dir                = " << out_dir << "\n";
        std::cout << "  cryptocontext.bin      = "
                  << size_mib(ctx_path) << " MiB\n";
        std::cout << "  key-public.bin         = "
                  << size_mib(pk_path)  << " MiB\n";
        std::cout << "  key-secret.bin         = "
                  << size_mib(sk_path)  << " MiB\n";
        std::cout << "  ring_dim               = " << actual_ring << "\n";
        std::cout << "  mult_depth             = " << mult_chain_length << "\n";
        std::cout << "  peak RSS (VmHWM)       = "
                  << peak_mib << " MiB"
                  << "  (" << peak_gib << " GiB)\n";
        std::cout << "  fits in 1 GB RAM       = "
                  << (fits_1gb ? "YES" : "NO") << "\n";

        struct rusage ru{};
        if (getrusage(RUSAGE_SELF, &ru) == 0) {
            std::cout << "  peak RSS (ru_maxrss)   = "
                      << (ru.ru_maxrss / 1024.0) << " MiB\n";
        }

        std::printf("\n=== timing summary (ms; %d iters each) ===\n", iters);
        std::printf("  %-22s  min=%9.3f  median=%9.3f  mean=%9.3f  max=%9.3f\n",
                    "KeyGen",              keygen_stats.min_ms(),
                    keygen_stats.median_ms(), keygen_stats.mean_ms(),
                    keygen_stats.max_ms());
        std::printf("  %-22s  min=%9.3f  median=%9.3f  mean=%9.3f  max=%9.3f\n",
                    "Encrypt(32x32 image)", encrypt_stats.min_ms(),
                    encrypt_stats.median_ms(), encrypt_stats.mean_ms(),
                    encrypt_stats.max_ms());
        std::printf("  %-22s  min=%9.3f  median=%9.3f  mean=%9.3f  max=%9.3f\n",
                    "Decrypt(logits)",      decrypt_stats.min_ms(),
                    decrypt_stats.median_ms(), decrypt_stats.mean_ms(),
                    decrypt_stats.max_ms());

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 3;
    }
}
