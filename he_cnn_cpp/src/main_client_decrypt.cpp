// Client-side logits decryption binary.
//
// Reads (cryptocontext, secret key) from disk and a server-returned
// ciphertext (the encrypted FC output), decrypts to plaintext, and
// writes the 8192-slot real-valued result as one float per line in
// `std::scientific %.18e` to `outputs/4_inference/img%04d_logits.bin`,
// the text format `scripts/4_inference/verify_inference.py` consumes.
//
// Reports peak resident memory at exit so a deployer can confirm the
// binary fits inside the target client's RAM budget.
//
// Deliberately independent: links only against OpenFHE (no he_cnn_core),
// so it can be shipped as a self-contained client artifact via the
// pi-cross/ Docker pipeline.
//
// Usage:
//   ./he_cnn_client_decrypt --keys-dir=<dir>
//                           --ciphertext=<path.ct> --out=<path>
// Defaults: keys-dir = ../keys_client.

#include <openfhe.h>
#include <cryptocontext-ser.h>
#include <key/key-ser.h>
#include <scheme/ckksrns/ckksrns-ser.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lbcrypto;
namespace fs = std::filesystem;

namespace {

// Layout constants — mirror common/constants.h. The FC output ciphertext
// is 8192-slot with the two logits at positions 0 and 128. Kept in sync
// with the cloud by hand because this binary is deliberately not linked
// against he_cnn_core.
constexpr uint32_t kLogitsCtxtSlots = 8192;
constexpr uint32_t kFcLogit0Slot    = 0;
constexpr uint32_t kFcLogit1Slot    = 128;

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

bool match_string_arg(const char* arg, const char* prefix, std::string* out) {
    const size_t plen = std::strlen(prefix);
    if (std::strncmp(arg, prefix, plen) == 0) {
        *out = std::string(arg + plen);
        return true;
    }
    return false;
}

struct Args {
    std::string keys_dir = "../keys_client";
    std::string ct_path;
    std::string out_path;
};

void usage() {
    std::cerr <<
        "usage: he_cnn_client_decrypt [--keys-dir=<dir>] "
        "--ciphertext=<path.ct> --out=<path>\n"
        "  defaults: keys-dir = ../keys_client\n";
}

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        if (match_string_arg(argv[i], "--keys-dir=",   &a.keys_dir)) continue;
        if (match_string_arg(argv[i], "--ciphertext=", &a.ct_path))  continue;
        if (match_string_arg(argv[i], "--out=",        &a.out_path)) continue;
        if (std::strcmp(argv[i], "-h") == 0 ||
            std::strcmp(argv[i], "--help") == 0) {
            usage();
            std::exit(0);
        }
        std::cerr << "error: unknown arg '" << argv[i] << "'\n";
        usage();
        std::exit(2);
    }
    if (a.ct_path.empty() || a.out_path.empty()) {
        usage();
        std::exit(2);
    }
    return a;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse_args(argc, argv);

        // ---- load cryptocontext + secret key ------------------------------
        // Public key is intentionally NOT loaded here — decryption only
        // needs (context, sk).
        const std::string ctx_path = args.keys_dir + "/cryptocontext.bin";
        const std::string sk_path  = args.keys_dir + "/key-secret.bin";

        CryptoContext<DCRTPoly> crypto;
        if (!Serial::DeserializeFromFile(ctx_path, crypto, SerType::BINARY)) {
            throw std::runtime_error("failed reading " + ctx_path);
        }
        crypto->Enable(PKE);
        crypto->Enable(KEYSWITCH);
        crypto->Enable(LEVELEDSHE);
        crypto->Enable(ADVANCEDSHE);
        crypto->Enable(FHE);

        PrivateKey<DCRTPoly> sk;
        if (!Serial::DeserializeFromFile(sk_path, sk, SerType::BINARY)) {
            throw std::runtime_error("failed reading " + sk_path);
        }

        // ---- read ciphertext ----------------------------------------------
        Ciphertext<DCRTPoly> ct;
        if (!Serial::DeserializeFromFile(args.ct_path, ct, SerType::BINARY)) {
            throw std::runtime_error("failed reading " + args.ct_path);
        }

        // ---- decrypt -------------------------------------------------------
        using clock = std::chrono::steady_clock;
        const auto t0 = clock::now();
        Plaintext pt;
        crypto->Decrypt(sk, ct, &pt);
        pt->SetLength(kLogitsCtxtSlots);
        const auto t1 = clock::now();
        const double decrypt_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();

        const std::vector<double>& values = pt->GetRealPackedValue();
        if (values.size() < kLogitsCtxtSlots) {
            throw std::runtime_error(
                "decrypted vector size " + std::to_string(values.size()) +
                " < " + std::to_string(kLogitsCtxtSlots));
        }

        // ---- write logits text file (the layout
        //      scripts/4_inference/verify_inference.py reads via np.loadtxt) -----------
        fs::create_directories(fs::path(args.out_path).parent_path());
        {
            std::ofstream lf(args.out_path);
            if (!lf) {
                throw std::runtime_error("cannot open " + args.out_path +
                                         " for writing");
            }
            lf << std::setprecision(18) << std::scientific;
            for (uint32_t i = 0; i < kLogitsCtxtSlots; ++i) {
                lf << values[i] << "\n";
            }
        }

        const double logit0 = values[kFcLogit0Slot];
        const double logit1 = values[kFcLogit1Slot];
        const int pred = (logit1 > logit0) ? 1 : 0;
        const long peak_kb    = read_proc_status_kb("VmHWM");
        const double peak_mib = peak_kb / 1024.0;

        std::cout << "=== client decrypt ===\n";
        std::cout << "  ciphertext           = " << args.ct_path << "\n";
        std::cout << "  out                  = " << args.out_path << "\n";
        std::cout << "  decrypt_ms           = " << decrypt_ms << "\n";
        std::cout << std::setprecision(6) << std::fixed;
        std::cout << "  logit0 (slot 0)      = " << logit0 << "\n";
        std::cout << "  logit1 (slot 128)    = " << logit1 << "\n";
        std::cout << "  pred                 = " << pred << "\n";
        std::cout << std::defaultfloat;
        std::cout << "  peak RSS (VmHWM)     = " << peak_mib << " MiB\n";
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 3;
    }
}
