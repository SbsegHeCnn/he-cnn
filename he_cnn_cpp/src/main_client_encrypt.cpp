// Client-side image encryption binary.
//
// Reads (cryptocontext, public key) from disk, an image in NumPy `.npy`
// v1 little-endian float64 1-D layout (length kInputSlots = 32768, the
// 32-channel × 32×32 input packing the cloud's CNN expects), encrypts
// the packed image with the public key, and serializes the resulting
// ciphertext to disk. That ciphertext is the only thing the server ever
// sees: the plaintext image and the secret key never leave the client.
//
// Reports peak resident memory at exit so a deployer can confirm the
// binary fits inside the target client's RAM budget (e.g. 1 GB).
//
// Deliberately independent: links only against OpenFHE (no he_cnn_core),
// so it can be shipped as a self-contained client artifact via the
// pi-cross/ Docker pipeline.
//
// Usage:
//   ./he_cnn_client_encrypt --keys-dir=<dir> --image=<path.npy>
//                           --out=<path.ct>
// Defaults: keys-dir = ../keys_client, mirroring he_cnn_client_keygen.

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
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lbcrypto;
namespace fs = std::filesystem;

namespace {

// Layout constants — mirror common/constants.h. The input ciphertext
// carries 32 input-channel slabs of 1024 (32×32) slots each. The real
// image occupies only the first 1024 slots; the rest are zero-padded.
// Kept in sync with the cloud by hand because this binary is
// deliberately not linked against he_cnn_core.
constexpr uint32_t kInputSlots = 32768;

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

// Minimal NumPy `.npy` v1 reader for the 1-D float64 packed input.
// Mirrors the layout asserts in he_cnn_cpp/src/common/utils.h; inlined
// here so this binary can be built standalone without he_cnn_core.
std::vector<double> read_npy_f64_1d(const std::string& filename) {
    std::ifstream f(filename, std::ios::binary);
    if (!f.is_open()) {
        throw std::runtime_error("cannot open " + filename);
    }
    char magic[6];
    f.read(magic, 6);
    if (std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        throw std::runtime_error("not a .npy file: " + filename);
    }
    uint8_t major, minor;
    f.read(reinterpret_cast<char*>(&major), 1);
    f.read(reinterpret_cast<char*>(&minor), 1);
    if (major != 1) {
        throw std::runtime_error(".npy major version != 1: " + filename);
    }
    uint16_t header_len_le;
    f.read(reinterpret_cast<char*>(&header_len_le), 2);
    std::string header(header_len_le, '\0');
    f.read(header.data(), header_len_le);
    if (header.find("'descr': '<f8'") == std::string::npos) {
        throw std::runtime_error(".npy dtype != <f8: " + filename);
    }
    if (header.find("'fortran_order': False") == std::string::npos) {
        throw std::runtime_error(".npy fortran_order != False: " + filename);
    }
    auto shape_pos = header.find("'shape':");
    auto open_paren = header.find('(', shape_pos);
    auto close_paren = header.find(')', shape_pos);
    if (open_paren == std::string::npos || close_paren == std::string::npos) {
        throw std::runtime_error(".npy malformed shape: " + filename);
    }
    std::string shape_inner = header.substr(open_paren + 1,
                                            close_paren - open_paren - 1);
    if (shape_inner.find(',') != shape_inner.rfind(',')) {
        throw std::runtime_error(".npy not 1-D: " + filename);
    }
    auto comma_pos = shape_inner.find(',');
    size_t n = static_cast<size_t>(
        std::stoull(shape_inner.substr(0, comma_pos)));
    std::vector<double> out(n);
    f.read(reinterpret_cast<char*>(out.data()),
           static_cast<std::streamsize>(n * sizeof(double)));
    if (!f) {
        throw std::runtime_error(".npy data underrun: " + filename);
    }
    return out;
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
    std::string image_path;
    std::string out_path;
};

void usage() {
    std::cerr <<
        "usage: he_cnn_client_encrypt [--keys-dir=<dir>] "
        "--image=<path.npy> --out=<path.ct>\n"
        "  defaults: keys-dir = ../keys_client\n";
}

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        if (match_string_arg(argv[i], "--keys-dir=", &a.keys_dir))   continue;
        if (match_string_arg(argv[i], "--image=",    &a.image_path)) continue;
        if (match_string_arg(argv[i], "--out=",      &a.out_path))   continue;
        if (std::strcmp(argv[i], "-h") == 0 ||
            std::strcmp(argv[i], "--help") == 0) {
            usage();
            std::exit(0);
        }
        std::cerr << "error: unknown arg '" << argv[i] << "'\n";
        usage();
        std::exit(2);
    }
    if (a.image_path.empty() || a.out_path.empty()) {
        usage();
        std::exit(2);
    }
    return a;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse_args(argc, argv);

        // ---- load cryptocontext + public key ------------------------------
        // Secret key is intentionally NOT loaded here — encryption only
        // needs (context, pk).
        const std::string ctx_path = args.keys_dir + "/cryptocontext.bin";
        const std::string pk_path  = args.keys_dir + "/key-public.bin";

        CryptoContext<DCRTPoly> crypto;
        if (!Serial::DeserializeFromFile(ctx_path, crypto, SerType::BINARY)) {
            throw std::runtime_error("failed reading " + ctx_path);
        }
        crypto->Enable(PKE);
        crypto->Enable(KEYSWITCH);
        crypto->Enable(LEVELEDSHE);
        crypto->Enable(ADVANCEDSHE);
        crypto->Enable(FHE);

        PublicKey<DCRTPoly> pk;
        if (!Serial::DeserializeFromFile(pk_path, pk, SerType::BINARY)) {
            throw std::runtime_error("failed reading " + pk_path);
        }

        // ---- read packed image --------------------------------------------
        std::vector<double> packed = read_npy_f64_1d(args.image_path);
        if (packed.size() != kInputSlots) {
            throw std::runtime_error(
                args.image_path + " has " + std::to_string(packed.size()) +
                " doubles, expected " + std::to_string(kInputSlots));
        }

        // ---- encrypt -------------------------------------------------------
        using clock = std::chrono::steady_clock;
        const auto t0 = clock::now();
        Plaintext pt = crypto->MakeCKKSPackedPlaintext(
            packed, /*scaleDeg=*/1, /*level=*/0, nullptr, kInputSlots);
        Ciphertext<DCRTPoly> ct = crypto->Encrypt(pk, pt);
        const auto t1 = clock::now();
        const double encrypt_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();

        // ---- serialize ciphertext ------------------------------------------
        fs::create_directories(fs::path(args.out_path).parent_path());
        if (!Serial::SerializeToFile(args.out_path, ct, SerType::BINARY)) {
            throw std::runtime_error("failed writing " + args.out_path);
        }

        const long peak_kb     = read_proc_status_kb("VmHWM");
        const double peak_mib  = peak_kb / 1024.0;
        const double out_mib   = fs::file_size(args.out_path) / (1024.0 * 1024.0);

        std::cout << "=== client encrypt ===\n";
        std::cout << "  image                = " << args.image_path << "\n";
        std::cout << "  out                  = " << args.out_path
                  << "  (" << out_mib << " MiB)\n";
        std::cout << "  encrypt_ms           = " << encrypt_ms << "\n";
        std::cout << "  peak RSS (VmHWM)     = " << peak_mib << " MiB\n";
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 3;
    }
}
