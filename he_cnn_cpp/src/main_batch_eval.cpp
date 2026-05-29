// Local batch-evaluation binary — bench/eval only.
//
// Combines client-side encrypt + server-side inference + client-side
// decrypt in a single process so a full PneumoniaMNIST test sweep
// (typically 624 images) pays the key-load and bootstrap-precomp setup
// exactly once. The production split-process binaries
// (he_cnn / he_cnn_client_encrypt / he_cnn_client_decrypt) stay
// untouched and remain the artifacts shipped to a real deployment; this
// binary exists purely so accuracy aggregation runs in one shot on a
// dev host.
//
// Per image:
//   1. read outputs/3_he_packed/inputs/imgNNNN.npy
//   2. encrypt with client pk (loaded in-process)
//   3. forward pass: block1 → b12 → block2 → b23 → block3 → GAP → FC
//   4. decrypt with client sk (loaded in-process)
//   5. write outputs/4_inference/imgNNNN_logits.bin (8192 floats, scientific)
//   6. write outputs/4_inference/imgNNNN_timing.txt with phase breakdown
//
// No .ct files touch disk — saves ~9 MB/image of I/O on top of the
// per-image subprocess overhead. Resume: skips images whose logits.bin
// already exists.
//
// Usage (from build/):
//   ./he_cnn_batch_eval --range=START:END
//     reads ../../outputs/3_he_packed/inputs/img{idx:04d}.npy
//     writes ../../outputs/4_inference/img{idx:04d}_logits.bin
//
// Requires both server keys (kKeysDir) and client keys (kClientKeysDir,
// holding cryptocontext + pk + sk) to be present on disk —
// load_client_keys picks pk/sk up when kClientKeysDir exists.

#include "ckks/CkksContext.h"
#include "cnn/head.h"
#include "cnn/pipeline.h"
#include "common/constants.h"
#include "common/utils.h"
#include "runners/common.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Args {
    int  start   = -1;
    int  end     = -1;
    bool reverse = false;
};

bool match_string_arg(const char* arg, const char* prefix, std::string* out) {
    const size_t plen = std::strlen(prefix);
    if (std::strncmp(arg, prefix, plen) == 0) {
        *out = std::string(arg + plen);
        return true;
    }
    return false;
}

void usage() {
    std::cerr <<
        "usage: he_cnn_batch_eval --range=START:END [--reverse]\n"
        "  Runs inline encrypt+inference+decrypt for img{START..END-1}.\n"
        "  --reverse iterates END-1 down to START (same set of images).\n"
        "  Reads  " << kPackedInputsDir << "/img%04d.npy\n"
        "  Writes " << kInferenceDir    << "/img%04d_logits.bin\n";
}

Args parse_args(int argc, char** argv) {
    Args a;
    std::string range_str;
    for (int i = 1; i < argc; ++i) {
        if (match_string_arg(argv[i], "--range=", &range_str)) continue;
        if (std::strcmp(argv[i], "--reverse") == 0) {
            a.reverse = true;
            continue;
        }
        if (std::strcmp(argv[i], "-h") == 0 ||
            std::strcmp(argv[i], "--help") == 0) {
            usage();
            std::exit(0);
        }
        std::cerr << "error: unknown arg '" << argv[i] << "'\n";
        usage();
        std::exit(2);
    }
    if (range_str.empty()) {
        usage();
        std::exit(2);
    }
    const auto colon = range_str.find(':');
    if (colon == std::string::npos) {
        std::cerr << "error: --range expects START:END, got '" << range_str << "'\n";
        std::exit(2);
    }
    try {
        a.start = std::stoi(range_str.substr(0, colon));
        a.end   = std::stoi(range_str.substr(colon + 1));
    } catch (...) {
        std::cerr << "error: --range expects integers, got '" << range_str << "'\n";
        std::exit(2);
    }
    if (a.start < 0 || a.end <= a.start) {
        std::cerr << "error: invalid range [" << a.start << ", " << a.end << ")\n";
        std::exit(2);
    }
    return a;
}

void run_one_image(CkksContext& ctx, int img_idx) {
    using clock = std::chrono::steady_clock;
    const auto t_start = clock::now();

    std::cout << "\n=== batch_eval (inline): img" << std::setw(4)
              << std::setfill('0') << img_idx << std::setfill(' ')
              << " npy → encrypt → block 1 → b12 → block 2 → b23 → "
                 "block 3 → GAP → FC → decrypt → bin ==="
              << std::endl;

    char in_npy_path[256];
    std::snprintf(in_npy_path, sizeof(in_npy_path), "%s/img%04d.npy",
                  kPackedInputsDir, img_idx);
    if (!std::filesystem::exists(in_npy_path)) {
        throw std::runtime_error(
            std::string("batch_eval: missing packed input ") + in_npy_path +
            "\n  Generate it with: python scripts/2_numpy_reference/compute_reference_auc.py");
    }
    std::vector<double> packed = utils::read_npy_f64_1d(in_npy_path);
    if (packed.size() != kInputSlots) {
        throw std::runtime_error(
            std::string(in_npy_path) + " has " +
            std::to_string(packed.size()) + " doubles, expected " +
            std::to_string(kInputSlots));
    }

    const auto t_enc0 = clock::now();
    Ctxt input_ct = ctx.encrypt_values(/*target_level=*/0, kInputSlots, packed);
    const auto t_enc1 = clock::now();
    const long long encrypt_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_enc1 - t_enc0).count();

    PipelinePhaseTiming pt{};
    Ctxt fc_ct = run_full_pipeline_one(ctx, input_ct,
                                       /*add_pre_avgpool_boot=*/true, &pt);
    input_ct = Ctxt();

    const auto t_dec0 = clock::now();
    const std::vector<double> logits = ctx.decrypt_to_real(fc_ct, kBlock3UsedSlots);
    const auto t_dec1 = clock::now();
    const long long decrypt_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_dec1 - t_dec0).count();
    fc_ct = Ctxt();

    char out_bin_path[256];
    std::snprintf(out_bin_path, sizeof(out_bin_path), "%s/img%04d_logits.bin",
                  kInferenceDir, img_idx);
    {
        std::ofstream lf(out_bin_path);
        if (!lf) {
            throw std::runtime_error(std::string("cannot open ") + out_bin_path +
                                     " for writing");
        }
        lf << std::setprecision(18) << std::scientific;
        for (uint32_t i = 0; i < kBlock3UsedSlots; ++i) {
            lf << logits[i] << "\n";
        }
    }

    const auto t_end = clock::now();
    const long long total_s =
        std::chrono::duration_cast<std::chrono::seconds>(t_end - t_start).count();

    char timing_path[256];
    std::snprintf(timing_path, sizeof(timing_path), "%s/img%04d_timing.txt",
                  kInferenceDir, img_idx);
    std::ofstream tf(timing_path);
    tf << "img_idx " << img_idx << "\n"
       << "encrypt_ms "                << encrypt_ms                  << "\n"
       << "phase_a_block1_s "          << pt.phase_a_block1_s         << "\n"
       << "phase_b_b12_transition_s "  << pt.phase_b_b12_transition_s << "\n"
       << "phase_c_block2_s "          << pt.phase_c_block2_s         << "\n"
       << "phase_d_b23_transition_s "  << pt.phase_d_b23_transition_s << "\n"
       << "phase_e_block3_s "          << pt.phase_e_block3_s         << "\n"
       << "phase_f_gap_fc_s "          << pt.phase_f_gap_fc_s         << "\n"
       << "decrypt_ms "                << decrypt_ms                  << "\n"
       << "full_total_s "              << total_s                     << "\n";

    std::cout << "[done] img" << std::setw(4) << std::setfill('0') << img_idx
              << std::setfill(' ') << " wall_s=" << total_s
              << " logit0=" << logits[kFcLogit0Slot]
              << " logit1=" << logits[kFcLogit1Slot]
              << " encrypt_ms=" << encrypt_ms
              << " decrypt_ms=" << decrypt_ms << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse_args(argc, argv);
        using clock = std::chrono::steady_clock;

        CkksContext ctx;
        const auto t_keyload0 = clock::now();
        load_for_inference(ctx);
        load_client_keys(ctx);
        ctx.cache_chebyshev_coefficients(kChebCoefPath);
        const auto t_keyload1 = clock::now();
        const long long keyload_s =
            std::chrono::duration_cast<std::chrono::seconds>(t_keyload1 - t_keyload0).count();

        // pk and sk must be loaded for inline encrypt/decrypt — load_client_keys
        // picks them up when kClientKeysDir is present.
        const std::string pk_path = std::string(kClientKeysDir) + "/key-public.bin";
        const std::string sk_path = std::string(kClientKeysDir) + "/key-secret.bin";
        if (!std::filesystem::exists(pk_path) ||
            !std::filesystem::exists(sk_path)) {
            throw std::runtime_error(
                std::string("batch_eval requires both ") + pk_path +
                " and " + sk_path + " on this host (it does inline "
                "encrypt+decrypt — for split-process inference use "
                "he_cnn / he_cnn_client_encrypt / he_cnn_client_decrypt).");
        }

        std::filesystem::create_directories(kInferenceDir);

        std::cout << "  [setup] rotation-key bundles + pk + sk loaded resident ("
                  << keyload_s << " s); range=[" << args.start << ", "
                  << args.end << ")"
                  << (args.reverse ? " reverse" : "") << std::endl;

        const auto t_loop0 = clock::now();
        int n_done = 0, n_skipped = 0;
        const int first = args.reverse ? args.end - 1 : args.start;
        const int last  = args.reverse ? args.start - 1 : args.end;
        const int step  = args.reverse ? -1 : 1;
        for (int img_idx = first; img_idx != last; img_idx += step) {
            char out_bin_path[256];
            std::snprintf(out_bin_path, sizeof(out_bin_path),
                          "%s/img%04d_logits.bin",
                          kInferenceDir, img_idx);
            if (std::filesystem::exists(out_bin_path)) {
                std::cout << "[skip] img" << std::setw(4) << std::setfill('0')
                          << img_idx << std::setfill(' ')
                          << " (logits.bin already exists)" << std::endl;
                ++n_skipped;
                continue;
            }
            run_one_image(ctx, img_idx);
            ++n_done;
        }
        const auto t_loop1 = clock::now();
        const long long loop_s =
            std::chrono::duration_cast<std::chrono::seconds>(t_loop1 - t_loop0).count();
        std::cout << "[batch_eval] done: ran=" << n_done
                  << " skipped=" << n_skipped
                  << " of " << (args.end - args.start)
                  << " (range_total_s=" << loop_s
                  << " keyload_s=" << keyload_s << ")" << std::endl;
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 3;
    }
}
