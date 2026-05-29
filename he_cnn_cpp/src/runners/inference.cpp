#include "runners/inference.h"

#include "ckks/CkksContext.h"
#include "cnn/pipeline.h"
#include "common/constants.h"
#include "runners/common.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

struct Args {
    std::string input_path;
    std::string output_path;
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
        "usage: he_cnn --input=<path-to-input.ct> --output=<path-to-output.ct>\n"
        "  Runs the full encrypted forward pass on one ciphertext.\n"
        "  --input :   path to the client-minted input ciphertext\n"
        "  --output:   destination path for the encrypted logits ciphertext\n"
        "              (overwritten if it already exists)\n"
        "  A per-run timing file is written next to --output as\n"
        "  <output>.timing.txt.\n";
}

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        if (match_string_arg(argv[i], "--input=",  &a.input_path))  continue;
        if (match_string_arg(argv[i], "--output=", &a.output_path)) continue;
        if (std::strcmp(argv[i], "-h") == 0 ||
            std::strcmp(argv[i], "--help") == 0) {
            usage();
            std::exit(0);
        }
        std::cerr << "error: unknown arg '" << argv[i] << "'\n";
        usage();
        std::exit(2);
    }
    if (a.input_path.empty() || a.output_path.empty()) {
        std::cerr << "error: --input and --output are both required\n";
        usage();
        std::exit(2);
    }
    return a;
}

// Runs the full inference pipeline on one input ciphertext. Assumes the
// keys (and chebyshev coefficient cache) are already resident in `ctx`.
// Reads the input ciphertext from `input_path`, writes the encrypted
// logits ciphertext to `output_path` (overwriting if it exists), and
// drops a per-run timing file at `<output_path>.timing.txt`. The server
// only sees ciphertexts: plaintexts and sk never touch this path.
void run_one_pipeline(CkksContext& ctx,
                     const std::string& input_path,
                     const std::string& output_path) {
    using clock = std::chrono::steady_clock;
    const auto t_start = clock::now();

    std::cout << "\n=== inference (server-side): "
              << input_path << " → " << output_path
              << "  (block 1 → b12 → block 2 → b23 → block 3 → GAP → FC) ==="
              << std::endl;

    if (!std::filesystem::exists(input_path)) {
        throw std::runtime_error(
            "inference: missing input ciphertext '" + input_path +
            "'. Mint it on the client with he_cnn_client_encrypt.");
    }
    Ctxt input_ct = ctx.read_ciphertext(input_path.c_str());

    PipelinePhaseTiming pt{};
    Ctxt fc_ct = run_full_pipeline_one(ctx, input_ct,
                                       /*add_pre_avgpool_boot=*/true, &pt);
    input_ct = Ctxt();

    const std::filesystem::path out_path_fs(output_path);
    if (out_path_fs.has_parent_path()) {
        std::filesystem::create_directories(out_path_fs.parent_path());
    }
    ctx.write_ciphertext(fc_ct, output_path.c_str());
    std::cout << "  wrote " << output_path << std::endl;

    const auto t_end = clock::now();
    const long long total_s =
        std::chrono::duration_cast<std::chrono::seconds>(t_end - t_start).count();

    const std::string timing_path = output_path + ".timing.txt";
    {
        std::ofstream tf(timing_path);
        tf << "input_ct "                  << input_path                  << "\n"
           << "output_ct "                 << output_path                 << "\n"
           << "phase_a_block1_s "          << pt.phase_a_block1_s         << "\n"
           << "phase_b_b12_transition_s "  << pt.phase_b_b12_transition_s << "\n"
           << "phase_c_block2_s "          << pt.phase_c_block2_s         << "\n"
           << "phase_d_b23_transition_s "  << pt.phase_d_b23_transition_s << "\n"
           << "phase_e_block3_s "          << pt.phase_e_block3_s         << "\n"
           << "phase_f_gap_fc_s "          << pt.phase_f_gap_fc_s         << "\n"
           << "full_total_s "              << total_s                     << "\n";
    }

    std::cout << "[done] wall_s=" << total_s
              << " out_ct=" << output_path
              << " timing=" << timing_path << std::endl;
}

}  // namespace

int do_inference(int argc, char** argv) {
    const Args args = parse_args(argc, argv);

    using clock = std::chrono::steady_clock;
    CkksContext ctx;
    const auto t_keyload0 = clock::now();
    load_for_inference(ctx);
    ctx.cache_chebyshev_coefficients(kChebCoefPath);
    const auto t_keyload1 = clock::now();
    const long long keyload_s =
        std::chrono::duration_cast<std::chrono::seconds>(t_keyload1 - t_keyload0).count();
    std::cout << "  [setup] rotation-key bundles loaded resident ("
              << keyload_s << " s)" << std::endl;

    run_one_pipeline(ctx, args.input_path, args.output_path);
    return 0;
}
