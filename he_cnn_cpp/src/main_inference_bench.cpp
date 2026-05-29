// Server-side encrypted-inference benchmark binary.
//
// Measures only the forward pass on an already-encrypted input
// ciphertext; encryption and decryption are client-side steps run via
// the standalone he_cnn_client_encrypt / he_cnn_client_decrypt binaries.
// The server process never touches the plaintext image or the secret
// key — it reads the input ciphertext from disk and writes the result
// ciphertext to disk.
//
// Per-layer chrono timing and /proc/self/status RSS sampling at the
// end of each layer. Emits JSON with stats_ms (min/median/mean/max/
// stddev) for totals, the six A-F phases (re-derived from layer sums
// for a single source of truth), and 22 fine-grained layers — plus an
// aggregate `bootstrap_per_iter_ms` summing the six EvalBootstrap calls
// so the article can quote "X% of inference time is bootstraps".
//
// In-process iteration is safe for inference: keys load once and the
// cryptocontext state isn't mutated by inference ops. So this binary
// loads the rotation-key bundles once, deserializes the input ciphertext
// once, then runs --iters=N inferences from that same input ciphertext
// and reports per-iter stats. Key-load time is reported separately and
// excluded from inference timing (the server pays it once at startup,
// not per request).
//
// JSON schema (intentionally minimal — article-feeding only):
//   {
//     "config":   {iters, img_idx, input_ct, output_ct},
//     "key_load_ms": <one-shot, excluded from inference totals>,
//     "totals":   {per_iter_ms, stats_ms, bootstrap_per_iter_ms,
//                  bootstrap_stats_ms},
//     "phases":   {<name>: {per_iter_ms, stats_ms, peak_rss_kib}}  // 6 phases
//     "layers":   {<name>: {per_iter_ms, stats_ms, peak_rss_kib,
//                            is_bootstrap}}                          // 22 layers
//     "peak_rss_kib_global": <VmHWM at end of all iters>
//   }
// The Python driver (scripts/5_bench/bench_inference.py) invokes
// he_cnn_client_decrypt on the output ciphertext after this binary
// exits and injects the resulting `logits` block into the saved JSON.

#include "ckks/CkksContext.h"
#include "cnn/conv.h"
#include "cnn/head.h"
#include "cnn/misc.h"
#include "cnn/pool.h"
#include "common/constants.h"
#include "common/op_profiler.h"
#include "runners/common.h"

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
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

// ---------------------------------------------------------------------
// stats helpers (identical math to main_keygen_bench.cpp)
// ---------------------------------------------------------------------

struct StatsMs {
    double min, median, mean, max, stddev;
};

StatsMs compute_stats(const std::vector<double>& v) {
    StatsMs s{0, 0, 0, 0, 0};
    if (v.empty()) return s;
    std::vector<double> sorted = v;
    std::sort(sorted.begin(), sorted.end());
    const size_t n = sorted.size();
    s.min = sorted.front();
    s.max = sorted.back();
    s.median = (n % 2 == 1) ? sorted[n / 2]
                            : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    s.mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(n);
    if (n >= 2) {
        double sq = 0.0;
        for (double x : v) sq += (x - s.mean) * (x - s.mean);
        s.stddev = std::sqrt(sq / static_cast<double>(n - 1));
    }
    return s;
}

// ---------------------------------------------------------------------
// /proc/self/status reader
// ---------------------------------------------------------------------

long read_proc_status_kib(const char* field) {
    std::ifstream status("/proc/self/status");
    if (!status) return -1;
    const std::string needle = std::string(field) + ":";
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind(needle, 0) == 0) {
            std::istringstream iss(line.substr(needle.size()));
            long value_kib = -1;
            std::string unit;
            iss >> value_kib >> unit;
            return value_kib;
        }
    }
    return -1;
}

// ---------------------------------------------------------------------
// per-layer record + scoped timer
// ---------------------------------------------------------------------

struct LayerRecord {
    bool is_bootstrap = false;
    std::vector<double> per_iter_ms;
    long peak_rss_kib = 0;        // max VmRSS sampled at end of layer, across iters
};

// Insertion-ordered storage so the JSON's layer order mirrors the
// pipeline's execution order — easier to read and to chart.
struct LayerMap {
    std::vector<std::string> order;
    std::map<std::string, LayerRecord> by_name;

    LayerRecord& add(const std::string& name, bool is_bootstrap) {
        order.push_back(name);
        auto& rec = by_name[name];
        rec.is_bootstrap = is_bootstrap;
        return rec;
    }
    LayerRecord& at(const std::string& name) { return by_name.at(name); }
    bool contains(const std::string& name) const { return by_name.count(name) > 0; }
};

class LayerTimer {
public:
    LayerTimer(LayerRecord& rec)
        : rec_(rec), t0_(std::chrono::steady_clock::now()) {}
    ~LayerTimer() {
        auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0_).count();
        rec_.per_iter_ms.push_back(ms);
        const long rss = read_proc_status_kib("VmRSS");
        if (rss > rec_.peak_rss_kib) rec_.peak_rss_kib = rss;
    }
private:
    LayerRecord& rec_;
    std::chrono::steady_clock::time_point t0_;
};

#define TIME_LAYER(layers, name, body) \
    { LayerTimer __t((layers).at(name)); body; }

// ---------------------------------------------------------------------
// phase grouping — layers in execution order per phase. The bench
// recomputes each phase's per-iter timing from the sum of its layers,
// so this is the single source of truth.
// ---------------------------------------------------------------------

struct PhaseSpan {
    std::string name;
    std::vector<std::string> layer_names;
};

const std::vector<PhaseSpan> kPhases = {
    {"phase_a_block1",
     {"b1c1", "b1a1", "b1c2", "b1a2"}},
    {"phase_b_b12_transition",
     {"b12_pool", "b12_boot", "b12_mask"}},
    {"phase_c_block2",
     {"b2c1", "b2_boot1", "b2a1", "b2c2", "b2_boot2", "b2a2", "b2_boot3"}},
    {"phase_d_b23_transition",
     {"b23_pool", "b23_boot", "b23_mask"}},
    {"phase_e_block3",
     {"b3c1", "b3_boot", "b3a"}},
    {"phase_f_gap_fc",
     {"gap", "fc"}},
};

// ---------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------

struct Args {
    int iters = 1;
    int img_idx = 0;
    bool no_profile = false;
    std::string out_path;       // bench JSON output
    std::string input_ct_path;  // server reads this; defaults from img_idx
    std::string output_ct_path; // server writes this; defaults from img_idx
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
        "usage: he_cnn_inference_bench [--iters=N] [--img-idx=I] "
        "[--input-ct=<path>] [--output-ct=<path>] [--no-profile] "
        "--out=<path.json>\n"
        "  defaults: iters=1, img_idx=0\n"
        "  --input-ct   default: " << kCiphertextsDir << "/img%04d_input.ct\n"
        "  --output-ct  default: " << kCiphertextsDir << "/img%04d_logits.ct\n"
        "  --no-profile zeroes ops_breakdown to isolate profiler overhead\n";
}

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        if (match_int_arg(argv[i], "--iters=",       &a.iters))         continue;
        if (match_int_arg(argv[i], "--img-idx=",     &a.img_idx))       continue;
        if (match_string_arg(argv[i], "--out=",      &a.out_path))      continue;
        if (match_string_arg(argv[i], "--input-ct=", &a.input_ct_path)) continue;
        if (match_string_arg(argv[i], "--output-ct=", &a.output_ct_path)) continue;
        if (std::strcmp(argv[i], "--no-profile") == 0) {
            a.no_profile = true;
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
    if (a.out_path.empty()) {
        usage();
        std::exit(2);
    }
    if (a.iters < 1) {
        std::cerr << "error: --iters must be >= 1\n";
        std::exit(2);
    }
    char buf[256];
    if (a.input_ct_path.empty()) {
        std::snprintf(buf, sizeof(buf), "%s/img%04d_input.ct",
                      kCiphertextsDir, a.img_idx);
        a.input_ct_path = buf;
    }
    if (a.output_ct_path.empty()) {
        std::snprintf(buf, sizeof(buf), "%s/img%04d_logits.ct",
                      kCiphertextsDir, a.img_idx);
        a.output_ct_path = buf;
    }
    return a;
}

// ---------------------------------------------------------------------
// JSON writer
// ---------------------------------------------------------------------

void write_stats(std::ostream& f, const StatsMs& s) {
    f << "{"
      <<   "\"min\": "    << s.min
      << ", \"median\": " << s.median
      << ", \"mean\": "   << s.mean
      << ", \"max\": "    << s.max
      << ", \"stddev\": " << s.stddev
      << "}";
}

void write_vec(std::ostream& f, const std::vector<double>& v) {
    f << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) f << ", ";
        f << v[i];
    }
    f << "]";
}

// Minimal JSON string escape — handles the only special chars likely
// to show up in filesystem paths (backslash, double-quote). Sufficient
// for the input/output ciphertext paths we record in "config".
std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (char c : s) {
        if (c == '\\' || c == '"') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

void write_json(const std::string& path,
                const Args& args,
                double key_load_ms,
                const std::vector<double>& total_per_iter_ms,
                const std::vector<double>& bootstrap_per_iter_ms,
                const std::map<std::string, std::vector<double>>& phase_per_iter_ms,
                const std::map<std::string, long>& phase_peak_rss_kib,
                const LayerMap& layers,
                const std::vector<op_prof::Snapshot>& ops_per_iter,
                long peak_rss_kib_global) {
    std::ofstream f(path);
    if (!f) {
        std::cerr << "error: cannot open " << path << " for writing\n";
        std::exit(4);
    }
    f.setf(std::ios::fixed);
    f.precision(6);

    f << "{\n";
    f << "  \"config\": {"
      <<     "\"iters\": "   << args.iters
      <<   ", \"img_idx\": " << args.img_idx
      <<   ", \"input_ct\": \""  << json_escape(args.input_ct_path)  << "\""
      <<   ", \"output_ct\": \"" << json_escape(args.output_ct_path) << "\""
      << "},\n";
    f << "  \"key_load_ms\": " << key_load_ms << ",\n";

    f << "  \"totals\": {\n";
    f << "    \"per_iter_ms\": ";  write_vec(f, total_per_iter_ms);  f << ",\n";
    f << "    \"stats_ms\": ";     write_stats(f, compute_stats(total_per_iter_ms));  f << ",\n";
    f << "    \"bootstrap_per_iter_ms\": ";  write_vec(f, bootstrap_per_iter_ms);  f << ",\n";
    f << "    \"bootstrap_stats_ms\": ";     write_stats(f, compute_stats(bootstrap_per_iter_ms));  f << "\n";
    f << "  },\n";

    f << "  \"phases\": {\n";
    bool first = true;
    for (const auto& phase : kPhases) {
        if (!first) f << ",\n";
        first = false;
        const auto& per_iter = phase_per_iter_ms.at(phase.name);
        f << "    \"" << phase.name << "\": {";
        f << "\"per_iter_ms\": ";  write_vec(f, per_iter);
        f << ", \"stats_ms\": ";   write_stats(f, compute_stats(per_iter));
        f << ", \"peak_rss_kib\": " << phase_peak_rss_kib.at(phase.name);
        f << "}";
    }
    f << "\n  },\n";

    f << "  \"layers\": {\n";
    first = true;
    for (const auto& ln : layers.order) {
        if (!first) f << ",\n";
        first = false;
        const auto& rec = layers.by_name.at(ln);
        f << "    \"" << ln << "\": {";
        f << "\"per_iter_ms\": ";  write_vec(f, rec.per_iter_ms);
        f << ", \"stats_ms\": ";   write_stats(f, compute_stats(rec.per_iter_ms));
        f << ", \"peak_rss_kib\": " << rec.peak_rss_kib;
        f << ", \"is_bootstrap\": " << (rec.is_bootstrap ? "true" : "false");
        f << "}";
    }
    f << "\n  },\n";

    // ---- ops_breakdown: per-iter (count, total_ms) for each wrapped
    // CKKS primitive (rotate / fast_rot_precompute / fast_rot /
    // mult_ct_pt / bootstrap / chebyshev), plus stats over the per-iter
    // totals. The _keyswitch_total field aggregates the three rotation
    // buckets so the article can quote a single "key-switching ms" number
    // without having to re-sum on the Python side.
    f << "  \"ops_breakdown\": {\n";
    const size_t kN = static_cast<size_t>(op_prof::Op::_Count);
    bool first_op = true;
    for (size_t i = 0; i < kN; ++i) {
        const op_prof::Op op = static_cast<op_prof::Op>(i);
        std::vector<double> per_iter_ms;
        std::vector<double> per_iter_count;
        per_iter_ms.reserve(ops_per_iter.size());
        per_iter_count.reserve(ops_per_iter.size());
        for (const auto& snap : ops_per_iter) {
            per_iter_ms.push_back(snap.total_ms(op));
            per_iter_count.push_back(
                static_cast<double>(snap.count[i]));
        }
        if (!first_op) f << ",\n";
        first_op = false;
        f << "    \"" << op_prof::name(op) << "\": {";
        f << "\"per_iter_count\": "; write_vec(f, per_iter_count);
        f << ", \"per_iter_ms\": ";  write_vec(f, per_iter_ms);
        f << ", \"stats_ms\": ";     write_stats(f, compute_stats(per_iter_ms));
        f << "}";
    }
    // Aggregate key-switching: rotate + fast_rot_precompute + fast_rot.
    std::vector<double> ks_per_iter_ms;
    ks_per_iter_ms.reserve(ops_per_iter.size());
    for (const auto& snap : ops_per_iter) {
        ks_per_iter_ms.push_back(snap.keyswitch_ms());
    }
    f << ",\n    \"_keyswitch_total\": {";
    f << "\"per_iter_ms\": "; write_vec(f, ks_per_iter_ms);
    f << ", \"stats_ms\": ";  write_stats(f, compute_stats(ks_per_iter_ms));
    f << "}";
    f << ",\n    \"_note\": \"rotate/fast_rot/fast_rot_precompute are the explicit "
         "key-switch sites in our CNN code; ct*pt EvalMult does NOT key-switch; "
         "rotations + relinearizations inside EvalBootstrap and EvalChebyshevSeries "
         "are folded into those outer buckets, not split out.\"";
    f << "\n  },\n";

    f << "  \"peak_rss_kib_global\": " << peak_rss_kib_global << "\n";
    f << "}\n";
}

}  // namespace


int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);

    try {
        using clock = std::chrono::steady_clock;

        // ---- one-shot key load (excluded from inference totals) ----
        CkksContext ctx;
        const auto t_keyload0 = clock::now();
        load_for_inference(ctx);
        ctx.cache_chebyshev_coefficients(kChebCoefPath);
        const auto t_keyload1 = clock::now();
        const double key_load_ms =
            std::chrono::duration<double, std::milli>(t_keyload1 - t_keyload0).count();
        std::printf("[setup] rotation-key bundles loaded in %.1f s\n", key_load_ms / 1000.0);
        std::fflush(stdout);

        // ---- read input ciphertext once (server-side handoff) ----
        if (!fs::exists(args.input_ct_path)) {
            throw std::runtime_error(
                std::string("missing input ciphertext ") + args.input_ct_path +
                "\n  Generate it on the client with he_cnn_client_encrypt.");
        }
        Ctxt b1_input = ctx.read_ciphertext(args.input_ct_path);
        fs::create_directories(fs::path(args.output_ct_path).parent_path());

        // ---- per-layer registry (insertion order = execution order) ----
        // 22 layers — encrypt (client) and decrypt (client) are not
        // measured here; this binary only times server work.
        LayerMap layers;
        layers.add("b1c1",     false);
        layers.add("b1a1",     false);
        layers.add("b1c2",     false);
        layers.add("b1a2",     false);
        layers.add("b12_pool", false);
        layers.add("b12_boot", true);
        layers.add("b12_mask", false);
        layers.add("b2c1",     false);
        layers.add("b2_boot1", true);
        layers.add("b2a1",     false);
        layers.add("b2c2",     false);
        layers.add("b2_boot2", true);
        layers.add("b2a2",     false);
        layers.add("b2_boot3", true);  // extra boot before b23 avgpool (depth-control)
        layers.add("b23_pool", false);
        layers.add("b23_boot", true);
        layers.add("b23_mask", false);
        layers.add("b3c1",     false);
        layers.add("b3_boot",  true);
        layers.add("b3a",      false);
        layers.add("gap",      false);
        layers.add("fc",       false);

        // ---- iterations ----
        std::vector<double> total_per_iter_ms;
        total_per_iter_ms.reserve(args.iters);

        // Per-iter snapshots of op_profiler. Enable now; reset at the top
        // of each iter so the snapshot at iter end contains exactly that
        // iter's CKKS primitive counts/times.
        std::vector<op_prof::Snapshot> ops_per_iter;
        ops_per_iter.reserve(args.iters);
        op_prof::enable(!args.no_profile);

        Ctxt fc_ct;  // last iter's FC output — serialized after the loop.

        for (int it = 0; it < args.iters; ++it) {
            std::printf("\n=== iter %d/%d (img%04d) ===\n",
                        it + 1, args.iters, args.img_idx);
            std::fflush(stdout);
            op_prof::reset();
            const auto t_iter0 = clock::now();

            // CKKS evaluation ops don't mutate the input ciphertext, so
            // each iter starts from the same b1_input we deserialized
            // once above.
            Ctxt b1_act2;
            TIME_LAYER(layers, "b1c1",     { b1_act2 = conv_block_b1(ctx, "block1-conv1", b1_input); });
            TIME_LAYER(layers, "b1a1",     { b1_act2 = cheb_activation(ctx, b1_act2); });
            TIME_LAYER(layers, "b1c2",     { b1_act2 = conv_block_b1(ctx, "block1-conv2", b1_act2); });
            TIME_LAYER(layers, "b1a2",     { b1_act2 = cheb_activation(ctx, b1_act2); });

            Ctxt b12_out;
            TIME_LAYER(layers, "b12_pool", {
                b12_out = pool_repack_stride2(ctx, kBlock1ImgWidth,
                                              kBlock1Spatial, kBlock1Channels,
                                              b1_act2);
            });
            b1_act2 = Ctxt();
            TIME_LAYER(layers, "b12_boot", { b12_out = ctx.refresh_via_bootstrap(b12_out); });
            TIME_LAYER(layers, "b12_mask", {
                b12_out = zero_slots_at_or_above(ctx, kBlock1PoolUsedSlots, b12_out);
            });

            Ctxt b2_act2;
            TIME_LAYER(layers, "b2c1", {
                b2_act2 = conv_doubling(ctx, "block2-conv1",
                                        kBlock2ImgWidth, kBlock2Channels,
                                        b12_out);
            });
            b12_out = Ctxt();
            TIME_LAYER(layers, "b2_boot1", { b2_act2 = ctx.refresh_via_bootstrap(b2_act2); });
            TIME_LAYER(layers, "b2a1",     { b2_act2 = cheb_activation(ctx, b2_act2); });
            TIME_LAYER(layers, "b2c2",     { b2_act2 = conv_block_b2(ctx, "block2-conv2", b2_act2); });
            TIME_LAYER(layers, "b2_boot2", { b2_act2 = ctx.refresh_via_bootstrap(b2_act2); });
            TIME_LAYER(layers, "b2a2",     { b2_act2 = cheb_activation(ctx, b2_act2); });
            // Extra bootstrap before the b23 avgpool. Required to keep
            // the multiplicative chain under OpenFHE 1.5.1's empirical
            // mult_depth=25 ceiling at ring 2^16 + HEStd_128_classic.
            TIME_LAYER(layers, "b2_boot3", { b2_act2 = ctx.refresh_via_bootstrap(b2_act2); });

            Ctxt b23_out;
            TIME_LAYER(layers, "b23_pool", {
                b23_out = pool_repack_stride2(ctx, kBlock2ImgWidth,
                                              kBlock2Spatial, kBlock2Channels,
                                              b2_act2);
            });
            b2_act2 = Ctxt();
            TIME_LAYER(layers, "b23_boot", { b23_out = ctx.refresh_via_bootstrap(b23_out); });
            TIME_LAYER(layers, "b23_mask", {
                b23_out = zero_slots_at_or_above(ctx, kBlock2PoolUsedSlots, b23_out);
            });

            Ctxt b3_act;
            TIME_LAYER(layers, "b3c1", {
                b3_act = conv_doubling(ctx, "block3-conv1",
                                       kBlock3ImgWidth, kBlock3Channels,
                                       b23_out);
            });
            b23_out = Ctxt();
            TIME_LAYER(layers, "b3_boot", { b3_act = ctx.refresh_via_bootstrap(b3_act); });
            TIME_LAYER(layers, "b3a",     { b3_act = cheb_activation(ctx, b3_act); });

            Ctxt gap_ct;
            TIME_LAYER(layers, "gap", {
                gap_ct = global_avg_pool(ctx, kBlock3Spatial, kBlock3Channels, b3_act);
            });
            b3_act = Ctxt();
            TIME_LAYER(layers, "fc",      { fc_ct = linear_readout(ctx, gap_ct); });
            gap_ct = Ctxt();

            const auto t_iter1 = clock::now();
            const double iter_ms =
                std::chrono::duration<double, std::milli>(t_iter1 - t_iter0).count();
            total_per_iter_ms.push_back(iter_ms);
            ops_per_iter.push_back(op_prof::snapshot());

            std::printf("[iter %d/%d] %.1f s  fc level=%lu\n",
                        it + 1, args.iters, iter_ms / 1000.0,
                        static_cast<unsigned long>(fc_ct->GetLevel()));
            op_prof::dump_table(std::cout,
                                "[ops] CKKS primitive breakdown (this iter):");
            std::fflush(stdout);
        }
        op_prof::enable(false);

        // ---- write encrypted logits ciphertext for the client to decrypt ----
        ctx.write_ciphertext(fc_ct, args.output_ct_path);
        std::printf("[bench] wrote output ciphertext %s\n",
                    args.output_ct_path.c_str());
        std::fflush(stdout);

        // ---- derive bootstrap totals + phase aggregates from layer data ----
        std::vector<double> bootstrap_per_iter_ms(args.iters, 0.0);
        for (const auto& ln : layers.order) {
            const auto& rec = layers.by_name.at(ln);
            if (!rec.is_bootstrap) continue;
            for (int it = 0; it < args.iters; ++it) {
                bootstrap_per_iter_ms[it] += rec.per_iter_ms[it];
            }
        }

        std::map<std::string, std::vector<double>> phase_per_iter_ms;
        std::map<std::string, long> phase_peak_rss_kib;
        for (const auto& phase : kPhases) {
            std::vector<double> per_iter(args.iters, 0.0);
            long peak_rss = 0;
            for (const auto& ln : phase.layer_names) {
                const auto& rec = layers.by_name.at(ln);
                for (int it = 0; it < args.iters; ++it) {
                    per_iter[it] += rec.per_iter_ms[it];
                }
                if (rec.peak_rss_kib > peak_rss) peak_rss = rec.peak_rss_kib;
            }
            phase_per_iter_ms[phase.name] = std::move(per_iter);
            phase_peak_rss_kib[phase.name] = peak_rss;
        }

        const long peak_rss_global = read_proc_status_kib("VmHWM");

        write_json(args.out_path, args, key_load_ms,
                   total_per_iter_ms, bootstrap_per_iter_ms,
                   phase_per_iter_ms, phase_peak_rss_kib,
                   layers, ops_per_iter, peak_rss_global);

        std::printf("\n[bench] wrote %s  (global peak_rss=%.1f GiB)\n",
                    args.out_path.c_str(),
                    peak_rss_global / 1024.0 / 1024.0);
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 3;
    }
}
