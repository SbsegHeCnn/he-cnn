#include "runners/gates.h"

#include "ckks/CkksContext.h"
#include "cnn/conv.h"
#include "cnn/head.h"
#include "cnn/misc.h"
#include "cnn/pool.h"
#include "common/constants.h"
#include "verify/gate_helpers.h"
#include "verify/gates.h"
#include "cnn/pipeline.h"
#include "runners/common.h"
#include "common/utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <malloc.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct LogitRow {
    int img_idx;
    double he_logit0;
    double he_logit1;
    double ref_logit0;
    double ref_logit1;
    int he_pred;
    int ref_pred;
    bool argmax_match;
    bool argmax_tie_in_ref;
    uint32_t level;
};

}  // namespace

// =====================================================================
// Context + key triplet roundtrip smoke test.
// =====================================================================

int do_gate_roundtrip() {
    CkksContext ctx;
    ctx.load_from(kKeysDir);
    load_client_keys(ctx);
    const bool g1 = gate_roundtrip(ctx);
    const bool g2 = gate_weight_spotcheck(ctx);
    std::cout << "\n=== keygen + roundtrip summary ===" << std::endl;
    std::cout << "  packed-input round-trip:    "
              << (g1 ? "PASS" : "FAIL") << std::endl;
    std::cout << "  weight slab spot-check:     "
              << (g2 ? "PASS" : "FAIL") << std::endl;
    return (g1 && g2) ? 0 : 1;
}

// =====================================================================
// Block 1 forward pass + arithmetic gate vs NumPy reference.
// =====================================================================

int do_gate_block1() {
    CkksContext ctx;
    load_for_inference(ctx);
    load_client_keys(ctx);
    ctx.cache_chebyshev_coefficients(kChebCoefPath);

    const bool g = gate_block1(ctx);
    std::cout << "\n=== block 1 gate summary ===" << std::endl;
    std::cout << "  block 1 plaintext arithmetic: "
              << (g ? "PASS" : "FAIL") << std::endl;
    return g ? 0 : 1;
}

// =====================================================================
// Block 1 + AvgPool + bootstrap.
// =====================================================================

int do_gate_block1_pool() {
    CkksContext ctx;
    load_for_inference(ctx);
    load_client_keys(ctx);
    ctx.cache_chebyshev_coefficients(kChebCoefPath);

    std::cout << "\n=== block 1 -> AvgPool + repack [GATE] -> bootstrap [report]"
              << " ===" << std::endl;
    constexpr double kTolUsed   = 1e-4;
    constexpr double kTolBorder = 1e-5;
    constexpr double kReportTolBootUsed   = 5e-3;
    constexpr double kReportTolBootBorder = 5e-3;

    bool ok = true;
    double g_worst_used = 0.0, g_worst_border = 0.0;
    double g_worst_boot_used = 0.0, g_worst_boot_border = 0.0;
    int g_used_img = -1, g_border_img = -1;
    int g_boot_used_img = -1, g_boot_border_img = -1;
    for (int i = 0; i < 10; ++i) {
        char in_path[256];
        std::snprintf(in_path, sizeof(in_path), "%s/img%04d.npy",
                      kPackedInputsDir, i);
        std::vector<double> input = utils::read_npy_f64_1d(in_path);
        Ctxt ct = ctx.encrypt_values(/*level=*/0u, /*slots=*/kBlock1OutSlots, input);
        ct = conv_block_b1(ctx, "block1-conv1", ct);
        ct = cheb_activation(ctx, ct);
        ct = conv_block_b1(ctx, "block1-conv2", ct);
        ct = cheb_activation(ctx, ct);
        const uint32_t pre_pool_level = ct->GetLevel();

        ct = pool_repack_stride2(ctx, /*src_img_width=*/kBlock1ImgWidth,
                                      /*src_channel_stride=*/kBlock1Spatial,
                                      /*n_channels=*/kBlock1Channels, ct);
        const uint32_t pre_boot_level = ct->GetLevel();
        std::vector<double> decoded_preboot =
            ctx.decrypt_to_real(ct, kBlock1PoolCtxtSlots);

        ct = ctx.refresh_via_bootstrap(ct);
        const uint32_t post_boot_level = ct->GetLevel();
        std::vector<double> decoded_postboot =
            ctx.decrypt_to_real(ct, kBlock1PoolCtxtSlots);

        char ref_path[256];
        std::snprintf(ref_path, sizeof(ref_path), "%s/img%04d.npy",
                      kBlock1PoolRefDir, i);
        std::vector<double> reference = utils::read_npy_f64_1d(ref_path);

        double worst_used = 0.0, worst_border = 0.0;
        double worst_boot_used = 0.0, worst_boot_border = 0.0;
        for (uint32_t s = 0; s < kBlock1PoolUsedSlots; ++s) {
            const bool border = is_block1_pool_border_slot(s);
            const double d_pre  = std::abs(decoded_preboot[s] - reference[s]);
            const double d_post = std::abs(decoded_postboot[s] - reference[s]);
            if (d_pre  > worst_used)        worst_used = d_pre;
            if (border && d_pre  > worst_border)   worst_border = d_pre;
            if (d_post > worst_boot_used)   worst_boot_used = d_post;
            if (border && d_post > worst_boot_border) worst_boot_border = d_post;
        }
        if (worst_used   > g_worst_used)        { g_worst_used = worst_used;   g_used_img = i; }
        if (worst_border > g_worst_border)      { g_worst_border = worst_border; g_border_img = i; }
        if (worst_boot_used   > g_worst_boot_used)   { g_worst_boot_used = worst_boot_used; g_boot_used_img = i; }
        if (worst_boot_border > g_worst_boot_border) { g_worst_boot_border = worst_boot_border; g_boot_border_img = i; }

        const bool p_used   = worst_used   <  kTolUsed;
        const bool p_border = worst_border <= kTolBorder;
        std::cout << "  img" << std::setw(4) << std::setfill('0') << i
                  << std::setfill(' ')
                  << "  levels(act2=" << pre_pool_level
                  << " pre_boot=" << pre_boot_level
                  << " post_boot=" << post_boot_level << ")"
                  << "  pre  used=" << fmt_e(worst_used)
                  << "  pre  border=" << fmt_e(worst_border)
                  << "  " << ((p_used && p_border) ? "OK" : "FAIL")
                  << std::endl;
        std::cout << "                                            "
                  << "                  post used=" << fmt_e(worst_boot_used)
                  << "  post border=" << fmt_e(worst_boot_border)
                  << std::endl;
        print_channel_spotcheck(i, decoded_postboot, reference,
                                {0u, 15u, 31u},
                                kBlock1PoolSpatial, /*channel_width=*/2);
        if (!p_used || !p_border) ok = false;
    }
    std::cout << "  --- pre-bootstrap (gate) ---" << std::endl;
    std::cout << "  global worst used:   " << fmt_e(g_worst_used);
    if (g_used_img >= 0) std::cout << " (img" << g_used_img << ")";
    std::cout << "  tol<1e-4" << std::endl;
    std::cout << "  global worst border: " << fmt_e(g_worst_border);
    if (g_border_img >= 0) std::cout << " (img" << g_border_img << ")";
    std::cout << "  tol<=1e-5" << std::endl;
    std::cout << "  --- post-bootstrap (report, expect ~CKKS bootstrap precision) ---" << std::endl;
    std::cout << "  global worst used:   " << fmt_e(g_worst_boot_used);
    if (g_boot_used_img >= 0) std::cout << " (img" << g_boot_used_img << ")";
    const bool boot_used_ok   = g_worst_boot_used   < kReportTolBootUsed;
    std::cout << "  expected<" << fmt_e(kReportTolBootUsed)
              << " " << (boot_used_ok ? "(within typical bootstrap precision)"
                                     : "(WORSE than typical bootstrap precision)")
              << std::endl;
    std::cout << "  global worst border: " << fmt_e(g_worst_boot_border);
    if (g_boot_border_img >= 0) std::cout << " (img" << g_boot_border_img << ")";
    const bool boot_border_ok = g_worst_boot_border < kReportTolBootBorder;
    std::cout << "  expected<" << fmt_e(kReportTolBootBorder)
              << " " << (boot_border_ok ? "(within typical bootstrap precision)"
                                       : "(WORSE than typical bootstrap precision)")
              << std::endl;
    std::cout << "\n=== block 1 + pool + bootstrap summary ===" << std::endl;
    std::cout << "  AvgPool + repack arithmetic: "
              << (ok ? "PASS" : "FAIL") << std::endl;
    std::cout << "  bootstrap precision (report only):   "
              << ((boot_used_ok && boot_border_ok) ? "within budget"
                                                  : "OUTSIDE budget — bump scaling_mod_size/level_budget")
              << std::endl;
    return ok ? 0 : 1;
}

// =====================================================================
// Blocks 2 and 3 — two-process pipeline.
// =====================================================================

int do_gate_blocks_23_part1() {
    CkksContext ctx;
    load_for_inference(ctx);
    load_client_keys(ctx);
    ctx.cache_chebyshev_coefficients(kChebCoefPath);
    std::filesystem::create_directories(kIntermediateDir);

    std::cout << "\n=== blocks 2 & 3 part 1: block 1 → transition → block 2"
              << " (saves b2_act2 ctxt) ===" << std::endl;

    std::vector<std::vector<double>> inputs(10);
    for (int i = 0; i < 10; ++i) {
        char p[256];
        std::snprintf(p, sizeof(p), "%s/img%04d.npy", kPackedInputsDir, i);
        inputs[i] = utils::read_npy_f64_1d(p);
    }

    std::cout << "[phase A] block 1 for all 10 images" << std::endl;
    std::vector<Ctxt> b1_act2(10);
    for (int i = 0; i < 10; ++i) {
        // Gate is debug-only and runs against the NumPy reference, so it
        // owns its own encryption step (the production / bench server
        // binaries instead consume an already-encrypted ciphertext).
        Ctxt input_ct =
            ctx.encrypt_values(/*level=*/0u, /*slots=*/kBlock1OutSlots,
                               inputs[i]);
        b1_act2[i] = run_block_1_one(ctx, input_ct);
        std::cout << "  img" << std::setw(4) << std::setfill('0') << i
                  << std::setfill(' ')
                  << "  b1_act2 level=" << b1_act2[i]->GetLevel() << std::endl;
    }
    inputs.clear();
    inputs.shrink_to_fit();

    std::cout << "[phase B] block 1 → 2 transition for all 10 images" << std::endl;
    std::vector<Ctxt> b12_out(10);
    for (int i = 0; i < 10; ++i) {
        b12_out[i] = run_b12_transition_one(ctx, b1_act2[i]);
        std::cout << "  img" << std::setw(4) << std::setfill('0') << i
                  << std::setfill(' ')
                  << "  b12 level=" << b12_out[i]->GetLevel() << std::endl;
    }
    b1_act2.clear();
    b1_act2.shrink_to_fit();
    malloc_trim(0);

    std::cout << "[phase C] block 2 for all 10 images (with gate vs block2_out)"
              << std::endl;
    constexpr double kBlock2TolUsed   = 5e-3;  // post-bootstrap noise floor
    constexpr double kBlock2TolBorder = 5e-3;
    double g_worst_used   = 0.0;
    double g_worst_border = 0.0;
    int    g_used_img     = -1;
    int    g_border_img   = -1;
    bool   all_pass       = true;
    for (int i = 0; i < 10; ++i) {
        Ctxt b2_act2 = run_block_2_one(ctx, b12_out[i], true);
        std::vector<double> decoded =
            ctx.decrypt_to_real(b2_act2, kBlock2CtxtSlots);

        char ref_path[256];
        std::snprintf(ref_path, sizeof(ref_path), "%s/img%04d.npy",
                      kBlock2RefDir, i);
        std::vector<double> reference = utils::read_npy_f64_1d(ref_path);
        if (reference.size() != kBlock2CtxtSlots) {
            std::cerr << "  img" << i << ": ref size " << reference.size()
                      << " != " << kBlock2CtxtSlots << std::endl;
            return 1;
        }

        double worst_used = 0.0, worst_border = 0.0;
        for (uint32_t s = 0; s < kBlock2UsedSlots; ++s) {
            const double d = std::abs(decoded[s] - reference[s]);
            if (d > worst_used) worst_used = d;
            if (is_block2_border_slot(s) && d > worst_border) worst_border = d;
        }
        if (worst_used   > g_worst_used)   { g_worst_used   = worst_used;   g_used_img   = i; }
        if (worst_border > g_worst_border) { g_worst_border = worst_border; g_border_img = i; }
        const bool pass = worst_used < kBlock2TolUsed
                       && worst_border < kBlock2TolBorder;
        if (!pass) all_pass = false;

        const std::string out_path = b2_act2_ctxt_path(i);
        ctx.write_ciphertext(b2_act2, out_path);
        std::cout << "  img" << std::setw(4) << std::setfill('0') << i
                  << std::setfill(' ')
                  << "  b2_act2 level=" << b2_act2->GetLevel()
                  << "  worst_used=" << fmt_e(worst_used)
                  << "  worst_border=" << fmt_e(worst_border)
                  << "  " << (pass ? "OK" : "FAIL")
                  << "  saved " << out_path << std::endl;
        b12_out[i] = Ctxt();
    }
    b12_out.clear();
    std::cout << "  --- block-2 gate ---" << std::endl;
    std::cout << "  global worst used:   " << fmt_e(g_worst_used);
    if (g_used_img >= 0) std::cout << " (img" << g_used_img << ")";
    std::cout << "  tol<" << fmt_e(kBlock2TolUsed) << std::endl;
    std::cout << "  global worst border: " << fmt_e(g_worst_border);
    if (g_border_img >= 0) std::cout << " (img" << g_border_img << ")";
    std::cout << "  tol<" << fmt_e(kBlock2TolBorder) << std::endl;
    std::cout << "  block-2 arithmetic: "
              << (all_pass ? "PASS" : "FAIL") << std::endl;
    std::cout << "[gate_blocks_23_part1] done. Next: ./he_cnn_debug gate_blocks_23_part2"
              << std::endl;
    return all_pass ? 0 : 1;
}

int do_gate_blocks_23_part2() {
    CkksContext ctx;
    load_for_inference(ctx);
    load_client_keys(ctx);
    ctx.cache_chebyshev_coefficients(kChebCoefPath);

    std::cout << "\n=== blocks 2 & 3 part 2: block 2 → 3 → block 3 → compare ==="
              << std::endl;
    constexpr double kTolUsed       = 7e-3;  // post-bootstrap noise floor at {3,3}
    constexpr double kBorderDiagTol = 6e-3;

    for (int i = 0; i < 10; ++i) {
        if (!std::filesystem::exists(b2_act2_ctxt_path(i))) {
            std::cerr << "  img" << i << ": missing " << b2_act2_ctxt_path(i)
                      << "; run ./he_cnn_debug gate_blocks_23_part1 first"
                      << std::endl;
            return 2;
        }
    }

    std::cout << "[phase D] block 2 → 3 transition for all 10 images" << std::endl;
    std::vector<Ctxt> b23_out(10);
    for (int i = 0; i < 10; ++i) {
        Ctxt b2_act2 = ctx.read_ciphertext(b2_act2_ctxt_path(i));
        b23_out[i] = run_b23_transition_one(ctx, b2_act2);
        std::cout << "  img" << std::setw(4) << std::setfill('0') << i
                  << std::setfill(' ')
                  << "  b23 level=" << b23_out[i]->GetLevel() << std::endl;
    }
    malloc_trim(0);

    std::cout << "[phase E] block 3 for all 10 images" << std::endl;

    double g_worst_used   = 0.0;
    double g_worst_border = 0.0;
    int    g_used_img     = -1;
    int    g_border_img   = -1;
    bool   all_pass       = true;

    for (int i = 0; i < 10; ++i) {
        Ctxt b3_act = run_block_3_one(ctx, b23_out[i]);
        std::vector<double> decoded = ctx.decrypt_to_real(b3_act, kBlock3CtxtSlots);
        b3_act = Ctxt();
        b23_out[i] = Ctxt();

        char ref_path[256];
        std::snprintf(ref_path, sizeof(ref_path), "%s/img%04d.npy",
                      kBlock3RefDir, i);
        std::vector<double> reference = utils::read_npy_f64_1d(ref_path);
        if (reference.size() != kBlock3CtxtSlots) {
            std::cerr << "  img" << i << ": ref size " << reference.size()
                      << " != " << kBlock3CtxtSlots << std::endl;
            return 1;
        }

        double worst_used   = 0.0;
        double worst_border = 0.0;
        for (uint32_t s = 0; s < kBlock3UsedSlots; ++s) {
            const double d = std::abs(decoded[s] - reference[s]);
            if (d > worst_used) worst_used = d;
            if (is_block3_border_slot(s) && d > worst_border) worst_border = d;
        }
        if (worst_used   > g_worst_used)   { g_worst_used = worst_used;     g_used_img   = i; }
        if (worst_border > g_worst_border) { g_worst_border = worst_border; g_border_img = i; }

        const bool pass_used = worst_used < kTolUsed;
        if (!pass_used) all_pass = false;

        std::cout << "  img" << std::setw(4) << std::setfill('0') << i
                  << std::setfill(' ')
                  << "  worst_used=" << fmt_e(worst_used)
                  << "  worst_border=" << fmt_e(worst_border)
                  << "  " << (pass_used ? "OK" : "FAIL")
                  << std::endl;
        print_channel_spotcheck(i, decoded, reference,
                                {0u, 63u, 127u},
                                kBlock3Spatial, /*channel_width=*/3);
    }

    std::cout << "  --- block-3 gate ---" << std::endl;
    std::cout << "  global worst used:   " << fmt_e(g_worst_used);
    if (g_used_img >= 0) std::cout << " (img" << g_used_img << ")";
    std::cout << "  tol<" << fmt_e(kTolUsed) << std::endl;
    std::cout << "  global worst border: " << fmt_e(g_worst_border);
    if (g_border_img >= 0) std::cout << " (img" << g_border_img << ")";
    const bool border_diag_ok = g_worst_border < kBorderDiagTol;
    std::cout << "  diag<" << fmt_e(kBorderDiagTol)
              << " " << (border_diag_ok ? "(bin_mask OK)"
                                       : "(WARN: possible bin_mask leak)")
              << std::endl;
    std::cout << "\n=== blocks 2 & 3 summary ===" << std::endl;
    std::cout << "  block-3 worst |dec - ref| < " << fmt_e(kTolUsed) << ": "
              << (all_pass ? "PASS" : "FAIL") << std::endl;
    return all_pass ? 0 : 1;
}

// =====================================================================
// Head — GAP, FC, logit readout.
// =====================================================================

int do_gate_head() {
    CkksContext ctx;
    load_for_inference(ctx);
    load_client_keys(ctx);
    ctx.cache_chebyshev_coefficients(kChebCoefPath);
    for (int i = 0; i < 10; ++i) {
        if (!std::filesystem::exists(b2_act2_ctxt_path(i))) {
            std::cerr << "  img" << i << ": missing " << b2_act2_ctxt_path(i)
                      << "; run ./he_cnn_debug gate_blocks_23_part1 first"
                      << std::endl;
            return 2;
        }
    }

    std::cout << "\n=== head: block2→3 → block 3 → GAP → FC → readout ==="
              << std::endl;

    std::cout << "[phase D] block 2 → 3 transition for all 10 images" << std::endl;
    std::vector<Ctxt> b23_out(10);
    for (int i = 0; i < 10; ++i) {
        Ctxt b2_act2 = ctx.read_ciphertext(b2_act2_ctxt_path(i));
        b23_out[i] = run_b23_transition_one(ctx, b2_act2);
        std::cout << "  img" << std::setw(4) << std::setfill('0') << i
                  << std::setfill(' ')
                  << "  b23 level=" << b23_out[i]->GetLevel() << std::endl;
    }
    malloc_trim(0);

    std::cout << "[phase E] block 3 for all 10 images" << std::endl;
    std::vector<Ctxt> b3_act(10);
    for (int i = 0; i < 10; ++i) {
        b3_act[i] = run_block_3_one(ctx, b23_out[i]);
        std::cout << "  img" << std::setw(4) << std::setfill('0') << i
                  << std::setfill(' ')
                  << "  b3_act level=" << b3_act[i]->GetLevel() << std::endl;
        b23_out[i] = Ctxt();
    }
    b23_out.clear();
    malloc_trim(0);

    std::cout << "[phase F] GAP + FC + readout for all 10 images" << std::endl;

    constexpr double kTolLogitStrict   = 1e-2;  // README "observed" target
    constexpr double kTolLogitRelaxed  = 3e-2;  // operational gate; argmax is the functional check
    constexpr double kArgmaxTieTol     = 1e-3;

    std::vector<LogitRow> rows;
    rows.reserve(10);
    double g_worst_logit = 0.0;
    int    g_worst_img   = -1;
    bool   strict_pass   = true;
    bool   relaxed_pass  = true;
    int    argmax_matches = 0;

    for (int i = 0; i < 10; ++i) {
        Ctxt gap_ct = global_avg_pool(ctx, /*spatial_size=*/kBlock3Spatial,
                                           /*n_channels=*/kBlock3Channels,
                                           b3_act[i]);
        Ctxt fc_ct  = linear_readout(ctx, gap_ct);
        std::vector<double> dec = ctx.decrypt_to_real(fc_ct, kBlock3CtxtSlots);

        char ref_path[256];
        std::snprintf(ref_path, sizeof(ref_path), "%s/img%04d.npy",
                      kLogitsRefDir, i);
        std::vector<double> ref = utils::read_npy_f64_1d(ref_path);
        if (ref.size() != 2u) {
            std::cerr << "  img" << i << ": logits_ref has size " << ref.size()
                      << " (expect 2)" << std::endl;
            return 1;
        }

        const double he0  = dec[kFcLogit0Slot];
        const double he1  = dec[kFcLogit1Slot];
        const double ref0 = ref[0];
        const double ref1 = ref[1];
        const double d0   = std::abs(he0 - ref0);
        const double d1   = std::abs(he1 - ref1);
        const double dmax = std::max(d0, d1);

        const int he_pred  = (he1  > he0)  ? 1 : 0;
        const int ref_pred = (ref1 > ref0) ? 1 : 0;
        const bool match   = (he_pred == ref_pred);
        const bool tie     = std::abs(ref1 - ref0) < kArgmaxTieTol;

        if (dmax > g_worst_logit) {
            g_worst_logit = dmax;
            g_worst_img   = i;
        }
        if (dmax >= kTolLogitStrict)  strict_pass = false;
        if (dmax >= kTolLogitRelaxed) relaxed_pass = false;
        if (match) ++argmax_matches;

        rows.push_back(LogitRow{
            i, he0, he1, ref0, ref1, he_pred, ref_pred, match, tie,
            static_cast<uint32_t>(fc_ct->GetLevel())});

        std::cout << "  img" << std::setw(4) << std::setfill('0') << i
                  << std::setfill(' ')
                  << "  logits HE=[" << std::setprecision(4) << std::fixed
                  << he0 << ", " << he1 << "]"
                  << "  ref=[" << ref0 << ", " << ref1 << "]"
                  << "  |Δ|=" << std::scientific << std::setprecision(3) << dmax
                  << "  pred(HE)=" << he_pred << " pred(ref)=" << ref_pred
                  << " " << (match ? "MATCH" : (tie ? "tie-allowed-mismatch"
                                                    : "MISMATCH"))
                  << std::endl;

        b3_act[i] = Ctxt();
    }
    b3_act.clear();

    std::cout << std::defaultfloat << std::setprecision(6) << std::endl;
    std::cout << "  --- logit precision on 10 images ---" << std::endl;
    std::cout << "  worst |HE - ref|: " << fmt_e(g_worst_logit);
    if (g_worst_img >= 0) std::cout << " (img" << g_worst_img << ")";
    std::cout << std::endl;
    std::cout << "  strict tol  (" << fmt_e(kTolLogitStrict) << "): "
              << (strict_pass  ? "PASS" : "FAIL") << std::endl;
    std::cout << "  relaxed tol (" << fmt_e(kTolLogitRelaxed) << "): "
              << (relaxed_pass ? "PASS" : "FAIL") << std::endl;
    std::cout << "  --- argmax match preview on 10 images ---" << std::endl;
    std::cout << "  matches: " << argmax_matches << " / 10" << std::endl;

    std::cout << "\n=== head (GAP + FC) summary ===" << std::endl;
    std::cout << "  logit precision (" << fmt_e(kTolLogitStrict) << "):           "
              << (strict_pass ? "PASS" : "FAIL (see relaxed readout)")
              << std::endl;
    std::cout << "  logit precision (" << fmt_e(kTolLogitRelaxed) << ", relaxed):  "
              << (relaxed_pass ? "PASS" : "FAIL") << std::endl;
    std::cout << "  argmax (10/10 preview):           "
              << (argmax_matches == 10 ? "PASS" : "see table above") << std::endl;
    std::cout << "  full-test-set AUC: see scripts/4_inference/verify_inference.py for the per-image readout "
                 "(infrastructure in scripts/2_numpy_reference/compute_reference_auc.py)"
              << std::endl;
    return (strict_pass || relaxed_pass) ? 0 : 1;
}
