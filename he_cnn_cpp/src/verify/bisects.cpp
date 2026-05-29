// Per-op bisect runners — implementation. See bisects.h for intent.

#include "verify/bisects.h"

#include "ckks/CkksContext.h"
#include "cnn/conv.h"
#include "cnn/head.h"
#include "cnn/misc.h"
#include "cnn/pool.h"
#include "common/constants.h"
#include "verify/gate_helpers.h"
#include "runners/common.h"   // b2_act2_ctxt_path, load_for_inference
#include "common/utils.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <malloc.h>
#include <map>
#include <string>
#include <vector>

int do_bisect_block1() {
    CkksContext ctx;
    load_for_inference(ctx);
    load_client_keys(ctx);
    ctx.cache_chebyshev_coefficients(kChebCoefPath);

    const std::string out_dir = "../../outputs/4_he_bisect";
    std::filesystem::create_directories(out_dir);

    char in_path[256];
    std::snprintf(in_path, sizeof(in_path), "%s/img%04d.npy",
                  kPackedInputsDir, 0);
    std::vector<double> input = utils::read_npy_f64_1d(in_path);
    Ctxt ct = ctx.encrypt_values(/*level=*/0u, /*slots=*/kBlock1OutSlots, input);

    auto save = [&](const std::string& name, const Ctxt& c) {
        std::vector<double> v = ctx.decrypt_to_real(c, kBlock1OutSlots);
        const std::string path = out_dir + "/img0000_" + name + ".bin";
        std::ofstream f(path);
        f << std::setprecision(18) << std::scientific;
        for (double x : v) f << x << "\n";
        std::cout << "  wrote " << path << " (level=" << c->GetLevel() << ")"
                  << std::endl;
    };
    save("input", ct);
    ct = conv_block_b1(ctx, "block1-conv1", ct);   save("conv1", ct);
    ct = cheb_activation(ctx, ct);                 save("act1",  ct);
    ct = conv_block_b1(ctx, "block1-conv2", ct);   save("conv2", ct);
    ct = cheb_activation(ctx, ct);                 save("act2",  ct);
    return 0;
}

int do_bisect_block1_pool() {
    CkksContext ctx;
    load_for_inference(ctx);
    load_client_keys(ctx);
    ctx.cache_chebyshev_coefficients(kChebCoefPath);

    const std::string out_dir = "../../outputs/4_he_bisect";
    std::filesystem::create_directories(out_dir);

    char in_path[256];
    std::snprintf(in_path, sizeof(in_path), "%s/img%04d.npy",
                  kPackedInputsDir, 0);
    std::vector<double> input = utils::read_npy_f64_1d(in_path);
    Ctxt ct = ctx.encrypt_values(/*level=*/0u, /*slots=*/kBlock1OutSlots, input);

    auto save = [&](const std::string& name, const Ctxt& c, uint32_t n) {
        std::vector<double> v = ctx.decrypt_to_real(c, n);
        const std::string path = out_dir + "/img0000_3c_" + name + ".bin";
        std::ofstream f(path);
        f << std::setprecision(18) << std::scientific;
        for (double x : v) f << x << "\n";
        std::cout << "  wrote " << path << " (level=" << c->GetLevel()
                  << " slots=" << n << ")" << std::endl;
    };

    save("input", ct, kBlock1OutSlots);
    ct = conv_block_b1(ctx, "block1-conv1", ct);   save("conv1", ct, kBlock1OutSlots);
    ct = cheb_activation(ctx, ct);                 save("act1",  ct, kBlock1OutSlots);
    ct = conv_block_b1(ctx, "block1-conv2", ct);   save("conv2", ct, kBlock1OutSlots);
    ct = cheb_activation(ctx, ct);                 save("act2",  ct, kBlock1OutSlots);

    ct = pool_repack_stride2(ctx, /*src_img_width=*/kBlock1ImgWidth,
                                  /*src_channel_stride=*/kBlock1Spatial,
                                  /*n_channels=*/kBlock1Channels, ct);
    save("avgpool_repack", ct, kBlock1PoolCtxtSlots);
    ct = ctx.refresh_via_bootstrap(ct);
    save("bootstrap", ct, kBlock1PoolCtxtSlots);
    return 0;
}

int do_bisect_blocks_23_part1() {
    CkksContext ctx;
    load_for_inference(ctx);
    load_client_keys(ctx);
    ctx.cache_chebyshev_coefficients(kChebCoefPath);
    std::filesystem::create_directories(kIntermediateDir);

    const std::string out_dir = "../../outputs/4_he_bisect";
    std::filesystem::create_directories(out_dir);

    char in_path[256];
    std::snprintf(in_path, sizeof(in_path), "%s/img%04d.npy",
                  kPackedInputsDir, 0);
    std::vector<double> input = utils::read_npy_f64_1d(in_path);

    struct RefSpec { const char* path; uint32_t used_slots; };
    const std::map<std::string, RefSpec> refs = {
        {"b1_act2",  {"../../outputs/3_he_packed/inputs/block1_out/img0000.npy",       kBlock1OutSlots}},
        {"b12_pool", {"../../outputs/3_he_packed/inputs/block1_pool_out/img0000.npy",  kBlock1PoolUsedSlots}},
        {"b2_act2",  {"../../outputs/3_he_packed/inputs/block2_out/img0000.npy",       kBlock2UsedSlots}},
    };
    auto save = [&](const std::string& name, const Ctxt& c, uint32_t n) {
        std::vector<double> v = ctx.decrypt_to_real(c, n);
        const std::string path = out_dir + "/img0000_3d_" + name + ".bin";
        std::ofstream f(path);
        f << std::setprecision(18) << std::scientific;
        for (double x : v) f << x << "\n";
        std::cout << "  wrote " << path << " (level=" << c->GetLevel()
                  << " slots=" << n << ")";
        auto it = refs.find(name);
        if (it != refs.end()) {
            std::vector<double> ref = utils::read_npy_f64_1d(it->second.path);
            const uint32_t lim = std::min<uint32_t>(it->second.used_slots,
                                                    static_cast<uint32_t>(v.size()));
            double worst = 0.0;
            for (uint32_t i = 0; i < lim; ++i) {
                double d = std::abs(v[i] - ref[i]);
                if (d > worst) worst = d;
            }
            std::cout << "   vs " << it->second.path
                      << "  worst|dec-ref|=" << fmt_e(worst);
        }
        std::cout << std::endl;
    };

    Ctxt ct = ctx.encrypt_values(/*level=*/0u, /*slots=*/kBlock1OutSlots, input);
    save("input", ct, kBlock1OutSlots);
    ct = conv_block_b1(ctx, "block1-conv1", ct);   save("b1_conv1", ct, kBlock1OutSlots);
    ct = cheb_activation(ctx, ct);                 save("b1_act1",  ct, kBlock1OutSlots);
    ct = conv_block_b1(ctx, "block1-conv2", ct);   save("b1_conv2", ct, kBlock1OutSlots);
    ct = cheb_activation(ctx, ct);                 save("b1_act2",  ct, kBlock1OutSlots);

    ct = pool_repack_stride2(ctx, kBlock1ImgWidth, kBlock1Spatial,
                                  kBlock1Channels, ct);
    save("b12_pool", ct, kBlock2CtxtSlots);
    ct = ctx.refresh_via_bootstrap(ct);
    save("b12_boot", ct, kBlock2CtxtSlots);
    ct = zero_slots_at_or_above(ctx, kBlock1PoolUsedSlots, ct);
    save("b12_boot_masked", ct, kBlock2CtxtSlots);

    ct = conv_doubling(ctx, "block2-conv1", kBlock2ImgWidth, kBlock2Channels, ct);
    save("b2_conv1", ct, kBlock2CtxtSlots);
    ct = ctx.refresh_via_bootstrap(ct);                          save("b2_boot1", ct, kBlock2CtxtSlots);
    ct = cheb_activation(ctx, ct);                  save("b2_act1",  ct, kBlock2CtxtSlots);
    ct = conv_block_b2(ctx, "block2-conv2", ct);    save("b2_conv2", ct, kBlock2CtxtSlots);
    ct = ctx.refresh_via_bootstrap(ct);                          save("b2_boot2", ct, kBlock2CtxtSlots);
    ct = cheb_activation(ctx, ct);                  save("b2_act2",  ct, kBlock2CtxtSlots);

    ctx.write_ciphertext(ct, b2_act2_ctxt_path(0));
    std::cout << "[bisect_blocks_23_part1] saved " << b2_act2_ctxt_path(0)
              << ". Next: ./he_cnn_debug bisect_blocks_23_part2" << std::endl;
    return 0;
}

int do_bisect_blocks_23_part2() {
    CkksContext ctx;
    load_for_inference(ctx);
    load_client_keys(ctx);
    ctx.cache_chebyshev_coefficients(kChebCoefPath);

    const std::string out_dir = "../../outputs/4_he_bisect";
    std::filesystem::create_directories(out_dir);

    struct RefSpec { const char* path; uint32_t used_slots; };
    const std::map<std::string, RefSpec> refs = {
        {"b23_pool", {"../../outputs/3_he_packed/inputs/block2_pool_out/img0000.npy",  kBlock2PoolUsedSlots}},
        {"b3_act",   {"../../outputs/3_he_packed/inputs/block3_out/img0000.npy",       kBlock3UsedSlots}},
    };
    auto save = [&](const std::string& name, const Ctxt& c, uint32_t n) {
        std::vector<double> v = ctx.decrypt_to_real(c, n);
        const std::string path = out_dir + "/img0000_3d_" + name + ".bin";
        std::ofstream f(path);
        f << std::setprecision(18) << std::scientific;
        for (double x : v) f << x << "\n";
        std::cout << "  wrote " << path << " (level=" << c->GetLevel()
                  << " slots=" << n << ")";
        auto it = refs.find(name);
        if (it != refs.end()) {
            std::vector<double> ref = utils::read_npy_f64_1d(it->second.path);
            const uint32_t lim = std::min<uint32_t>(it->second.used_slots,
                                                    static_cast<uint32_t>(v.size()));
            double worst = 0.0;
            for (uint32_t i = 0; i < lim; ++i) {
                double d = std::abs(v[i] - ref[i]);
                if (d > worst) worst = d;
            }
            std::cout << "   vs " << it->second.path
                      << "  worst|dec-ref|=" << fmt_e(worst);
        }
        std::cout << std::endl;
    };

    Ctxt ct = ctx.read_ciphertext(b2_act2_ctxt_path(0));
    std::cout << "  loaded " << b2_act2_ctxt_path(0)
              << " (level=" << ct->GetLevel()
              << " slots=" << ct->GetSlots() << ")" << std::endl;

    ct = pool_repack_stride2(ctx, kBlock2ImgWidth, kBlock2Spatial,
                                  kBlock2Channels, ct);
    save("b23_pool", ct, kBlock3CtxtSlots);
    ct = ctx.refresh_via_bootstrap(ct);
    save("b23_boot", ct, kBlock3CtxtSlots);
    ct = zero_slots_at_or_above(ctx, kBlock2PoolUsedSlots, ct);
    save("b23_boot_masked", ct, kBlock3CtxtSlots);

    ct = conv_doubling(ctx, "block3-conv1", kBlock3ImgWidth, kBlock3Channels, ct);
    save("b3_conv1", ct, kBlock3CtxtSlots);
    ct = ctx.refresh_via_bootstrap(ct);                  save("b3_boot", ct, kBlock3CtxtSlots);
    ct = cheb_activation(ctx, ct);          save("b3_act",  ct, kBlock3CtxtSlots);
    return 0;
}

int do_bisect_head() {
    CkksContext ctx;
    load_for_inference(ctx);
    load_client_keys(ctx);
    ctx.cache_chebyshev_coefficients(kChebCoefPath);
    if (!std::filesystem::exists(b2_act2_ctxt_path(0))) {
        std::cerr << "missing " << b2_act2_ctxt_path(0)
                  << "; run ./he_cnn_debug bisect_blocks_23_part1 (or "
                     "gate_blocks_23_part1) first" << std::endl;
        return 2;
    }

    const std::string out_dir = "../../outputs/4_he_bisect";
    std::filesystem::create_directories(out_dir);

    struct RefSpec { const char* path; uint32_t used_slots; };
    const std::map<std::string, RefSpec> refs = {
        {"b23_pool", {"../../outputs/3_he_packed/inputs/block2_pool_out/img0000.npy", kBlock2PoolUsedSlots}},
        {"b3_act",   {"../../outputs/3_he_packed/inputs/block3_out/img0000.npy",      kBlock3UsedSlots}},
        {"gap_out",  {"../../outputs/3_he_packed/inputs/gap_out/img0000.npy",         kGapUsedSlots}},
    };
    auto save = [&](const std::string& name, const Ctxt& c, uint32_t n) {
        std::vector<double> v = ctx.decrypt_to_real(c, n);
        const std::string path = out_dir + "/img0000_3e_" + name + ".bin";
        std::ofstream f(path);
        f << std::setprecision(18) << std::scientific;
        for (double x : v) f << x << "\n";
        std::cout << "  wrote " << path << " (level=" << c->GetLevel()
                  << " slots=" << n << ")";
        auto it = refs.find(name);
        if (it != refs.end()) {
            std::vector<double> ref = utils::read_npy_f64_1d(it->second.path);
            const uint32_t lim = std::min<uint32_t>(it->second.used_slots,
                                                    static_cast<uint32_t>(v.size()));
            double worst = 0.0;
            for (uint32_t i = 0; i < lim; ++i) {
                double d = std::abs(v[i] - ref[i]);
                if (d > worst) worst = d;
            }
            std::cout << "   vs " << it->second.path
                      << "  worst|dec-ref|=" << fmt_e(worst);
        }
        std::cout << std::endl;
    };

    Ctxt ct = ctx.read_ciphertext(b2_act2_ctxt_path(0));
    std::cout << "  loaded " << b2_act2_ctxt_path(0)
              << " (level=" << ct->GetLevel()
              << " slots=" << ct->GetSlots() << ")" << std::endl;

    ct = pool_repack_stride2(ctx, kBlock2ImgWidth, kBlock2Spatial,
                                  kBlock2Channels, ct);
    save("b23_pool", ct, kBlock3CtxtSlots);
    ct = ctx.refresh_via_bootstrap(ct);
    save("b23_boot", ct, kBlock3CtxtSlots);
    ct = zero_slots_at_or_above(ctx, kBlock2PoolUsedSlots, ct);
    save("b23_boot_masked", ct, kBlock3CtxtSlots);

    ct = conv_doubling(ctx, "block3-conv1", kBlock3ImgWidth, kBlock3Channels, ct);
    save("b3_conv1", ct, kBlock3CtxtSlots);
    ct = ctx.refresh_via_bootstrap(ct);                  save("b3_boot", ct, kBlock3CtxtSlots);
    ct = cheb_activation(ctx, ct);          save("b3_act",  ct, kBlock3CtxtSlots);

    ct = global_avg_pool(ctx, kBlock3Spatial, kBlock3Channels, ct);
    save("gap_out", ct, kBlock3CtxtSlots);
    ct = linear_readout(ctx, ct);
    save("fc_logits", ct, kBlock3CtxtSlots);

    std::vector<double> dec = ctx.decrypt_to_real(ct, kBlock3CtxtSlots);
    const std::string ref_path =
        "../../outputs/3_he_packed/inputs/logits_ref/img0000.npy";
    if (std::filesystem::exists(ref_path)) {
        std::vector<double> ref = utils::read_npy_f64_1d(ref_path);
        std::cout << "  logits HE=[" << dec[kFcLogit0Slot] << ", "
                  << dec[kFcLogit1Slot] << "]"
                  << "  ref=[" << ref[0] << ", " << ref[1] << "]"
                  << "  |Δ|=("
                  << fmt_e(std::abs(dec[kFcLogit0Slot] - ref[0])) << ", "
                  << fmt_e(std::abs(dec[kFcLogit1Slot] - ref[1])) << ")"
                  << std::endl;
    } else {
        std::cout << "  (no logits_ref/img0000.npy; run "
                     "scripts/3_packing/generate_head_reference.py)" << std::endl;
    }
    return 0;
}
