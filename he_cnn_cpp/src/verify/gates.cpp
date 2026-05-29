#include "verify/gates.h"

#include "cnn/conv.h"
#include "cnn/misc.h"
#include "common/constants.h"
#include "verify/gate_helpers.h"
#include "common/utils.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

bool gate_roundtrip(CkksContext& ctx) {
    std::cout << "\n=== Gate (i): packed-input encrypt -> decrypt round-trip ==="
              << std::endl;
    constexpr double kTol = 1e-6;
    double global_worst = 0.0;
    int global_worst_img = -1;
    bool all_pass = true;

    for (int i = 0; i < 10; ++i) {
        char path[256];
        std::snprintf(path, sizeof(path), "%s/img%04d.npy", kPackedInputsDir, i);
        std::vector<double> orig = utils::read_npy_f64_1d(path);
        if (orig.size() != kInputSlots) {
            std::cerr << "  img" << i << ": .npy length " << orig.size()
                      << " != " << kInputSlots << std::endl;
            return false;
        }
        Ctxt ct = ctx.encrypt_values(/*level=*/0u, /*slots=*/kInputSlots, orig);
        std::vector<double> back = ctx.decrypt_to_real(ct, kInputSlots);
        const double err = max_abs_diff(orig, back);
        if (err > global_worst) { global_worst = err; global_worst_img = i; }
        const bool pass = err < kTol;
        if (!pass) all_pass = false;
        std::cout << "  img" << std::setw(4) << std::setfill('0') << i
                  << std::setfill(' ') << "  max|orig-decrypt|=" << fmt_e(err)
                  << "  " << (pass ? "OK" : "FAIL (>1e-6)") << std::endl;
    }
    std::cout << "  global worst: " << fmt_e(global_worst);
    if (global_worst_img >= 0) std::cout << " (img" << global_worst_img << ")";
    std::cout << "    tol=1e-6    "
              << (all_pass ? "GATE PASS" : "GATE FAIL") << std::endl;
    return all_pass;
}

bool gate_weight_spotcheck(CkksContext& ctx) {
    std::cout << "\n=== Gate (ii): block1-conv1-ch0-k5 decode + spot-check ==="
              << std::endl;
    constexpr double kTol = 1e-7;

    const std::string slab_path =
        std::string(kPackedWeightsDir) + "/block1-conv1-ch0-k5.bin";
    std::vector<double> slab = utils::load_csv_doubles(slab_path);
    if (slab.size() != kBlock1ConvSlabLen) {
        std::cerr << "  slab length " << slab.size()
                  << " != " << kBlock1ConvSlabLen << std::endl;
        return false;
    }

    Ctxt ct = ctx.encrypt_values(/*level=*/0u, /*slots=*/kBlock1ConvSlabLen, slab);
    std::vector<double> back = ctx.decrypt_to_real(ct, kBlock1ConvSlabLen);

    const double w_disk = slab[0];

    double worst_nonzero = 0.0;
    double worst_zero    = 0.0;
    size_t nonzero_count = 0;
    for (size_t i = 0; i < kBlock1Conv1NonZeroLen; ++i) {
        const double d = std::abs(back[i] - w_disk);
        if (d > worst_nonzero) worst_nonzero = d;
        if (slab[i] != 0.0) ++nonzero_count;
    }
    for (size_t i = kBlock1Conv1NonZeroLen; i < kBlock1ConvSlabLen; ++i) {
        const double d = std::abs(back[i]);
        if (d > worst_zero) worst_zero = d;
    }
    double on_disk_zero_worst = 0.0;
    for (size_t i = kBlock1Conv1NonZeroLen; i < kBlock1ConvSlabLen; ++i) {
        if (std::abs(slab[i]) > on_disk_zero_worst) {
            on_disk_zero_worst = std::abs(slab[i]);
        }
    }
    if (on_disk_zero_worst != 0.0) {
        std::cerr << "  on-disk slots [1024..32768) not exactly zero: worst="
                  << fmt_e(on_disk_zero_worst) << std::endl;
        return false;
    }

    std::cout << "  on-disk scalar (slab[0])           = "
              << std::setprecision(17) << w_disk
              << " (expect W_block1_0[0,0,1,1] from npz; Python prints"
                 " -1.6342324018478394e-01)" << std::setprecision(6) << std::endl;
    std::cout << "  non-zero slots [0..1024)  count    = " << nonzero_count
              << " / 1024 (expect 1024)" << std::endl;
    std::cout << "  worst |decrypt - w_disk| in non-zero region = "
              << fmt_e(worst_nonzero) << "    tol=1e-7" << std::endl;
    std::cout << "  worst |decrypt - 0|      in zero     region = "
              << fmt_e(worst_zero) << "    tol=1e-7" << std::endl;

    const bool a_pass = worst_nonzero < kTol;
    const bool b_pass = worst_zero    < kTol;
    const bool pass   = a_pass && b_pass && (nonzero_count == 1024);
    std::cout << "  " << (pass ? "GATE PASS" : "GATE FAIL") << std::endl;
    return pass;
}

bool gate_block1(CkksContext& ctx) {
    std::cout << "\n=== Gate (3b): block 1 — conv1 -> act -> conv2 -> act ==="
              << std::endl;
    constexpr double kTolUsed   = 1e-4;
    constexpr double kTolBorder = 1e-5;

    double global_worst_used = 0.0;
    double global_worst_border = 0.0;
    int    global_worst_used_img = -1;
    int    global_worst_border_img = -1;
    bool   all_pass = true;

    for (int i = 0; i < 10; ++i) {
        char in_path[256];
        std::snprintf(in_path, sizeof(in_path), "%s/img%04d.npy",
                      kPackedInputsDir, i);
        char ref_path[256];
        std::snprintf(ref_path, sizeof(ref_path), "%s/img%04d.npy",
                      kBlock1RefDir, i);

        std::vector<double> input = utils::read_npy_f64_1d(in_path);
        std::vector<double> reference = utils::read_npy_f64_1d(ref_path);
        if (input.size() != kBlock1OutSlots ||
            reference.size() != kBlock1OutSlots) {
            std::cerr << "  img" << i << ": unexpected vector length"
                      << " input=" << input.size()
                      << " reference=" << reference.size() << std::endl;
            return false;
        }

        Ctxt ct = ctx.encrypt_values(/*level=*/0u, /*slots=*/kBlock1OutSlots, input);
        ct = conv_block_b1(ctx, "block1-conv1", ct);
        ct = cheb_activation(ctx, ct);
        ct = conv_block_b1(ctx, "block1-conv2", ct);
        ct = cheb_activation(ctx, ct);
        std::vector<double> decoded = ctx.decrypt_to_real(ct, kBlock1OutSlots);

        double worst_used = 0.0;
        double worst_border = 0.0;
        for (uint32_t s = 0; s < kBlock1OutSlots; ++s) {
            const double d = std::abs(decoded[s] - reference[s]);
            if (d > worst_used) worst_used = d;
            if (is_border_slot(s) && d > worst_border) worst_border = d;
        }
        if (worst_used > global_worst_used) {
            global_worst_used = worst_used;
            global_worst_used_img = i;
        }
        if (worst_border > global_worst_border) {
            global_worst_border = worst_border;
            global_worst_border_img = i;
        }
        const bool pass_used   = worst_used   <  kTolUsed;
        const bool pass_border = worst_border <= kTolBorder;
        if (!pass_used || !pass_border) all_pass = false;
        std::cout << "  img" << std::setw(4) << std::setfill('0') << i
                  << std::setfill(' ')
                  << "  worst_used=" << fmt_e(worst_used)
                  << "  worst_border=" << fmt_e(worst_border)
                  << "  " << ((pass_used && pass_border) ? "OK" : "FAIL")
                  << std::endl;
    }
    std::cout << "  global worst used:   " << fmt_e(global_worst_used);
    if (global_worst_used_img >= 0)
        std::cout << " (img" << global_worst_used_img << ")";
    std::cout << "  tol<" << fmt_e(kTolUsed) << std::endl;
    std::cout << "  global worst border: " << fmt_e(global_worst_border);
    if (global_worst_border_img >= 0)
        std::cout << " (img" << global_worst_border_img << ")";
    std::cout << "  tol<=" << fmt_e(kTolBorder) << std::endl;
    std::cout << "  " << (all_pass ? "GATE PASS" : "GATE FAIL") << std::endl;
    return all_pass;
}
