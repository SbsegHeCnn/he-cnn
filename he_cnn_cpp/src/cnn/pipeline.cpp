#include "cnn/pipeline.h"

#include "cnn/conv.h"
#include "cnn/head.h"
#include "cnn/misc.h"
#include "cnn/pool.h"
#include "common/constants.h"

#include <chrono>
#include <iostream>

Ctxt run_block_1_one(CkksContext& ctx, const Ctxt& input) {
    Ctxt ct = conv_block_b1(ctx, "block1-conv1", input);
    ct = cheb_activation(ctx, ct);
    ct = conv_block_b1(ctx, "block1-conv2", ct);
    ct = cheb_activation(ctx, ct);
    return ct;
}

Ctxt run_b12_transition_one(CkksContext& ctx, const Ctxt& b1_act2) {
    Ctxt ct = pool_repack_stride2(ctx, /*src_img_width=*/kBlock1ImgWidth,
                                       /*src_channel_stride=*/kBlock1Spatial,
                                       /*n_channels=*/kBlock1Channels,
                                       b1_act2);
    ct = ctx.refresh_via_bootstrap(ct);
    ct = zero_slots_at_or_above(ctx, /*prefix_len=*/kBlock1PoolUsedSlots, ct);
    return ct;
}

Ctxt run_block_2_one(CkksContext& ctx, const Ctxt& b12_out,
                     bool add_pre_avgpool_boot) {
    Ctxt ct = conv_doubling(ctx, "block2-conv1",
                                 /*img_width=*/kBlock2ImgWidth,
                                 /*n_out_channels=*/kBlock2Channels,
                                 b12_out);
    ct = ctx.refresh_via_bootstrap(ct);
    ct = cheb_activation(ctx, ct);
    ct = conv_block_b2(ctx, "block2-conv2", ct);
    ct = ctx.refresh_via_bootstrap(ct);
    ct = cheb_activation(ctx, ct);
    if (add_pre_avgpool_boot) {
        ct = ctx.refresh_via_bootstrap(ct);
    }
    return ct;
}

Ctxt run_b23_transition_one(CkksContext& ctx, const Ctxt& b2_act2) {
    Ctxt ct = pool_repack_stride2(ctx, /*src_img_width=*/kBlock2ImgWidth,
                                       /*src_channel_stride=*/kBlock2Spatial,
                                       /*n_channels=*/kBlock2Channels,
                                       b2_act2);
    ct = ctx.refresh_via_bootstrap(ct);
    ct = zero_slots_at_or_above(ctx, /*prefix_len=*/kBlock2PoolUsedSlots, ct);
    return ct;
}

Ctxt run_block_3_one(CkksContext& ctx, const Ctxt& b23_out) {
    Ctxt ct = conv_doubling(ctx, "block3-conv1",
                                 /*img_width=*/kBlock3ImgWidth,
                                 /*n_out_channels=*/kBlock3Channels,
                                 b23_out);
    ct = ctx.refresh_via_bootstrap(ct);
    ct = cheb_activation(ctx, ct);
    return ct;
}

Ctxt run_full_pipeline_one(CkksContext& ctx,
                           const Ctxt& input_ct,
                           bool add_pre_avgpool_boot,
                           PipelinePhaseTiming* timing) {
    using clock = std::chrono::steady_clock;
    auto sec = [](auto a, auto b) {
        return std::chrono::duration_cast<std::chrono::seconds>(b - a).count();
    };

    const auto t_a0 = clock::now();
    Ctxt b1_act2 = run_block_1_one(ctx, input_ct);
    const auto t_a1 = clock::now();
    std::cout << "  [phase A] block 1 done, b1_act2 level="
              << b1_act2->GetLevel() << "  (" << sec(t_a0, t_a1) << " s)"
              << std::endl;

    Ctxt b12_out = run_b12_transition_one(ctx, b1_act2);
    b1_act2 = Ctxt();
    const auto t_b1 = clock::now();
    std::cout << "  [phase B] b12 transition done, level="
              << b12_out->GetLevel() << "  (" << sec(t_a1, t_b1) << " s)"
              << std::endl;

    Ctxt b2_act2 = run_block_2_one(ctx, b12_out, add_pre_avgpool_boot);
    b12_out = Ctxt();
    const auto t_c1 = clock::now();
    std::cout << "  [phase C] block 2 done, b2_act2 level="
              << b2_act2->GetLevel() << "  (" << sec(t_b1, t_c1) << " s)"
              << std::endl;

    Ctxt b23_out = run_b23_transition_one(ctx, b2_act2);
    b2_act2 = Ctxt();
    const auto t_d1 = clock::now();
    std::cout << "  [phase D] b23 transition done, level="
              << b23_out->GetLevel() << "  (" << sec(t_c1, t_d1) << " s)"
              << std::endl;

    Ctxt b3_act = run_block_3_one(ctx, b23_out);
    b23_out = Ctxt();
    const auto t_e1 = clock::now();
    std::cout << "  [phase E] block 3 done, b3_act level="
              << b3_act->GetLevel() << "  (" << sec(t_d1, t_e1) << " s)"
              << std::endl;

    Ctxt gap_ct = global_avg_pool(ctx, kBlock3Spatial, kBlock3Channels, b3_act);
    Ctxt fc_ct  = linear_readout(ctx, gap_ct);
    b3_act = Ctxt();
    gap_ct = Ctxt();
    const auto t_f1 = clock::now();
    std::cout << "  [phase F] GAP + FC done, fc level=" << fc_ct->GetLevel()
              << "  (" << sec(t_e1, t_f1) << " s)" << std::endl;

    if (timing) {
        timing->phase_a_block1_s         = sec(t_a0, t_a1);
        timing->phase_b_b12_transition_s = sec(t_a1, t_b1);
        timing->phase_c_block2_s         = sec(t_b1, t_c1);
        timing->phase_d_b23_transition_s = sec(t_c1, t_d1);
        timing->phase_e_block3_s         = sec(t_d1, t_e1);
        timing->phase_f_gap_fc_s         = sec(t_e1, t_f1);
    }
    return fc_ct;
}
