// CNN network head — implementation.

#include "cnn/head.h"

#include "common/constants.h"
#include "cnn/mask_patterns.h"
#include "common/op_profiler.h"
#include "common/utils.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lbcrypto;

namespace {

constexpr uint32_t kFcInputChannels = 128;
constexpr uint32_t kFcOutputClasses = 2;
constexpr uint32_t kFcClassBlock    = 128;  // == kFcInputChannels

// Tail-recursive doubling sum used by global_avg_pool and linear_readout
// to fold a power-of-two stride into a single slot.
Ctxt doubling_rotation_sum(CkksContext& ctx,
                           const Ctxt& ct,
                           uint32_t doubling_step,
                           uint32_t doubling_limit) {
    if (doubling_step >= doubling_limit) {
        return ct;
    }
    Ctxt rotated = op_prof::rotate(ctx.crypto(), ct,
                                     static_cast<int32_t>(doubling_step));
    Ctxt advanced = ctx.crypto()->EvalAdd(ct, rotated);
    return doubling_rotation_sum(ctx, advanced, doubling_step * 2u,
                                 doubling_limit);
}

}  // namespace

// =======================================================================
// Global average pool.
// =======================================================================

Ctxt global_avg_pool(CkksContext& ctx,
                     uint32_t spatial_size,
                     uint32_t n_channels,
                     const Ctxt& encrypted_input) {
    if ((spatial_size & (spatial_size - 1)) != 0u || spatial_size < 2) {
        throw std::runtime_error("global_avg_pool: spatial_size must be a"
                                 " power of two >= 2");
    }
    const auto& cc = ctx.crypto();
    const uint32_t slots    = encrypted_input->GetSlots();
    const uint32_t in_level = encrypted_input->GetLevel();

    // (1) Within-channel doubling sum.
    Ctxt within_channel_sum =
        doubling_rotation_sum(ctx, encrypted_input->Clone(),
                              /*doubling_step=*/1u,
                              /*doubling_limit=*/spatial_size);

    // (2) Scale to mean + zero-out all slots except the first slot of
    // each channel block.
    Ptxt mean_mask_pt = ctx.encode_values(
        in_level, slots,
        mask_patterns::gap_per_channel_pick(
            spatial_size, n_channels, slots,
            1.0 / static_cast<double>(spatial_size)));
    Ctxt per_channel_mean =
        op_prof::mult(cc, within_channel_sum, mean_mask_pt);
    const uint32_t after_mean_level = per_channel_mean->GetLevel();

    // (3) Channel compaction (slot pos*spatial → slot pos). Pre-mask
    // each channel's source slot, then fold with the single
    // -(spatial-1) rotation key. No three-rotation fan here:
    // compacted=1 so the loop + one realign suffices.
    const int32_t channel_shift = -static_cast<int32_t>(spatial_size - 1u);
    const int32_t realign_shift =
         static_cast<int32_t>((spatial_size - 1u) * n_channels);

    std::vector<Ctxt> per_channel_terms;
    per_channel_terms.reserve(n_channels);
    for (uint32_t pos = 0; pos < n_channels; ++pos) {
        Ptxt slot_pick_pt = ctx.encode_values(
            after_mean_level, slots,
            mask_patterns::gap_single_slot_pick(pos, spatial_size, slots));
        per_channel_terms.push_back(
            op_prof::mult(cc, per_channel_mean, slot_pick_pt));
    }
    Ctxt compacted =
        op_prof::rotate(cc, per_channel_terms[0], channel_shift);
    for (uint32_t pos = 1; pos < n_channels; ++pos) {
        compacted = cc->EvalAdd(compacted, per_channel_terms[pos]);
        compacted = op_prof::rotate(cc, compacted, channel_shift);
    }
    compacted = op_prof::rotate(cc, compacted, realign_shift);

    std::cout << "[global_avg_pool] in_level=" << in_level
              << " after_mean=" << after_mean_level
              << " out_level="  << compacted->GetLevel()
              << " (spatial=" << spatial_size
              << " channels=" << n_channels << ")" << std::endl;
    return compacted;
}

// =======================================================================
// FC + readout.
// =======================================================================

Ctxt linear_readout(CkksContext& ctx, const Ctxt& encrypted_input) {
    const auto& cc = ctx.crypto();
    const uint32_t slots    = encrypted_input->GetSlots();
    const uint32_t in_level = encrypted_input->GetLevel();

    // (1) Duplicate the per-channel scalars into the second class block
    // by adding a -128 rotation to itself. Slots [0..128) hold the GAP
    // output; after this, slots [128..256) hold the same scalars.
    Ctxt class_block_shift = op_prof::rotate(
        cc, encrypted_input, -static_cast<int32_t>(kFcClassBlock));
    Ctxt duplicated = cc->EvalAdd(encrypted_input, class_block_shift);

    // (2) Weight multiply (1 level).
    const std::string fc_path = std::string(kPackedWeightsDir) + "/fc.bin";
    std::vector<double> fc_on_disk = utils::load_csv_doubles(fc_path);
    Ptxt fc_weights_pt = ctx.encode_values(
        in_level, slots,
        mask_patterns::fc_weights_class_major(
            fc_on_disk, kFcInputChannels, kFcOutputClasses, slots));
    Ctxt weighted = op_prof::mult(cc, duplicated, fc_weights_pt);

    // (3) Doubling sum across each class block — collapses class c's
    // logit into slot c * kFcClassBlock.
    Ctxt summed = doubling_rotation_sum(ctx, weighted->Clone(),
                                         /*doubling_step=*/1u,
                                         /*doubling_limit=*/kFcClassBlock);

    // (4) Bias add (no level drop).
    const std::string bias_path =
        std::string(kPackedWeightsDir) + "/fc-bias.bin";
    std::vector<double> bias_on_disk = utils::load_csv_doubles(bias_path);
    Ptxt bias_pt = ctx.encode_values(
        summed->GetLevel(), slots,
        mask_patterns::fc_bias_class_major(
            bias_on_disk, kFcClassBlock, kFcOutputClasses, slots));
    Ctxt with_bias = cc->EvalAdd(summed, bias_pt);

    std::cout << "[linear_readout] in_level=" << in_level
              << " out_level=" << with_bias->GetLevel()
              << " (slots=" << slots << ")" << std::endl;
    return with_bias;
}
