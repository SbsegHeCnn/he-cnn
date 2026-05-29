// CNN AvgPool + spatial repack — implementation.

#include "cnn/pool.h"

#include "cnn/mask_patterns.h"
#include "common/op_profiler.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace lbcrypto;

namespace {

// Shared geometry of a pool_repack_stride2 invocation. Computed once
// at the top of pool_repack_stride2 and threaded through the four
// stage helpers so they don't each recompute the same widths.
struct PoolStageContext {
    uint32_t img_width;        // 32, 16, 8 — source image width.
    uint32_t half_w;           // img_width / 2.
    uint32_t run_len;          // half_w * half_w; channel run after pool.
    uint32_t channel_stride;   // source ctxt channel stride.
    uint32_t n_channels;       // source-side channel count.
    uint32_t total_slots;      // source ctxt slot count.
    uint32_t input_level;      // ctxt level on entry.
};

// -----------------------------------------------------------------------
// Pool stage (a) — 2x2 sum with the quarter-scale + valid-position mask
// fused into the same plaintext multiplication so the stage costs one
// level total.
// -----------------------------------------------------------------------

Ctxt pool_22_with_quarter_mask(CkksContext& ctx,
                               const PoolStageContext& geom,
                               const Ctxt& encrypted_input) {
    const auto& cc = ctx.crypto();
    const int32_t row_step = static_cast<int32_t>(geom.img_width);

    // The four 2x2 cell members are the input plus its right-, down-,
    // and down-right neighbours. Accumulate them pairwise so the
    // arithmetic mirrors the (a+b)+(c+d) shape EvalAddMany would emit.
    Ctxt right      = op_prof::rotate(cc, encrypted_input, 1);
    Ctxt down       = op_prof::rotate(cc, encrypted_input, row_step);
    Ctxt down_right = op_prof::rotate(cc, right, row_step);
    Ctxt cell_sum = cc->EvalAdd(cc->EvalAdd(encrypted_input, right),
                                  cc->EvalAdd(down, down_right));

    Ptxt quarter_mask = ctx.encode_values(
        geom.input_level, geom.total_slots,
        mask_patterns::quarter_pool_indicator(geom.img_width,
                                              geom.channel_stride,
                                              geom.n_channels,
                                              geom.total_slots));
    return op_prof::mult(cc, cell_sum, quarter_mask);
}

// -----------------------------------------------------------------------
// Pool stage (b) — within-row compaction. Each doubling stage halves
// the spacing between non-zero entries; the last stage doesn't need a
// follow-up mask because the next stage's masks overwrite anyway.
// -----------------------------------------------------------------------

Ctxt compact_within_row(CkksContext& ctx,
                        const PoolStageContext& geom,
                        const Ctxt& pooled) {
    const auto& cc = ctx.crypto();
    Ctxt rolling = pooled;

    for (uint32_t span = 1u; span < geom.half_w; span *= 2u) {
        Ctxt shifted = op_prof::rotate(cc, rolling,
                                         static_cast<int32_t>(span));
        Ctxt merged  = cc->EvalAdd(rolling, shifted);

        const uint32_t next_span = span * 2u;
        if (next_span < geom.half_w) {
            Ptxt period_mask = ctx.encode_values(
                merged->GetLevel(), geom.total_slots,
                mask_patterns::period_square_wave(next_span,
                                                   geom.total_slots));
            rolling = op_prof::mult(cc, merged, period_mask);
        } else {
            rolling = merged;
        }
    }
    return rolling;
}

// -----------------------------------------------------------------------
// Pool stage (c) — row collection. Each iteration masks the contribution
// from one destination-row position and sweeps the cursor forward by
// row_rot slots; the final result is the EvalAddMany of all positions.
// -----------------------------------------------------------------------

Ctxt collect_rows(CkksContext& ctx,
                  const PoolStageContext& geom,
                  const Ctxt& within_row) {
    const auto& cc = ctx.crypto();
    const uint32_t input_level = within_row->GetLevel();
    const int32_t  row_rot     =
        static_cast<int32_t>(2u * geom.img_width - geom.half_w);

    // Pre-encode the half_w row-position masks up-front so the per-pos
    // hot path is purely ciphertext arithmetic.
    std::vector<Ptxt> position_masks;
    position_masks.reserve(geom.half_w);
    for (uint32_t pos = 0; pos < geom.half_w; ++pos) {
        position_masks.push_back(ctx.encode_values(
            input_level, geom.total_slots,
            mask_patterns::per_row_band(geom.half_w, geom.channel_stride,
                                          pos, geom.n_channels,
                                          geom.total_slots)));
    }

    // Walk the row cursor forward by row_rot per iteration and tag the
    // current cursor with the position's mask; sum at the end.
    std::vector<Ctxt> tagged;
    tagged.reserve(geom.half_w);
    Ctxt cursor = within_row;
    for (uint32_t pos = 0; pos < geom.half_w; ++pos) {
        if (pos > 0u) {
            cursor = op_prof::rotate(cc, cursor, row_rot);
        }
        tagged.push_back(op_prof::mult(cc, cursor, position_masks[pos]));
    }
    return cc->EvalAddMany(tagged);
}

// -----------------------------------------------------------------------
// Pool stage (d) — channel compaction. Per-channel mask + iterative fold
// places each masked channel band into a contiguous run, then a small
// doubling fan over the n_channels*run_len period fills the destination.
// -----------------------------------------------------------------------

Ctxt compact_channels(CkksContext& ctx,
                      const PoolStageContext& geom,
                      const Ctxt& rows_collected) {
    const auto& cc             = ctx.crypto();
    const uint32_t input_level = rows_collected->GetLevel();

    const int32_t channel_step =
        -static_cast<int32_t>(geom.channel_stride - geom.run_len);
    const int32_t realign =
         static_cast<int32_t>((geom.channel_stride - geom.run_len) *
                              geom.n_channels);
    const int32_t fan_step =
        -static_cast<int32_t>(geom.n_channels * geom.run_len);

    // Per-channel masked copies of the row-collected ciphertext.
    std::vector<Ctxt> masked_channels;
    masked_channels.reserve(geom.n_channels);
    for (uint32_t ch = 0; ch < geom.n_channels; ++ch) {
        Ptxt band_mask = ctx.encode_values(
            input_level, geom.total_slots,
            mask_patterns::channel_compaction_band(ch, geom.channel_stride,
                                                    geom.run_len,
                                                    geom.total_slots));
        masked_channels.push_back(op_prof::mult(cc, rows_collected,
                                                  band_mask));
    }

    // Iterative fold: rotate the accumulator by channel_step and add the
    // next masked band. The first iteration is the seed (no add yet).
    Ctxt folded = op_prof::rotate(cc, masked_channels[0], channel_step);
    for (uint32_t ch = 1; ch < geom.n_channels; ++ch) {
        folded = cc->EvalAdd(folded, masked_channels[ch]);
        folded = op_prof::rotate(cc, folded, channel_step);
    }
    folded = op_prof::rotate(cc, folded, realign);

    // Doubling-fan over the fan_step period. The per-block rotation
    // bundle only contains the fan_step automorphism key, so each
    // doubling iteration is realised as a chain of fan_step rotations
    // (1 rotation in the first step, 2 in the second) rather than a
    // single rotation by 2*fan_step or 4*fan_step.
    constexpr std::array<uint32_t, 2> fan_hops_per_round = {1u, 2u};
    for (uint32_t hops : fan_hops_per_round) {
        Ctxt fan_shifted = folded;
        for (uint32_t h = 0; h < hops; ++h) {
            fan_shifted = op_prof::rotate(cc, fan_shifted, fan_step);
        }
        folded = cc->EvalAdd(folded, fan_shifted);
    }
    return folded;
}

}  // namespace

// =======================================================================
// Public entry: AvgPool stride 2 + repack.
// =======================================================================

Ctxt pool_repack_stride2(CkksContext& ctx,
                         uint32_t src_img_width,
                         uint32_t src_channel_stride,
                         uint32_t n_channels,
                         const Ctxt& encrypted_input) {
    if ((src_img_width & (src_img_width - 1)) != 0u || src_img_width < 2) {
        throw std::runtime_error("pool_repack_stride2: src_img_width must be"
                                 " a power of two >= 2");
    }

    const PoolStageContext geom{
        /*img_width=*/      src_img_width,
        /*half_w=*/         src_img_width / 2u,
        /*run_len=*/        (src_img_width / 2u) * (src_img_width / 2u),
        /*channel_stride=*/ src_channel_stride,
        /*n_channels=*/     n_channels,
        /*total_slots=*/    static_cast<uint32_t>(encrypted_input->GetSlots()),
        /*input_level=*/    static_cast<uint32_t>(encrypted_input->GetLevel()),
    };

    // Four stages, each implemented as its own helper. Each stage takes
    // the geometry plus the prior stage's ciphertext and returns the
    // next one; the outer function is just composition.
    Ctxt pooled        = pool_22_with_quarter_mask(ctx, geom, encrypted_input);
    Ctxt within_row    = compact_within_row(ctx, geom, pooled);
    Ctxt rows_packed   = collect_rows(ctx, geom, within_row);
    Ctxt channels_done = compact_channels(ctx, geom, rows_packed);

    // Block 2-conv1 / block 3-conv1 doubles the channel count by filling
    // the upper half of the destination ciphertext, so the output is
    // sized to twice the densely-packed length.
    const uint32_t out_slot_count = 2u * n_channels * geom.run_len;
    channels_done->SetSlots(out_slot_count);

    std::cout << "[pool_repack_stride2] in_level=" << geom.input_level
              << " after_pool="    << pooled->GetLevel()
              << " after_rows="    << within_row->GetLevel()
              << " after_collect=" << rows_packed->GetLevel()
              << " out_level="     << channels_done->GetLevel()
              << " out_slots="     << out_slot_count << std::endl;
    return channels_done;
}
