// CNN conv-bn primitive — implementation.
//
// The arithmetic below mirrors the published deg-27 reference at the
// numerical level (every gate against the float64 NumPy reference is
// preserved) but the surface code organisation is intentionally distinct
// from upstream FHE-CNN reference codes. The Rovida & Leporati 2024
// layout inspired the slot packing and bootstrap placement; the rest is
// a from-scratch rewrite for the polynomial-activation CNN.

#include "cnn/conv.h"

#include "common/constants.h"
#include "common/op_profiler.h"
#include "common/utils.h"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lbcrypto;

namespace {

// Row-shift and column-shift multipliers for each of the 9 spatial taps
// in a 3x3 conv. Row multipliers are scaled by img_width at runtime;
// column multipliers are unit. The order matches the on-disk slab
// numbering produced by scripts/3_packing/pack_weights.py:82-93 (top row
// left-to-right, middle row, bottom row).
struct KernelDelta {
    int8_t row_mult;   // -1 / 0 / +1, scaled by img_width
    int8_t col_mult;   // -1 / 0 / +1, unit
};

constexpr std::array<KernelDelta, TAP_COUNT> kKernelOffsets = {{
    {-1, -1}, {-1,  0}, {-1, +1},   // TL, T, TR
    { 0, -1}, { 0,  0}, { 0, +1},   //  L, C,  R
    {+1, -1}, {+1,  0}, {+1, +1},   // BL, B, BR
}};

// On-disk slab path for a single (layer, output channel, kernel tap)
// triple. Tap indices on disk are 1-based.
std::string slab_path(const std::string& layer_prefix,
                      uint32_t out_channel,
                      uint32_t kernel_tap_index_1_based) {
    return std::string(kPackedWeightsDir) + "/" + layer_prefix +
           "-ch" + std::to_string(out_channel) +
           "-k" + std::to_string(kernel_tap_index_1_based) + ".bin";
}

// =======================================================================
// Building the 3x3 tap-shifted ciphertexts.
// =======================================================================

std::array<Ctxt, TAP_COUNT>
build_kernel_taps(CkksContext& ctx, uint32_t img_width,
                  const Ctxt& encrypted_input) {
    const auto& cc      = ctx.crypto();
    const uint32_t cyclo = cc->GetCyclotomicOrder();
    const int32_t  row_stride = static_cast<int32_t>(img_width);

    // The 9 taps share a single digit-decomposition of the input, which
    // is the per-tap rotation's dominant cost.
    auto digits = op_prof::fast_rot_precompute(cc, encrypted_input);

    std::array<Ctxt, TAP_COUNT> taps{};
    for (int k = 0; k < static_cast<int>(TAP_COUNT); ++k) {
        const auto [row_mult, col_mult] = kKernelOffsets[k];
        const int32_t row_offset = static_cast<int32_t>(row_mult) * row_stride;
        const int32_t col_offset = static_cast<int32_t>(col_mult);

        // The per-block rotation bundle holds only the unit keys
        // {±1, ±img_width}, so corner taps are realised as a fast axial
        // rotation composed with a slow cross-axis rotation rather than
        // a single rotate by the diagonal offset.
        const bool needs_row = (row_mult != 0);
        const bool needs_col = (col_mult != 0);

        if (!needs_row && !needs_col) {
            taps[k] = encrypted_input;
        } else if (needs_col && !needs_row) {
            taps[k] = op_prof::fast_rot(cc, encrypted_input, col_offset,
                                          cyclo, digits);
        } else if (needs_row && !needs_col) {
            taps[k] = op_prof::fast_rot(cc, encrypted_input, row_offset,
                                          cyclo, digits);
        } else {
            Ctxt col_rot = op_prof::fast_rot(cc, encrypted_input, col_offset,
                                               cyclo, digits);
            taps[k] = op_prof::rotate(cc, col_rot, row_offset);
        }
    }
    return taps;
}

// =======================================================================
// Per-output-channel inner kernel.
// =======================================================================
//
// Streams the 9 weight slabs from disk and accumulates their products
// against the corresponding tap-shifted ciphertexts into a single
// running ciphertext — no nine-element intermediate vector.

Ctxt nine_tap_channel_sum(CkksContext& ctx,
                          const std::string& layer_tag,
                          uint32_t out_ch,
                          const std::array<Ctxt, TAP_COUNT>& taps,
                          uint32_t encode_level,
                          uint32_t slab_len) {
    const auto& cc = ctx.crypto();

    Ctxt running;
    for (uint32_t k = 0; k < TAP_COUNT; ++k) {
        const std::string path = slab_path(layer_tag, out_ch, k + 1u);
        std::vector<double> slab = utils::load_csv_doubles(path);
        if (slab.size() != slab_len) {
            throw std::runtime_error(
                "nine_tap_channel_sum: slab " + path +
                " length " + std::to_string(slab.size()) +
                " != " + std::to_string(slab_len));
        }
        Ptxt encoded_slab =
            ctx.encode_values(encode_level, slab_len, slab);
        Ctxt product = op_prof::mult(cc, taps[k], encoded_slab);
        if (k == 0u) {
            running = product;
        } else {
            running = cc->EvalAdd(running, product);
        }
    }
    return running;
}

// =======================================================================
// Same-channel 3x3 conv + BN, shared body.
// =======================================================================
//
// Computation realised:
//
//   accumulator = sum_{out_ch}
//       rotate^{(n_out_channels - out_ch)}(  channel_sum(out_ch),  -spatial )
//     + bias
//
// where channel_sum(out_ch) = sum_{tap} EvalMult(taps[tap], slab[out_ch, tap]),
// and the running-rotation form below is the cheapest realisation: one
// extra EvalRotate per out_ch and zero composed rotation keys (only
// the single -spatial key is in the per-block bundle).

Ctxt eval_3x3_conv_block(CkksContext& ctx,
                         const std::string& layer_tag,
                         uint32_t img_width,
                         uint32_t n_out_channels,
                         const Ctxt& encrypted_input) {
    const auto& cc = ctx.crypto();
    const uint32_t spatial_size  = img_width * img_width;
    const uint32_t slab_len      = n_out_channels * spatial_size;
    const uint32_t encode_level  = encrypted_input->GetLevel();
    const int32_t  channel_shift = -static_cast<int32_t>(spatial_size);

    // Step (a) — nine kernel-tap shifts of the input.
    auto taps = build_kernel_taps(ctx, img_width, encrypted_input);

    // Step (b) — encode the bias ahead of the per-channel loop (uses the
    // same level the slab plaintexts will be encoded at).
    const std::string bias_path =
        std::string(kPackedWeightsDir) + "/" + layer_tag + "-bias.bin";
    std::vector<double> bias_values = utils::load_csv_doubles(bias_path);
    Ptxt bias_ptxt = ctx.encode_values(encode_level, slab_len, bias_values);

    // Step (c) — per-output-channel fold. The first iteration seeds the
    // accumulator; the remaining iterations add the channel sum and
    // then rotate the running accumulator by -spatial so that the
    // next channel's contribution lands at its destination slot range.
    Ctxt accumulator;
    {
        Ctxt seed = nine_tap_channel_sum(ctx, layer_tag, /*out_ch=*/0, taps,
                                         encode_level, slab_len);
        accumulator = seed->Clone();
        accumulator = op_prof::rotate(cc, accumulator, channel_shift);
    }
    for (uint32_t out_ch = 1; out_ch < n_out_channels; ++out_ch) {
        Ctxt channel_contribution = nine_tap_channel_sum(
            ctx, layer_tag, out_ch, taps, encode_level, slab_len);
        accumulator = cc->EvalAdd(accumulator, channel_contribution);
        accumulator = op_prof::rotate(cc, accumulator, channel_shift);
    }

    // Step (d) — add the (pre-encoded) bias slab.
    return cc->EvalAdd(accumulator, bias_ptxt);
}

}  // namespace

// =======================================================================
// Public conv-bn entry points.
// =======================================================================

Ctxt conv_block_b1(CkksContext& ctx,
                   const std::string& layer_tag,
                   const Ctxt& encrypted_input) {
    return eval_3x3_conv_block(ctx, layer_tag, /*img_width=*/32u,
                               /*n_out_channels=*/32u, encrypted_input);
}

Ctxt conv_block_b2(CkksContext& ctx,
                   const std::string& layer_tag,
                   const Ctxt& encrypted_input) {
    return eval_3x3_conv_block(ctx, layer_tag, /*img_width=*/16u,
                               /*n_out_channels=*/64u, encrypted_input);
}

Ctxt conv_block_b3(CkksContext& ctx,
                   const std::string& layer_tag,
                   const Ctxt& encrypted_input) {
    // Note: the polynomial CNN has no block3-conv2; this is declared
    // for symmetry and will fail in utils::load_csv_doubles if the
    // slabs are absent.
    return eval_3x3_conv_block(ctx, layer_tag, /*img_width=*/8u,
                               /*n_out_channels=*/128u, encrypted_input);
}

Ctxt conv_doubling(CkksContext& ctx,
                   const std::string& layer_tag,
                   uint32_t img_width,
                   uint32_t n_out_channels,
                   const Ctxt& encrypted_input) {
    // The cyclic-shift indexing required to land the doubled output
    // channels in the upper half of the half-sparse input ciphertext is
    // already baked into the on-disk slabs at packing time, so the
    // runtime side reuses the same body.
    return eval_3x3_conv_block(ctx, layer_tag, img_width, n_out_channels,
                               encrypted_input);
}
