// mask_patterns — implementation.

#include "cnn/mask_patterns.h"

#include <stdexcept>
#include <string>

namespace mask_patterns {

namespace {

// Single-pass pattern builder: walks slot indices 0..total_slots and
// records pred(i) at each slot. Each of the four geometry-driven mask
// generators below collapses to a one-line lambda + delegation.
template <class Predicate>
std::vector<double> build_pattern(uint32_t total_slots, Predicate pred) {
    std::vector<double> values(total_slots);
    for (uint32_t slot = 0; slot < total_slots; ++slot) {
        values[slot] = pred(slot);
    }
    return values;
}

}  // namespace

std::vector<double> quarter_pool_indicator(uint32_t img_width,
                                           uint32_t channel_stride,
                                           uint32_t n_channels,
                                           uint32_t slot_count) {
    // A slot belongs to a 2x2 cell's top-left iff its channel is in
    // range AND both its row and column within the channel are even.
    const uint32_t active = n_channels * channel_stride;
    return build_pattern(slot_count, [=](uint32_t slot) -> double {
        if (slot >= active) return 0.0;
        const uint32_t intra = slot % channel_stride;
        const uint32_t row   = intra / img_width;
        const uint32_t col   = intra % img_width;
        const bool valid = (row < img_width) && ((row & 1u) == 0u) &&
                                                  ((col & 1u) == 0u);
        return valid ? 0.25 : 0.0;
    });
}

std::vector<double> period_square_wave(uint32_t half_period,
                                       uint32_t slot_count) {
    const uint32_t full_period = 2u * half_period;
    return build_pattern(slot_count, [=](uint32_t slot) -> double {
        return ((slot % full_period) < half_period) ? 1.0 : 0.0;
    });
}

std::vector<double> per_row_band(uint32_t band_width,
                                 uint32_t channel_stride,
                                 uint32_t position,
                                 uint32_t n_channels,
                                 uint32_t slot_count) {
    // Slot is "on" iff it falls inside the [position*band_width,
    // (position+1)*band_width) window of one of the first n_channels
    // channel blocks.
    const uint32_t active   = n_channels * channel_stride;
    const uint32_t lo_intra = position * band_width;
    const uint32_t hi_intra = lo_intra + band_width;
    return build_pattern(slot_count, [=](uint32_t slot) -> double {
        if (slot >= active) return 0.0;
        const uint32_t intra = slot % channel_stride;
        return (intra >= lo_intra && intra < hi_intra) ? 1.0 : 0.0;
    });
}

std::vector<double> channel_compaction_band(uint32_t position,
                                            uint32_t channel_stride,
                                            uint32_t active_run_len,
                                            uint32_t slot_count) {
    // Single contiguous run of ones starting at slot position*channel_stride.
    const uint32_t lo = position * channel_stride;
    const uint32_t hi = lo + active_run_len;
    return build_pattern(slot_count, [=](uint32_t slot) -> double {
        return (slot >= lo && slot < hi) ? 1.0 : 0.0;
    });
}

std::vector<double> gap_per_channel_pick(uint32_t spatial_size,
                                         uint32_t n_channels,
                                         uint32_t slot_count,
                                         double scale) {
    std::vector<double> values(slot_count, 0.0);
    for (uint32_t channel = 0; channel < n_channels; ++channel) {
        values[channel * spatial_size] = scale;
    }
    return values;
}

std::vector<double> gap_single_slot_pick(uint32_t position,
                                         uint32_t spatial_size,
                                         uint32_t slot_count) {
    std::vector<double> values(slot_count, 0.0);
    values[position * spatial_size] = 1.0;
    return values;
}

std::vector<double> fc_weights_class_major(const std::vector<double>& on_disk,
                                           uint32_t n_input_channels,
                                           uint32_t n_classes,
                                           uint32_t slot_count) {
    if (on_disk.size() != static_cast<size_t>(n_classes * n_input_channels)) {
        throw std::runtime_error(
            "fc_weights_class_major: on_disk length " +
            std::to_string(on_disk.size()) + " != " +
            std::to_string(n_classes * n_input_channels));
    }
    std::vector<double> packed(slot_count, 0.0);
    // The on-disk layout is W.T.reshape(-1):
    //   on_disk[n_classes*c + k] = W[k, c]  for c in [0, n_input_channels),
    //                                       k in [0, n_classes).
    // The packed layout interleaves classes block-contiguously:
    //   packed[c]                          = W[0, c]
    //   packed[n_input_channels + c]       = W[1, c]
    // so that one EvalRotate(-n_input_channels) + EvalAdd duplicates the
    // GAP scalars across both class blocks for a single weight multiply.
    for (uint32_t channel = 0; channel < n_input_channels; ++channel) {
        for (uint32_t cls = 0; cls < n_classes; ++cls) {
            packed[cls * n_input_channels + channel] =
                on_disk[n_classes * channel + cls];
        }
    }
    return packed;
}

std::vector<double> fc_bias_class_major(const std::vector<double>& on_disk,
                                        uint32_t class_block_size,
                                        uint32_t n_classes,
                                        uint32_t slot_count) {
    if (on_disk.size() != n_classes) {
        throw std::runtime_error(
            "fc_bias_class_major: on_disk length " +
            std::to_string(on_disk.size()) + " != " +
            std::to_string(n_classes));
    }
    std::vector<double> packed(slot_count, 0.0);
    for (uint32_t cls = 0; cls < n_classes; ++cls) {
        packed[cls * class_block_size] = on_disk[cls];
    }
    return packed;
}

}  // namespace mask_patterns
