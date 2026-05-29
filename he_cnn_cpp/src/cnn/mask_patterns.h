// mask_patterns — plaintext indicator vectors used by the AvgPool repack,
// the GAP compaction, and the FC head.
//
// Each generator returns a `std::vector<double>` of length `slot_count`
// holding the desired indicator values; the caller encodes it at the
// appropriate CKKS level and multiplies it into the working ciphertext.
// Centralizing these here keeps the CNN-layer code in cnn_*.{h,cpp} focused on
// the arithmetic and removes the per-call inline mask construction from
// the layer bodies.

#ifndef HE_CNN_CPP_CNN_MASK_PATTERNS_H
#define HE_CNN_CPP_CNN_MASK_PATTERNS_H

#include <cstdint>
#include <vector>

namespace mask_patterns {

// 0.25 at every "top-left of 2x2" slot inside each channel block, zero
// elsewhere. Encodes the (a) AvgPool stride-2 stage of pool_repack_stride2
// — the 0.25 scale and the valid-position indicator are fused into one
// multiplication so the operation costs a single level.
std::vector<double> quarter_pool_indicator(uint32_t img_width,
                                           uint32_t channel_stride,
                                           uint32_t n_channels,
                                           uint32_t slot_count);

// Period-2n square wave: n consecutive ones followed by n zeros,
// repeated over `slot_count` slots. Used in the within-row compaction
// stages of pool_repack_stride2.
std::vector<double> period_square_wave(uint32_t half_period,
                                       uint32_t slot_count);

// Row-collection indicator: in each channel block of `channel_stride`
// slots, ones at positions [position*band_width, position*band_width +
// band_width) and zeros elsewhere. After a multiply, only the
// contribution corresponding to destination row `position` survives in
// each channel block.
std::vector<double> per_row_band(uint32_t band_width,
                                 uint32_t channel_stride,
                                 uint32_t position,
                                 uint32_t n_channels,
                                 uint32_t slot_count);

// Channel-compaction indicator: ones at slots
// [position*channel_stride, position*channel_stride + active_run_len),
// zeros elsewhere.
std::vector<double> channel_compaction_band(uint32_t position,
                                            uint32_t channel_stride,
                                            uint32_t active_run_len,
                                            uint32_t slot_count);

// GAP step (2) indicator: `scale` at slot c*spatial_size for c in
// [0, n_channels), zero elsewhere.
std::vector<double> gap_per_channel_pick(uint32_t spatial_size,
                                         uint32_t n_channels,
                                         uint32_t slot_count,
                                         double scale);

// GAP step (3) indicator: 1.0 at slot position*spatial_size, zero elsewhere.
std::vector<double> gap_single_slot_pick(uint32_t position,
                                         uint32_t spatial_size,
                                         uint32_t slot_count);

// FC head: re-pack the on-disk fc.bin (laid out as W.T.reshape(-1):
// [W[0,0], W[1,0], W[0,1], W[1,1], ...], 2*N entries) into a
// class-contiguous layout where slot c carries W[0,c] for class 0 and
// slot N+c carries W[1,c] for class 1. Padded with zeros beyond 2*N up
// to `slot_count`.
std::vector<double> fc_weights_class_major(const std::vector<double>& on_disk,
                                           uint32_t n_input_channels,
                                           uint32_t n_classes,
                                           uint32_t slot_count);

// FC head bias: place b[0] at slot 0 and b[1] at slot
// `class_block_size`, zeros elsewhere.
std::vector<double> fc_bias_class_major(const std::vector<double>& on_disk,
                                        uint32_t class_block_size,
                                        uint32_t n_classes,
                                        uint32_t slot_count);

}  // namespace mask_patterns

#endif  // HE_CNN_CPP_CNN_MASK_PATTERNS_H
