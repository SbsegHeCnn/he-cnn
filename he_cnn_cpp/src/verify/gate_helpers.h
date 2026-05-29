// Small numerical-verification helpers shared by gates, bisects, and the
// production runners that wrap them. Lives separate from gates.h so the
// gate signatures and the formatting/predicate utilities can be pulled
// in independently.

#ifndef HE_CNN_CPP_VERIFY_GATE_HELPERS_H
#define HE_CNN_CPP_VERIFY_GATE_HELPERS_H

#include "common/constants.h"

#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

// Largest |a[i] - b[i]| over the prefix where both vectors are defined.
double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b);

// "%.3e"-formatted scalar.
std::string fmt_e(double x);

// Border-slot predicates. Each block's HE layout has a known zero-pad
// "border band" (slots whose underlying spatial position is on the image
// edge); the gate tolerance for border slots is tighter than for the
// interior, since they should remain ~0 (the conv bias + activation of
// a constant) modulo CKKS noise.
inline bool is_border_slot(uint32_t s) {
    const uint32_t in_channel = s % kBlock1Spatial;
    const uint32_t row = in_channel / kBlock1ImgWidth;
    const uint32_t col = in_channel % kBlock1ImgWidth;
    return row == 0 || row == kBlock1ImgWidth - 1 ||
           col == 0 || col == kBlock1ImgWidth - 1;
}

inline bool is_block1_pool_border_slot(uint32_t s) {
    if (s >= kBlock1PoolUsedSlots) return false;
    const uint32_t in_channel = s % kBlock1PoolSpatial;
    const uint32_t row = in_channel / kBlock1PoolImgWidth;
    const uint32_t col = in_channel % kBlock1PoolImgWidth;
    return row == 0 || row == kBlock1PoolImgWidth - 1 ||
           col == 0 || col == kBlock1PoolImgWidth - 1;
}

inline bool is_block2_border_slot(uint32_t s) {
    if (s >= kBlock2UsedSlots) return false;
    const uint32_t in_channel = s % kBlock2Spatial;
    const uint32_t row = in_channel / kBlock2ImgWidth;
    const uint32_t col = in_channel % kBlock2ImgWidth;
    return row == 0 || row == kBlock2ImgWidth - 1 ||
           col == 0 || col == kBlock2ImgWidth - 1;
}

inline bool is_block3_border_slot(uint32_t s) {
    if (s >= kBlock3UsedSlots) return false;
    const uint32_t in_channel = s % kBlock3Spatial;
    const uint32_t row = in_channel / kBlock3ImgWidth;
    const uint32_t col = in_channel % kBlock3ImgWidth;
    return row == 0 || row == kBlock3ImgWidth - 1 ||
           col == 0 || col == kBlock3ImgWidth - 1;
}

// Per-image, per-channel mean(decoded) vs mean(reference) line. One line
// per image; `channels` picks which channels to spot-check (typically
// 3 channels spanning the layout — e.g. {0, 15, 31} for block-1-pool,
// {0, 63, 127} for block 3). `channel_stride` is the number of slots
// per channel in `decoded` (== block's spatial size). `channel_width`
// is the column width to print the channel index in (2 or 3 digits).
void print_channel_spotcheck(int img_idx,
                             const std::vector<double>& decoded,
                             const std::vector<double>& reference,
                             std::initializer_list<uint32_t> channels,
                             uint32_t channel_stride,
                             int channel_width);

#endif  // HE_CNN_CPP_VERIFY_GATE_HELPERS_H
