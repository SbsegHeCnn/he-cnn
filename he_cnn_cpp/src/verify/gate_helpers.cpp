#include "verify/gate_helpers.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const double d = std::abs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

std::string fmt_e(double x) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3e", x);
    return buf;
}

void print_channel_spotcheck(int img_idx,
                             const std::vector<double>& decoded,
                             const std::vector<double>& reference,
                             std::initializer_list<uint32_t> channels,
                             uint32_t channel_stride,
                             int channel_width) {
    std::cout << "    spot-check (img" << std::setw(4) << std::setfill('0')
              << img_idx << std::setfill(' ') << "):";
    for (uint32_t c : channels) {
        const uint32_t base = c * channel_stride;
        double avg_dec = 0.0, avg_ref = 0.0;
        for (uint32_t s = 0; s < channel_stride; ++s) {
            avg_dec += decoded[base + s];
            avg_ref += reference[base + s];
        }
        avg_dec /= channel_stride;
        avg_ref /= channel_stride;
        char buf[128];
        std::snprintf(buf, sizeof(buf), " ch%*u[%5u..%5u) dec=%+.4f ref=%+.4f",
                      channel_width, c, base, base + channel_stride,
                      avg_dec, avg_ref);
        std::cout << buf;
    }
    std::cout << std::endl;
}
