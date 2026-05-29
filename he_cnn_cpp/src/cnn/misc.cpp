// Small CNN primitives — implementation.

#include "cnn/misc.h"

#include "common/op_profiler.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lbcrypto;

Ctxt cheb_activation(CkksContext& ctx, const Ctxt& encrypted_input) {
    const auto& coeffs = ctx.cached_chebyshev_coefficients();
    if (coeffs.empty()) {
        throw std::runtime_error(
            "cheb_activation: Chebyshev coefficient cache is empty; "
            "call ctx.cache_chebyshev_coefficients(...) first");
    }
    return op_prof::chebyshev_series(ctx.crypto(), encrypted_input,
                                       coeffs, -1.0, 1.0);
}

Ctxt zero_slots_at_or_above(CkksContext& ctx,
                            uint32_t prefix_len,
                            const Ctxt& encrypted_input) {
    const auto& cc       = ctx.crypto();
    const uint32_t slots = encrypted_input->GetSlots();
    if (prefix_len > slots) {
        throw std::runtime_error(
            "zero_slots_at_or_above: prefix_len " +
            std::to_string(prefix_len) + " > slots " + std::to_string(slots));
    }
    std::vector<double> indicator(slots, 0.0);
    for (uint32_t i = 0; i < prefix_len; ++i) indicator[i] = 1.0;
    Ptxt indicator_pt = ctx.encode_values(encrypted_input->GetLevel(), slots,
                                           indicator);
    return op_prof::mult(cc, encrypted_input, indicator_pt);
}
