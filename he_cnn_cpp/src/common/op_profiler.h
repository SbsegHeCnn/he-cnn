// Lightweight per-op profiler — accumulates (count, total_ns) into
// process-global counters keyed by `Op`. Used by the inference bench to
// attribute encrypted-inference wall time to its constituent CKKS
// primitives so the article can report "X% of inference is key-switching
// rotations" without having to spelunk inside OpenFHE.
//
// Scope = wall time of the *outer* primitive call. Internal key-switches
// inside `EvalBootstrap` and `EvalChebyshevSeries` are not attributed to
// `rotate` / `fast_rot` — those sit entirely inside the `bootstrap` and
// `chebyshev` buckets.
//
// Disabled by default; enable() before running, reset() between iters.
// The Scope dtor short-circuits when disabled, so leaving wrappers in
// production code costs ~1 atomic load per call.

#ifndef HE_CNN_OP_PROFILER_H
#define HE_CNN_OP_PROFILER_H

#include <openfhe.h>

#include <chrono>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

namespace op_prof {

enum class Op : int {
    Rotate = 0,            // cc->EvalRotate            (1 key-switch each)
    FastRotPrecompute,     // cc->EvalFastRotationPrecompute (digit decomp)
    FastRot,               // cc->EvalFastRotation      (hoisted; no decomp)
    MultCtPt,              // cc->EvalMult(ct, ptxt)    (NO key-switch)
    Bootstrap,             // cc->EvalBootstrap         (many internal KS)
    Chebyshev,             // cc->EvalChebyshevSeries   (internal KS + relin)
    _Count
};

struct Snapshot {
    uint64_t count[static_cast<size_t>(Op::_Count)]    = {0};
    uint64_t total_ns[static_cast<size_t>(Op::_Count)] = {0};

    double total_ms(Op op) const {
        return total_ns[static_cast<size_t>(op)] / 1.0e6;
    }
    // Key-switching-only subtotal: rotate + fast_rot_precompute + fast_rot.
    // Excludes bootstrap / chebyshev internals (those are reported as
    // their own line items so the reader can see them separately).
    double keyswitch_ms() const {
        return total_ms(Op::Rotate)
             + total_ms(Op::FastRotPrecompute)
             + total_ms(Op::FastRot);
    }
};

void enable(bool on);
bool enabled();
void reset();
Snapshot snapshot();

const char* name(Op op);

// Render the current accumulator to a fixed-width table; useful for
// stdout logging at the end of an iter.
void dump_table(std::ostream& os, const std::string& heading = "");

// Render a snapshot as a JSON object body (no enclosing braces). Used by
// main_inference_bench.cpp's ops_breakdown block:
//
//   "ops_breakdown": {
//     "rotate":              {"count": N, "total_ms": ...},
//     "fast_rot_precompute": {"count": N, "total_ms": ...},
//     "fast_rot":            {"count": N, "total_ms": ...},
//     "mult_ct_pt":          {"count": N, "total_ms": ...},
//     "bootstrap":           {"count": N, "total_ms": ...},
//     "chebyshev":           {"count": N, "total_ms": ...},
//     "_keyswitch_total_ms": ...
//   }
void write_json_body(std::ostream& os, const Snapshot& snap);

// Internal — used by the Scope dtor.
void record(Op op, uint64_t ns);

class Scope {
public:
    explicit Scope(Op op)
        : op_(op), t0_(std::chrono::steady_clock::now()) {}
    ~Scope() {
        if (!enabled()) return;
        const auto t1 = std::chrono::steady_clock::now();
        const auto ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0_)
                .count();
        record(op_, static_cast<uint64_t>(ns));
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
private:
    Op op_;
    std::chrono::steady_clock::time_point t0_;
};

// ---------------------------------------------------------------------
// Profiled wrappers over the CKKS primitives we time. Callers in
// cnn/*.cpp call through these instead of `cc->EvalRotate(...)` etc., so
// instrumentation is a property of the API surface — not a discipline
// every call site has to remember. The wrappers are thin: enter Scope,
// dispatch to OpenFHE, return.
//
// `EvalBootstrap` is deliberately *not* wrapped here — its domain-level
// entry point is `CkksContext::refresh_via_bootstrap`, which carries the
// scope internally. Wrapping it here too would be a second name for the
// same thing.
// ---------------------------------------------------------------------

using CryptoCtx     = lbcrypto::CryptoContext<lbcrypto::DCRTPoly>;
using Ctxt          = lbcrypto::Ciphertext<lbcrypto::DCRTPoly>;
using Ptxt          = lbcrypto::Plaintext;
using FastRotDigits = std::shared_ptr<std::vector<lbcrypto::DCRTPoly>>;

Ctxt rotate(const CryptoCtx& cc, const Ctxt& ct, int32_t index);

FastRotDigits fast_rot_precompute(const CryptoCtx& cc, const Ctxt& ct);

Ctxt fast_rot(const CryptoCtx& cc, const Ctxt& ct, int32_t index,
              uint32_t cyclotomic_order, const FastRotDigits& digits);

// ct * ptxt — does NOT key-switch (ciphertext stays degree 1). The Op::
// MultCtPt bucket exists so the breakdown can report ct*pt mult as a
// distinct line item from the key-switching ops, which is the article's
// whole point.
Ctxt mult(const CryptoCtx& cc, const Ctxt& ct, const Ptxt& pt);

Ctxt chebyshev_series(const CryptoCtx& cc, const Ctxt& ct,
                       const std::vector<double>& coefficients,
                       double interval_lo, double interval_hi);

}  // namespace op_prof

// OP_PROF(op_enum, expr) — evaluate `expr`, accumulating its wall time
// into the named op bucket. Returns the expression's value, so the
// macro can wrap any single call inline:
//
//   Ctxt c = OP_PROF(op_prof::Op::Rotate, cc->EvalRotate(ct, 1));
//
// Uses an IIFE with `decltype(auto)` so the macro is transparent to
// rvalue/lvalue return categories and move-only types like Ctxt.
#define OP_PROF(op_enum, expr)                                          \
    ([&]() -> decltype(auto) {                                          \
        ::op_prof::Scope __op_prof_scope__((op_enum));                  \
        return (expr);                                                  \
    }())

#endif  // HE_CNN_OP_PROFILER_H
