// op_profiler — see op_profiler.h for the public contract.

#include "common/op_profiler.h"

#include <array>
#include <atomic>
#include <iomanip>
#include <ostream>

namespace op_prof {
namespace {

constexpr size_t kN = static_cast<size_t>(Op::_Count);

struct Slot {
    std::atomic<uint64_t> count{0};
    std::atomic<uint64_t> total_ns{0};
};

std::array<Slot, kN>   g_slots;
std::atomic<bool>      g_enabled{false};

const char* op_name_array[kN] = {
    "rotate",
    "fast_rot_precompute",
    "fast_rot",
    "mult_ct_pt",
    "bootstrap",
    "chebyshev",
};

}  // namespace

void enable(bool on)  { g_enabled.store(on, std::memory_order_relaxed); }
bool enabled()        { return g_enabled.load(std::memory_order_relaxed); }

void reset() {
    for (auto& s : g_slots) {
        s.count.store(0, std::memory_order_relaxed);
        s.total_ns.store(0, std::memory_order_relaxed);
    }
}

void record(Op op, uint64_t ns) {
    auto& s = g_slots[static_cast<size_t>(op)];
    s.count.fetch_add(1, std::memory_order_relaxed);
    s.total_ns.fetch_add(ns, std::memory_order_relaxed);
}

Snapshot snapshot() {
    Snapshot s;
    for (size_t i = 0; i < kN; ++i) {
        s.count[i]    = g_slots[i].count.load(std::memory_order_relaxed);
        s.total_ns[i] = g_slots[i].total_ns.load(std::memory_order_relaxed);
    }
    return s;
}

const char* name(Op op) { return op_name_array[static_cast<size_t>(op)]; }

void dump_table(std::ostream& os, const std::string& heading) {
    Snapshot s = snapshot();
    if (!heading.empty()) os << heading << "\n";
    os << "  op                    count       total(ms)     avg(ms)\n";
    for (size_t i = 0; i < kN; ++i) {
        const Op   op       = static_cast<Op>(i);
        const auto count    = s.count[i];
        const double total  = s.total_ns[i] / 1.0e6;
        const double avg    = count ? total / static_cast<double>(count) : 0.0;
        os << "  " << std::left  << std::setw(20) << name(op)
           << " " << std::right << std::setw(9)  << count
           << " " << std::setw(15) << std::fixed << std::setprecision(3) << total
           << " " << std::setw(11) << std::fixed << std::setprecision(4) << avg
           << "\n";
    }
}

// ---------------------------------------------------------------------
// Profiled wrappers — defined here so the OP_PROF macro lives in exactly
// one place (this file) and isn't visible at CNN call sites. Each
// wrapper is one Scope construction + one OpenFHE call; the compiler
// inlines the Scope ctor/dtor in release builds, so the overhead vs a
// direct cc->EvalX call is on the order of one atomic load per call.
// ---------------------------------------------------------------------

Ctxt rotate(const CryptoCtx& cc, const Ctxt& ct, int32_t index) {
    Scope s(Op::Rotate);
    return cc->EvalRotate(ct, index);
}

FastRotDigits fast_rot_precompute(const CryptoCtx& cc, const Ctxt& ct) {
    Scope s(Op::FastRotPrecompute);
    return cc->EvalFastRotationPrecompute(ct);
}

Ctxt fast_rot(const CryptoCtx& cc, const Ctxt& ct, int32_t index,
              uint32_t cyclotomic_order, const FastRotDigits& digits) {
    Scope s(Op::FastRot);
    return cc->EvalFastRotation(ct, index, cyclotomic_order, digits);
}

Ctxt mult(const CryptoCtx& cc, const Ctxt& ct, const Ptxt& pt) {
    Scope s(Op::MultCtPt);
    return cc->EvalMult(ct, pt);
}

Ctxt chebyshev_series(const CryptoCtx& cc, const Ctxt& ct,
                       const std::vector<double>& coefficients,
                       double interval_lo, double interval_hi) {
    Scope s(Op::Chebyshev);
    lbcrypto::ConstCiphertext<lbcrypto::DCRTPoly> view = ct;
    return cc->EvalChebyshevSeries(view, coefficients, interval_lo,
                                    interval_hi);
}

void write_json_body(std::ostream& os, const Snapshot& s) {
    // Emit the body that goes inside an outer { ... } — caller controls
    // the surrounding braces so it can be embedded in a larger object.
    os << "\n";
    bool first = true;
    for (size_t i = 0; i < kN; ++i) {
        if (!first) os << ",\n";
        first = false;
        os << "    \"" << op_name_array[i] << "\": {"
           << "\"count\": "    << s.count[i]
           << ", \"total_ms\": " << (s.total_ns[i] / 1.0e6)
           << "}";
    }
    os << ",\n    \"_keyswitch_total_ms\": " << s.keyswitch_ms();
}

}  // namespace op_prof
