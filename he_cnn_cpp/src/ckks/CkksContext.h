// CkksContext — owns the OpenFHE CKKS cryptocontext and its associated
// keys, exposes a thin encode/encrypt/decrypt facade, and manages
// rotation-key bundles + bootstrap precomputation state.
//
// The CNN-layer primitives live in cnn_*.{h,cpp} as free functions that
// take a CkksContext by reference, so this class stays narrowly focused
// on key/material lifecycle.

#ifndef HE_CNN_CPP_CKKS_CONTEXT_H
#define HE_CNN_CPP_CKKS_CONTEXT_H

#include <openfhe.h>
#include <cryptocontext-ser.h>
#include <key/key-ser.h>
#include <scheme/ckksrns/ckksrns-ser.h>

#include <cstdint>
#include <string>
#include <vector>

using Ctxt = lbcrypto::Ciphertext<lbcrypto::DCRTPoly>;
using Ptxt = lbcrypto::Plaintext;

class CkksContext {
public:
    // Tunable knobs. Defaults reproduce the published configuration
    // (deg-27 chain at HEStd_128_classic, ring 2^16, level_budget {3,3}).
    // Real lambda >= 128 at these settings.
    struct Settings {
        uint32_t levels_pre_bootstrap   = 13;
        std::vector<uint32_t> bootstrap_level_budget = {3, 3};
        uint32_t scaling_mod_size       = 47;
        uint32_t first_mod_size         = 52;
        uint32_t num_large_digits       = 3;
        uint32_t slot_budget            = 32768;
        int      classic_security_level = 1;          // 1 -> HEStd_128_classic
        uint32_t ring_dimension_cap     = 1u << 16;

        // Total bootstrap-internal depth — i.e. how many levels the
        // bootstrap operator itself consumes given this level_budget.
        // Lives on Settings so the cap-vs-chain bookkeeping can be
        // assembled from a single source of truth.
        uint32_t depth_budget() const;
    };

    CkksContext() = default;

    // Construct context + (secret, public, EvalMult) triplet from scratch.
    // Aborts if OpenFHE auto-grows the ring above `ring_dimension_cap`.
    void initialize(const Settings& cfg);

    // Persistence — server-side artifacts only: cryptocontext +
    // EvalMult. Neither pk nor sk lands on the server's disk; both live
    // in kClientKeysDir. The forward-pass primitives use EvalMult +
    // rotation + bootstrap keys, none of which depend on pk or sk.
    void persist(const std::string& target_dir);
    void load_from(const std::string& source_dir);

    // Load pk / sk from a separate directory (typically kClientKeysDir).
    // Inference/bench never call these; debug gates do, to encrypt the
    // gate input and decrypt intermediates against the NumPy reference.
    void load_public_key(const std::string& source_dir);
    void load_secret_key(const std::string& source_dir);

    void adopt_triplet_from(const std::string& source_dir);
    void persist_client_subset(const std::string& target_dir) const;

    // CKKS encoding / encryption / decryption facade.
    Ptxt encode_values(uint32_t target_level, uint32_t target_slots,
                       const std::vector<double>& values) const;
    Ctxt encrypt_values(uint32_t target_level, uint32_t target_slots,
                        const std::vector<double>& values) const;
    Ctxt encrypt_plaintext(const Ptxt& pt) const;
    std::vector<double> decrypt_to_real(const Ctxt& ct,
                                        uint32_t expected_slots) const;

    void mint_rotation_keys(const std::string& indices_path);
    void serialize_automorphism_map(const std::string& bundle_out_path);
    void install_rotation_bundle(const std::string& bundle_path);
    void wipe_rotation_keys();

    void prime_bootstrap_tables(uint32_t bootstrap_slot_count);
    void mint_bootstrap_rot_keys(uint32_t bootstrap_slot_count);
    Ctxt refresh_via_bootstrap(const Ctxt& ct) const;
    void drop_bootstrap_rot_keys();

    // Ciphertext serialization
    void write_ciphertext(const Ctxt& ct, const std::string& path) const;
    Ctxt read_ciphertext(const std::string& path) const;

    // Chebyshev coefficient cache. Pre-doubles c_0 to match OpenFHE's
    // half-weight convention so EvalChebyshevSeries computes the standard
    // expansion exactly. The cached vector is consumed by
    // cheb_activation() in cnn_misc.
    void cache_chebyshev_coefficients(const std::string& path);
    const std::vector<double>& cached_chebyshev_coefficients() const {
        return chebyshev_cache_;
    }

    // Accessors.
    const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& crypto() const { return crypto_; }
    const lbcrypto::KeyPair<lbcrypto::DCRTPoly>& keys() const { return keys_; }
    uint32_t ring_dimension() const { return crypto_->GetRingDimension(); }
    uint32_t slot_budget() const { return settings_.slot_budget; }
    const std::vector<uint32_t>& bootstrap_level_budget() const {
        return settings_.bootstrap_level_budget;
    }

private:
    // Post-`GenCryptoContext` sanity checks against the requested
    // Settings (ring-dimension cap, slot-budget vs ring, etc).
    void validate_runtime(const Settings& cfg) const;

    Settings settings_;
    lbcrypto::CryptoContext<lbcrypto::DCRTPoly> crypto_;
    lbcrypto::KeyPair<lbcrypto::DCRTPoly> keys_;
    bool key_triplet_ready_ = false;
    std::vector<double> chebyshev_cache_;
};

#endif  // HE_CNN_CPP_CKKS_CONTEXT_H
