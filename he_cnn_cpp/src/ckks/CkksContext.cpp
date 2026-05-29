// CkksContext implementation.

#include "ckks/CkksContext.h"

#include "common/op_profiler.h"
#include "common/utils.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

using namespace lbcrypto;

namespace fs = std::filesystem;

namespace {

constexpr const char* kCryptoFile      = "cryptocontext.bin";
constexpr const char* kPublicKeyFile   = "key-public.bin";
constexpr const char* kSecretKeyFile   = "key-secret.bin";
constexpr const char* kEvalMultKeyFile = "key-eval-mult.bin";

std::ifstream open_binary_in(const std::string& path, const char* context) {
    std::ifstream stream(path, std::ios::in | std::ios::binary);
    if (!stream) {
        throw std::runtime_error(std::string(context) +
                                 ": cannot open " + path);
    }
    return stream;
}

std::ofstream open_binary_out(const std::string& path, const char* context) {
    std::ofstream stream(path, std::ios::out | std::ios::binary);
    if (!stream) {
        throw std::runtime_error(std::string(context) +
                                 ": cannot open " + path);
    }
    return stream;
}

}  // namespace

// -----------------------------------------------------------------------
// Settings helper.
// -----------------------------------------------------------------------

uint32_t CkksContext::Settings::depth_budget() const {
    const uint32_t budget_sum =
        bootstrap_level_budget[0] + bootstrap_level_budget[1];
    return FHECKKSRNS::GetBootstrapDepth(budget_sum, bootstrap_level_budget,
                                         SPARSE_TERNARY);
}

// -----------------------------------------------------------------------
// Initialization.
// -----------------------------------------------------------------------

void CkksContext::initialize(const Settings& cfg) {
    settings_ = cfg;

    CCParams<CryptoContextCKKSRNS> params;

    // ---- security profile -------------------------------------------------
    params.SetSecretKeyDist(SPARSE_TERNARY);
    params.SetSecurityLevel(
        (cfg.classic_security_level == 0) ? HEStd_NotSet : HEStd_128_classic);

    // ---- depth budget -----------------------------------------------------
    const uint32_t boot_depth        = cfg.depth_budget();
    const uint32_t mult_chain_length = cfg.levels_pre_bootstrap + boot_depth;
    params.SetMultiplicativeDepth(mult_chain_length);

    // ---- packing + scaling ------------------------------------------------
    params.SetNumLargeDigits(cfg.num_large_digits);
    params.SetScalingModSize(cfg.scaling_mod_size);
    params.SetFirstModSize(cfg.first_mod_size);
    params.SetScalingTechnique(FLEXIBLEAUTO);
    params.SetBatchSize(cfg.slot_budget);

    // ---- context construction --------------------------------------------
    crypto_ = GenCryptoContext(params);
    crypto_->Enable(PKE);
    crypto_->Enable(KEYSWITCH);
    crypto_->Enable(LEVELEDSHE);
    crypto_->Enable(ADVANCEDSHE);
    crypto_->Enable(FHE);

    std::cout << "[ctx] ring_dim=" << crypto_->GetRingDimension()
              << " slot_budget=" << cfg.slot_budget
              << " mult_depth=" << mult_chain_length
              << " (pre_boot=" << cfg.levels_pre_bootstrap
              << " + boot=" << boot_depth << ")"
              << " scaling_mod=" << cfg.scaling_mod_size
              << " first_mod=" << cfg.first_mod_size
              << " level_budget={" << cfg.bootstrap_level_budget[0]
              << "," << cfg.bootstrap_level_budget[1] << "}"
              << " security="
              << (cfg.classic_security_level == 0 ? "HEStd_NotSet"
                                                  : "HEStd_128_classic")
              << std::endl;

    validate_runtime(cfg);

    // ---- (secret, public, EvalMult) keygen -------------------------------
    keys_ = crypto_->KeyGen();
    crypto_->EvalMultKeyGen(keys_.secretKey);
    key_triplet_ready_ = true;
    std::cout << "[keys] generated (secret, public, EvalMult) triplet"
              << std::endl;
}

void CkksContext::validate_runtime(const Settings& cfg) const {
    const uint32_t actual_ring = crypto_->GetRingDimension();

    if (actual_ring > cfg.ring_dimension_cap) {
        throw std::runtime_error(
            "context auto-grew RingDim to " + std::to_string(actual_ring) +
            " > Settings.ring_dimension_cap=" +
            std::to_string(cfg.ring_dimension_cap));
    }

    // CKKS packs N/2 = ring/2 conjugate pairs into the slot space; if the
    // configured batch (slot_budget) exceeds that, encodings would truncate.
    if (actual_ring < 2u * cfg.slot_budget) {
        throw std::runtime_error(
            "ring dimension " + std::to_string(actual_ring) +
            " < 2*slot_budget=" + std::to_string(2u * cfg.slot_budget) +
            " — encodings would truncate.");
    }
}

// -----------------------------------------------------------------------
// Persistence.
// -----------------------------------------------------------------------

namespace {

// On-disk identity of an artifact the persist/load pair has to round-trip.
// `name` is the filename within the target_dir, `label` is the noun used
// in error/log messages.
struct Artifact {
    const char* name;
    const char* label;
};

}  // namespace

void CkksContext::persist(const std::string& target_dir) {
    if (!key_triplet_ready_) {
        throw std::runtime_error("persist: keys not initialized");
    }
    fs::create_directories(target_dir);

    const std::string ctx_path = target_dir + "/" + kCryptoFile;
    if (!Serial::SerializeToFile(ctx_path, crypto_, SerType::BINARY)) {
        throw std::runtime_error("persist: failed writing cryptocontext to " +
                                 ctx_path);
    }

    const std::string emk_path = target_dir + "/" + kEvalMultKeyFile;
    auto emk_stream = open_binary_out(emk_path, "persist");
    if (!crypto_->SerializeEvalMultKey(emk_stream, SerType::BINARY)) {
        throw std::runtime_error("persist: failed writing EvalMult key to " +
                                 emk_path);
    }
    emk_stream.close();

    for (const char* stale : { kPublicKeyFile, kSecretKeyFile }) {
        const std::string p = target_dir + "/" + stale;
        if (fs::exists(p)) {
            fs::remove(p);
            std::cout << "[keys] removed stale " << p
                      << " (server side must not carry it)" << std::endl;
        }
    }

    std::cout << "[keys] persisted server subset under " << target_dir
              << "/  (cryptocontext + EvalMult — no pk, no sk)" << std::endl;
}

void CkksContext::load_from(const std::string& source_dir) {
    CryptoContextFactory<DCRTPoly>::ReleaseAllContexts();

    const std::string ctx_path = source_dir + "/" + kCryptoFile;
    if (!Serial::DeserializeFromFile(ctx_path, crypto_, SerType::BINARY)) {
        throw std::runtime_error("load_from: failed reading cryptocontext from " +
                                 ctx_path);
    }
    crypto_->Enable(PKE);
    crypto_->Enable(KEYSWITCH);
    crypto_->Enable(LEVELEDSHE);
    crypto_->Enable(ADVANCEDSHE);
    crypto_->Enable(FHE);

    const std::string emk_path = source_dir + "/" + kEvalMultKeyFile;
    auto emk_stream = open_binary_in(emk_path, "load_from");
    if (!crypto_->DeserializeEvalMultKey(emk_stream, SerType::BINARY)) {
        throw std::runtime_error("load_from: failed reading EvalMult key from " +
                                 emk_path);
    }
    emk_stream.close();

    key_triplet_ready_ = true;
    settings_.slot_budget = crypto_->GetEncodingParams()->GetBatchSize();
    std::cout << "[ctx] loaded server subset from " << source_dir
              << " (ring_dim=" << crypto_->GetRingDimension()
              << " slot_budget=" << settings_.slot_budget
              << "); pk and sk not loaded" << std::endl;
}

void CkksContext::load_public_key(const std::string& source_dir) {
    const std::string pk_path = source_dir + "/" + kPublicKeyFile;
    if (!Serial::DeserializeFromFile(pk_path, keys_.publicKey,
                                      SerType::BINARY)) {
        throw std::runtime_error("load_public_key: failed reading " + pk_path);
    }
    std::cout << "[ctx] loaded pk from " << source_dir
              << " (callers that encrypt may now do so)" << std::endl;
}

void CkksContext::load_secret_key(const std::string& source_dir) {
    const std::string sk_path = source_dir + "/" + kSecretKeyFile;
    if (!Serial::DeserializeFromFile(sk_path, keys_.secretKey,
                                      SerType::BINARY)) {
        throw std::runtime_error("load_secret_key: failed reading " + sk_path);
    }
    std::cout << "[ctx] loaded sk from " << source_dir
              << " (callers that decrypt may now do so)" << std::endl;
}

void CkksContext::adopt_triplet_from(const std::string& source_dir) {
    CryptoContextFactory<DCRTPoly>::ReleaseAllContexts();

    const std::string ctx_path = source_dir + "/" + kCryptoFile;
    const std::string pk_path  = source_dir + "/" + kPublicKeyFile;
    const std::string sk_path  = source_dir + "/" + kSecretKeyFile;

    if (!Serial::DeserializeFromFile(ctx_path, crypto_, SerType::BINARY)) {
        throw std::runtime_error("adopt_triplet_from: failed reading " + ctx_path);
    }
    crypto_->Enable(PKE);
    crypto_->Enable(KEYSWITCH);
    crypto_->Enable(LEVELEDSHE);
    crypto_->Enable(ADVANCEDSHE);
    crypto_->Enable(FHE);

    if (!Serial::DeserializeFromFile(pk_path, keys_.publicKey, SerType::BINARY)) {
        throw std::runtime_error("adopt_triplet_from: failed reading " + pk_path);
    }
    if (!Serial::DeserializeFromFile(sk_path, keys_.secretKey, SerType::BINARY)) {
        throw std::runtime_error("adopt_triplet_from: failed reading " + sk_path);
    }

    crypto_->EvalMultKeyGen(keys_.secretKey);

    key_triplet_ready_ = true;
    settings_.slot_budget = crypto_->GetEncodingParams()->GetBatchSize();
    std::cout << "[ctx] adopted client triplet from " << source_dir
              << " (ring_dim=" << crypto_->GetRingDimension()
              << " slot_budget=" << settings_.slot_budget
              << "); EvalMult derived from sk" << std::endl;
}


void CkksContext::persist_client_subset(const std::string& target_dir) const {
    if (!key_triplet_ready_) {
        throw std::runtime_error("persist_client_subset: keys not initialized");
    }
    fs::create_directories(target_dir);

    const std::string ctx_path = target_dir + "/" + kCryptoFile;
    const std::string pk_path  = target_dir + "/" + kPublicKeyFile;
    const std::string sk_path  = target_dir + "/" + kSecretKeyFile;

    if (!Serial::SerializeToFile(ctx_path, crypto_, SerType::BINARY)) {
        throw std::runtime_error("persist_client_subset: failed writing " + ctx_path);
    }
    if (!Serial::SerializeToFile(pk_path, keys_.publicKey, SerType::BINARY)) {
        throw std::runtime_error("persist_client_subset: failed writing " + pk_path);
    }
    if (!Serial::SerializeToFile(sk_path, keys_.secretKey, SerType::BINARY)) {
        throw std::runtime_error("persist_client_subset: failed writing " + sk_path);
    }
    std::cout << "[keys] client subset mirrored to " << target_dir << "/"
              << std::endl;
}

// -----------------------------------------------------------------------
// Encode / encrypt / decrypt.
// -----------------------------------------------------------------------

Ptxt CkksContext::encode_values(uint32_t target_level, uint32_t target_slots,
                                const std::vector<double>& values) const {
    if (values.size() != target_slots) {
        throw std::runtime_error(
            "encode_values: slot/value count mismatch — values=" +
            std::to_string(values.size()) +
            " target_slots=" + std::to_string(target_slots));
    }
    // CKKS plaintext factory: scaleDeg=1 (one scaling-mod consumed),
    // target_level fixes the level we encode at, target_slots is the
    // batch size for this particular plaintext.
    return crypto_->MakeCKKSPackedPlaintext(values, /*scaleDeg=*/1,
                                            target_level, nullptr,
                                            target_slots);
}

Ctxt CkksContext::encrypt_values(uint32_t target_level, uint32_t target_slots,
                                 const std::vector<double>& values) const {
    Ptxt encoded = encode_values(target_level, target_slots, values);
    return crypto_->Encrypt(keys_.publicKey, encoded);
}

Ctxt CkksContext::encrypt_plaintext(const Ptxt& pt) const {
    return crypto_->Encrypt(keys_.publicKey, pt);
}

std::vector<double> CkksContext::decrypt_to_real(const Ctxt& ct,
                                                 uint32_t expected_slots) const {
    Ptxt cleartext;
    crypto_->Decrypt(keys_.secretKey, ct, &cleartext);
    cleartext->SetLength(expected_slots);
    // GetRealPackedValue returns a reference to an internal buffer; copy
    // it into our own owning vector so the caller can hold on past the
    // plaintext's lifetime.
    const auto& packed = cleartext->GetRealPackedValue();
    return std::vector<double>(packed.begin(), packed.end());
}

// -----------------------------------------------------------------------
// Rotation-key bundles.
// -----------------------------------------------------------------------

void CkksContext::mint_rotation_keys(const std::string& indices_path) {
    // The indices file is one int per line; load_csv_doubles handles
    // either CSV or one-per-line layouts uniformly.
    const std::vector<double> raw_indices = utils::load_csv_doubles(indices_path);
    if (raw_indices.empty()) {
        throw std::runtime_error("mint_rotation_keys: no indices in " +
                                 indices_path);
    }

    std::vector<int32_t> rotations;
    rotations.reserve(raw_indices.size());
    for (double value : raw_indices) {
        rotations.push_back(static_cast<int32_t>(value));
    }

    std::cout << "[rot] generating " << rotations.size()
              << " automorphism keys from " << indices_path << ":";
    for (int32_t idx : rotations) std::cout << " " << idx;
    std::cout << std::endl;

    crypto_->EvalRotateKeyGen(keys_.secretKey, rotations);
}

void CkksContext::serialize_automorphism_map(
        const std::string& bundle_out_path) {
    fs::create_directories(fs::path(bundle_out_path).parent_path());
    auto bundle_sink = open_binary_out(bundle_out_path,
                                       "serialize_automorphism_map");
    if (!crypto_->SerializeEvalAutomorphismKey(bundle_sink, SerType::BINARY)) {
        throw std::runtime_error(
            "serialize_automorphism_map: serialize failed for " +
            bundle_out_path);
    }
    bundle_sink.close();
    std::cout << "[rot] wrote " << bundle_out_path << std::endl;
}

void CkksContext::install_rotation_bundle(const std::string& bundle_path) {
    auto bundle_source = open_binary_in(bundle_path,
                                        "install_rotation_bundle");
    if (!crypto_->DeserializeEvalAutomorphismKey(bundle_source,
                                                  SerType::BINARY)) {
        throw std::runtime_error(
            "install_rotation_bundle: deserialize failed for " + bundle_path);
    }
    bundle_source.close();
    std::cout << "[rot] installed " << bundle_path << std::endl;
}

void CkksContext::wipe_rotation_keys() {
    CryptoContextImpl<DCRTPoly>::ClearEvalAutomorphismKeys();
}

// -----------------------------------------------------------------------
// Bootstrap setup.
// -----------------------------------------------------------------------

void CkksContext::prime_bootstrap_tables(uint32_t bootstrap_slot_count) {
    crypto_->EvalBootstrapSetup(settings_.bootstrap_level_budget,
                                /*dim1=*/{0, 0}, bootstrap_slot_count);
    const auto& budget = settings_.bootstrap_level_budget;
    std::cout << "[boot] EvalBootstrapSetup slots=" << bootstrap_slot_count
              << " level_budget={" << budget[0] << "," << budget[1] << "}"
              << std::endl;
}

void CkksContext::mint_bootstrap_rot_keys(uint32_t bootstrap_slot_count) {
    if (!key_triplet_ready_) {
        throw std::runtime_error("mint_bootstrap_rot_keys: keys not initialized");
    }
    crypto_->EvalBootstrapSetup(settings_.bootstrap_level_budget,
                                /*dim1=*/{0, 0}, bootstrap_slot_count);
    crypto_->EvalBootstrapKeyGen(keys_.secretKey, bootstrap_slot_count);
    const auto& budget = settings_.bootstrap_level_budget;
    std::cout << "[boot] minted bootstrap keys slots=" << bootstrap_slot_count
              << " level_budget={" << budget[0] << "," << budget[1] << "}"
              << std::endl;
}

Ctxt CkksContext::refresh_via_bootstrap(const Ctxt& ct) const {
    ConstCiphertext<DCRTPoly> input_view = ct;
    return OP_PROF(op_prof::Op::Bootstrap,
                   crypto_->EvalBootstrap(input_view));
}

void CkksContext::drop_bootstrap_rot_keys() {
    // OpenFHE 1.5.1 stores bootstrap-rotation automorphism keys in the
    // same global table as user-generated rotation keys; clearing that
    // table is the only supported way to free them. The bootstrap-internal
    // plaintext precomputation tables remain resident — the 1.5.1 public
    // API exposes no path to release them, so callers that need a true
    // tear-down must exit the process.
    CryptoContextImpl<DCRTPoly>::ClearEvalAutomorphismKeys();
}

// -----------------------------------------------------------------------
// Ciphertext I/O.
// -----------------------------------------------------------------------

void CkksContext::write_ciphertext(const Ctxt& ct,
                                   const std::string& path) const {
    fs::create_directories(fs::path(path).parent_path());
    if (!Serial::SerializeToFile(path, ct, SerType::BINARY)) {
        throw std::runtime_error("write_ciphertext: failed writing " + path);
    }
}

Ctxt CkksContext::read_ciphertext(const std::string& path) const {
    Ctxt ct;
    if (!Serial::DeserializeFromFile(path, ct, SerType::BINARY)) {
        throw std::runtime_error("read_ciphertext: failed reading " + path);
    }
    return ct;
}

// -----------------------------------------------------------------------
// Chebyshev coefficient cache.
// -----------------------------------------------------------------------

void CkksContext::cache_chebyshev_coefficients(const std::string& path) {
    chebyshev_cache_ = utils::load_csv_doubles(path);
    if (chebyshev_cache_.empty()) {
        throw std::runtime_error("cache_chebyshev_coefficients: empty " + path);
    }
    // OpenFHE's EvalChebyshevSeries adds `coefficients[0] / 2` rather
    // than the full c_0 (the half-weight convention). The cached series
    // here uses the standard convention, so we pre-double c_0 once at
    // load time; that way EvalChebyshevSeries reconstructs the original
    // expansion exactly without any per-call adjustment.
    chebyshev_cache_[0] *= 2.0;
    std::cout << "[cheb] cached " << chebyshev_cache_.size()
              << " coefficients (deg " << (chebyshev_cache_.size() - 1)
              << ") from " << path
              << "; pre-doubled c_0 for half-weight convention" << std::endl;
}
