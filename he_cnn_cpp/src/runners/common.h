// Helpers shared across the runners_{keygen,gates,inference} group and
// the bisect runners in bisects.cpp. Header-only so each translation
// unit can pull only what it needs without a runners-common.cpp link.

#ifndef HE_CNN_CPP_RUNNERS_COMMON_H
#define HE_CNN_CPP_RUNNERS_COMMON_H

#include "ckks/CkksContext.h"
#include "common/constants.h"

#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>


inline std::string b2_act2_ctxt_path(int img_idx) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s/img%04d_b2_act2.ctxt",
                  kIntermediateDir, img_idx);
    return buf;
}

inline void require_bundle_present(const char* path, const char* mint_hint) {
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error(std::string("load_for_inference: missing ") +
                                 path + "; run " + mint_hint + " first");
    }
}


inline void load_for_inference(CkksContext& ctx) {
    ctx.load_from(kKeysDir);
    require_bundle_present(kRotCnnKeyPath,       "./he_cnn_keygen cnn");
    require_bundle_present(kRotBoot16384KeyPath, "./he_cnn_keygen boot16384");
    require_bundle_present(kRotBoot8192KeyPath,  "./he_cnn_keygen boot8192");
    ctx.prime_bootstrap_tables(kBlock2BootstrapSlots);
    ctx.prime_bootstrap_tables(kBlock3BootstrapSlots);
    ctx.install_rotation_bundle(kRotCnnKeyPath);
    ctx.install_rotation_bundle(kRotBoot16384KeyPath);
    ctx.install_rotation_bundle(kRotBoot8192KeyPath);
}

inline void load_client_keys(CkksContext& ctx) {
    const std::string client_pk_path =
        std::string(kClientKeysDir) + "/key-public.bin";
    const std::string client_sk_path =
        std::string(kClientKeysDir) + "/key-secret.bin";
    if (std::filesystem::exists(client_pk_path)) {
        ctx.load_public_key(kClientKeysDir);
    }
    if (std::filesystem::exists(client_sk_path)) {
        ctx.load_secret_key(kClientKeysDir);
    }
}

#endif  // HE_CNN_CPP_RUNNERS_COMMON_H
