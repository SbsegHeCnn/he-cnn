cmake_minimum_required(VERSION 3.16.3)
project(he_cnn_cpp CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Standard OpenFHE 1.5.1 CMake recipe (the install is expected under
# /usr/local; CMake auto-detects via `find_package(OpenFHE)`).
find_package(OpenFHE CONFIG REQUIRED)
if(OpenFHE_FOUND)
    message(STATUS "OpenFHE Version: ${BASE_OPENFHE_VERSION}")
    message(STATUS "OpenFHE include: ${OpenFHE_INCLUDE}")
    message(STATUS "OpenFHE libdir : ${OpenFHE_LIBDIR}")
else()
    message(FATAL_ERROR "OpenFHE not found")
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenFHE_CXX_FLAGS}")

include_directories(${OPENMP_INCLUDES})
include_directories(${OpenFHE_INCLUDE})
include_directories(${OpenFHE_INCLUDE}/third-party/include)
include_directories(${OpenFHE_INCLUDE}/core)
include_directories(${OpenFHE_INCLUDE}/pke)
include_directories(${OpenFHE_INCLUDE}/binfhe)

link_directories(${OpenFHE_LIBDIR})
link_directories(${OPENMP_LIBRARIES})

if(UNIX AND NOT APPLE)
    add_link_options(-Wl,--no-as-needed)
endif()

set(CMAKE_EXE_LINKER_FLAGS "${OpenFHE_EXE_LINKER_FLAGS}")

# Shared library of pipeline + gate + runner code, linked by both the
# production (he_cnn) and debug (he_cnn_debug) binaries below. Keeps the
# CNN primitives, key-bundle management, and gate functions in one
# place so both executables stay in lockstep.
add_library(he_cnn_core STATIC
    src/ckks/CkksContext.h
    src/ckks/CkksContext.cpp
    src/cnn/conv.h
    src/cnn/conv.cpp
    src/cnn/pool.h
    src/cnn/pool.cpp
    src/cnn/head.h
    src/cnn/head.cpp
    src/cnn/misc.h
    src/cnn/misc.cpp
    src/cnn/mask_patterns.h
    src/cnn/mask_patterns.cpp
    src/cnn/pipeline.h
    src/cnn/pipeline.cpp
    src/common/utils.h
    src/common/constants.h
    src/common/op_profiler.h
    src/common/op_profiler.cpp
    src/verify/gate_helpers.h
    src/verify/gate_helpers.cpp
    src/verify/gates.h
    src/verify/gates.cpp
    src/verify/bisects.h
    src/verify/bisects.cpp
    src/runners/common.h
    src/runners/keygen.h
    src/runners/keygen.cpp
    src/runners/gates.h
    src/runners/gates.cpp
    src/runners/inference.h
    src/runners/inference.cpp
)
target_include_directories(he_cnn_core PUBLIC src)
target_link_libraries(he_cnn_core ${OpenFHE_SHARED_LIBRARIES})

# Production binary: encrypted-inference entry point.
add_executable(he_cnn src/main.cpp)
target_link_libraries(he_cnn he_cnn_core ${OpenFHE_SHARED_LIBRARIES})

# Keygen binary: standalone one-time setup. Mints the cryptocontext,
# key triplet, and the three rotation-key bundles (rot-cnn.bin,
# rot-bootstrap-16384.bin, rot-bootstrap-8192.bin) consumed by he_cnn /
# he_cnn_debug.
add_executable(he_cnn_keygen src/main_keygen.cpp)
target_link_libraries(he_cnn_keygen he_cnn_core ${OpenFHE_SHARED_LIBRARIES})

# Debug binary: per-block gates + per-op bisects against the NumPy
# reference. Used for reproducibility verification, not end-user inference.
add_executable(he_cnn_debug src/main_debug.cpp)
target_link_libraries(he_cnn_debug he_cnn_core ${OpenFHE_SHARED_LIBRARIES})

# Client keygen binary: standalone, links only against OpenFHE (no
# he_cnn_core), so it can be shipped as a self-contained client artifact.
# Generates (sk, pk) for the same cryptocontext used by the cloud, and
# reports peak RAM so a deployer can verify the client's memory budget.
add_executable(he_cnn_client_keygen src/main_client_keygen.cpp)
target_link_libraries(he_cnn_client_keygen ${OpenFHE_SHARED_LIBRARIES})

# Client encrypt binary: standalone, links only against OpenFHE. Reads
# (cryptocontext, pk) and a .npy packed image, writes the encrypted
# ciphertext. The server (he_cnn / he_cnn_inference_bench) reads this
# ciphertext — the plaintext image never leaves the client.
add_executable(he_cnn_client_encrypt src/main_client_encrypt.cpp)
target_link_libraries(he_cnn_client_encrypt ${OpenFHE_SHARED_LIBRARIES})

# Client decrypt binary: standalone, links only against OpenFHE. Reads
# (cryptocontext, sk) and the server's returned ciphertext, writes the
# decrypted 8192-slot logits as the text format
# scripts/4_inference/verify_inference.py expects.
add_executable(he_cnn_client_decrypt src/main_client_decrypt.cpp)
target_link_libraries(he_cnn_client_decrypt ${OpenFHE_SHARED_LIBRARIES})

# Client keygen benchmark binary: one phase per invocation, emits JSON.
# Driven by scripts/5_bench/bench_client_keygen.py for multi-iter aggregation.
# Links he_cnn_core to reuse CkksContext's mint_rotation_keys /
# mint_bootstrap_rot_keys (no need to inline the OpenFHE plumbing the
# Pi-targeted client keygen had to duplicate). High-tier client only.
add_executable(he_cnn_keygen_bench src/main_keygen_bench.cpp)
target_link_libraries(he_cnn_keygen_bench he_cnn_core ${OpenFHE_SHARED_LIBRARIES})

# Server inference benchmark binary: runs N encrypted inferences on a
# single image, in-process (keys load once), with per-layer chrono
# timing and per-layer RSS sampling. Driven by scripts/5_bench/bench_inference.py
# for the host-info wrapping + summary table.
add_executable(he_cnn_inference_bench src/main_inference_bench.cpp)
target_link_libraries(he_cnn_inference_bench he_cnn_core ${OpenFHE_SHARED_LIBRARIES})

# Local batch-evaluation binary — bench/eval only. Combines client-side
# encrypt + server-side inference + client-side decrypt in a single
# process so a full test-set sweep (e.g. PneumoniaMNIST's 624 images)
# pays the key-load and bootstrap-precomp setup once. Requires both
# server keys and client pk+sk on the same host; the production split
# binaries (he_cnn / he_cnn_client_*) stay untouched.
add_executable(he_cnn_batch_eval src/main_batch_eval.cpp)
target_link_libraries(he_cnn_batch_eval he_cnn_core ${OpenFHE_SHARED_LIBRARIES})
