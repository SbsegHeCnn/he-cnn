# Cross-build image for the Raspberry Pi 3 client keygen binary.
#
# Target: Raspberry Pi 3 / 3B / 3B+ running Raspberry Pi OS 64-bit
# (Debian bookworm, aarch64). Built on an x86_64 host via QEMU
# user-mode emulation under Docker's --platform=linux/arm64.
#
# Two stages:
#   1. builder — installs toolchain, builds OpenFHE 1.5.1 from source,
#                then builds he_cnn_client_keygen against that install.
#   2. dist    — minimal staging layer holding /dist/{bin,lib,etc} so
#                the build script can `docker create` + `docker cp`
#                a tarball ready to copy to the Pi.
#
# Build context is the parent he_cnn_cpp/ directory (the script in
# build-pi.sh handles that), so the COPY paths below are relative
# to he_cnn_cpp/.

# syntax=docker/dockerfile:1.6
FROM --platform=linux/arm64 arm64v8/debian:bookworm-slim AS builder

ARG OPENFHE_TAG=v1.5.1
ARG JOBS=4

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        ca-certificates \
        autoconf \
        libomp-dev \
    && rm -rf /var/lib/apt/lists/*

# ---- OpenFHE 1.5.1 (shared-lib install under /usr/local) ---------------
# Keeping this as its own layer means rebuilding the client binary does
# not re-trigger the OpenFHE compile, which is by far the slow step
# under emulation.
WORKDIR /src
RUN git clone --depth 1 --branch ${OPENFHE_TAG} \
        https://github.com/openfheorg/openfhe-development.git openfhe
WORKDIR /src/openfhe/build
RUN cmake -DCMAKE_BUILD_TYPE=Release \
          -DBUILD_SHARED=ON \
          -DBUILD_STATIC=OFF \
          -DBUILD_EXAMPLES=OFF \
          -DBUILD_BENCHMARKS=OFF \
          -DBUILD_UNITTESTS=OFF \
          .. \
 && cmake --build . -j${JOBS} \
 && cmake --install . \
 && ldconfig

# ---- he_cnn_client_{keygen,encrypt,decrypt} ----------------------------
COPY pi-cross/CMakeLists.txt        /src/client/CMakeLists.txt
COPY src/main_client_keygen.cpp     /src/client/src/main_client_keygen.cpp
COPY src/main_client_encrypt.cpp    /src/client/src/main_client_encrypt.cpp
COPY src/main_client_decrypt.cpp    /src/client/src/main_client_decrypt.cpp
WORKDIR /src/client/build
RUN cmake -DCMAKE_BUILD_TYPE=Release .. \
 && cmake --build . -j${JOBS}

# ---- Stage the deliverable --------------------------------------------
# Copy the binaries and the OpenFHE shared libs into /dist. libgomp and
# libstdc++ are intentionally NOT bundled — Raspberry Pi OS bookworm
# already provides matching versions. ldd output is included so the user
# can verify nothing unexpected is dynamically linked.
RUN mkdir -p /dist/bin /dist/lib \
 && cp /src/client/build/he_cnn_client_keygen  /dist/bin/ \
 && cp /src/client/build/he_cnn_client_encrypt /dist/bin/ \
 && cp /src/client/build/he_cnn_client_decrypt /dist/bin/ \
 && cp -P /usr/local/lib/libOPENFHE*.so* /dist/lib/ \
 && ldd /dist/bin/he_cnn_client_keygen  > /dist/ldd_keygen.txt \
 && ldd /dist/bin/he_cnn_client_encrypt > /dist/ldd_encrypt.txt \
 && ldd /dist/bin/he_cnn_client_decrypt > /dist/ldd_decrypt.txt \
 && ls -la /dist/bin /dist/lib | tee /dist/manifest.txt

# Tiny final layer just to make docker-cp-ing /dist easy.
FROM --platform=linux/arm64 arm64v8/debian:bookworm-slim AS dist
COPY --from=builder /dist /dist
WORKDIR /dist
