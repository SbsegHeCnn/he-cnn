#!/usr/bin/env bash
# Build the Raspberry Pi 3 (aarch64) client keygen tarball.
#
# Steps:
#   1. docker build the cross-image (OpenFHE 1.5.1 + he_cnn_client_keygen
#      under linux/arm64 emulation).
#   2. Create a transient container from the dist stage and docker cp
#      /dist out as `he_cnn_client_keygen-pi.tar.gz` next to this script.
#
# Re-runs are cheap once OpenFHE has been built once — Docker caches
# that layer until OPENFHE_TAG or the Dockerfile changes.

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${HERE}/.." && pwd)"

IMAGE_TAG="${IMAGE_TAG:-he_cnn_client_keygen-pi:latest}"
TARBALL="${TARBALL:-${HERE}/he_cnn_client_keygen-pi-v2.tar.gz}"
JOBS="${JOBS:-$(nproc)}"

echo "[build-pi] context=${PROJECT_ROOT}"
echo "[build-pi] image  =${IMAGE_TAG}"
echo "[build-pi] tarball=${TARBALL}"
echo "[build-pi] jobs   =${JOBS}"

docker build \
    --platform=linux/arm64 \
    --build-arg JOBS="${JOBS}" \
    -t "${IMAGE_TAG}" \
    -f "${HERE}/Dockerfile" \
    "${PROJECT_ROOT}"

CID="$(docker create --platform=linux/arm64 "${IMAGE_TAG}")"
trap 'docker rm -f "${CID}" >/dev/null 2>&1 || true' EXIT

STAGE="$(mktemp -d)"
docker cp "${CID}:/dist/." "${STAGE}/"

echo "[build-pi] staged artifacts:"
ls -la "${STAGE}"

tar -C "${STAGE}" -czf "${TARBALL}" .
echo "[build-pi] wrote ${TARBALL} ($(du -h "${TARBALL}" | cut -f1))"

cat <<EOF

Next steps on the Pi (Raspberry Pi OS 64-bit, bookworm):

  # On the Pi:
  sudo apt update && sudo apt install -y libgomp1
  mkdir -p ~/he_cnn_client && cd ~/he_cnn_client
  # scp ${TARBALL} from the host to here, then:
  tar xzf $(basename "${TARBALL}")
  LD_LIBRARY_PATH=./lib ./bin/he_cnn_client_keygen ./keys_client

The binary writes keys into the directory given on argv[1]
(default ./keys_client relative to CWD).
EOF
