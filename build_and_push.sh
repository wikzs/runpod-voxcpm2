#!/usr/bin/env bash
set -euo pipefail

# Override IMAGE_TAG for GHCR, e.g.:
#   IMAGE_TAG=ghcr.io/<github-user>/runpod-voxcpm2:v1 ./build_and_push.sh
IMAGE_TAG="${IMAGE_TAG:-elwick26/runpod-voxcpm2:v1}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Building and pushing ${IMAGE_TAG} (linux/amd64) from ${SCRIPT_DIR}..."
docker buildx build \
  --platform linux/amd64 \
  --tag "${IMAGE_TAG}" \
  --push \
  "${SCRIPT_DIR}"

echo "Done: ${IMAGE_TAG}"
