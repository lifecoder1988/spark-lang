#!/usr/bin/env bash
set -euo pipefail

# Sync spark-lang to a target DGX Spark host (CUDA 13.0, GB10 sm_121a)
# and compile + run all C++20/CUDA13 tests natively on hardware.
TARGET_HOST="${1:-spark-node0}"
REMOTE_DIR="${2:-~/spark-lang}"

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
echo "[spark-lang] Running architecture & dependency hard gate..."
python3 "${ROOT_DIR}/scripts/arch_gate.py"

echo "[spark-lang] Syncing workspace to ${TARGET_HOST}:${REMOTE_DIR} ..."
rsync -az --delete \
  --exclude '.git' \
  --exclude 'engine/build' \
  --exclude '__pycache__' \
  --exclude '.pytest_cache' \
  "${ROOT_DIR}/" "${TARGET_HOST}:${REMOTE_DIR}/"

echo "[spark-lang] Building C++20/CUDA13 (sm_121a) engine on ${TARGET_HOST} ..."
ssh "${TARGET_HOST}" "set -euo pipefail
  export PATH=/usr/local/cuda/bin:\$PATH
  cd ${REMOTE_DIR}
  cmake -S engine -B engine/build -G Ninja \
    -DCMAKE_CUDA_ARCHITECTURES=121a-real \
    -DCMAKE_BUILD_TYPE=Release
  cmake --build engine/build -j
  ctest --test-dir engine/build --output-on-failure -V
"
