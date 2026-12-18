#!/usr/bin/env bash
set -euo pipefail

# Sync spark-lang to a target DGX Spark SSH host and compile + run all
# C++20/CUDA13 (sm_121a) and Python tests natively on GB10 hardware.
TARGET_HOST="${1:-${SPARK_BUILD_HOST:?Usage: $0 <spark-ssh-host> [remote-dir] (or set SPARK_BUILD_HOST)}}"
REMOTE_DIR="${2:-~/spark-lang}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "[spark-lang] Running architecture & dependency hard gate..."
python3 "${REPO_ROOT}/scripts/arch_gate.py"

echo "[spark-lang] Syncing workspace to ${TARGET_HOST}:${REMOTE_DIR} ..."
rsync -az --delete \
  --exclude '.git' \
  --exclude 'engine/build' \
  --exclude '.venv' \
  --exclude '__pycache__' \
  --exclude '.pytest_cache' \
  --exclude '.ruff_cache' \
  "${REPO_ROOT}/" "${TARGET_HOST}:${REMOTE_DIR}/"

if [[ "${REMOTE_DIR}" == "~" ]]; then
  REMOTE_CD_EXPR='cd "$HOME"'
elif [[ "${REMOTE_DIR}" == "~/"* ]]; then
  printf -v ESC_SUB '%q' "${REMOTE_DIR#\~/}"
  REMOTE_CD_EXPR="cd \"\$HOME\"/${ESC_SUB}"
else
  printf -v ESC_DIR '%q' "${REMOTE_DIR}"
  REMOTE_CD_EXPR="cd ${ESC_DIR}"
fi

echo "[spark-lang] Building C++20/CUDA13 (sm_121a) engine on ${TARGET_HOST} ..."
ssh "${TARGET_HOST}" "set -euo pipefail
  export PATH=/usr/local/cuda/bin:\$PATH
  ${REMOTE_CD_EXPR}
  BUILD_JOBS=\"${SPARK_BUILD_JOBS:-}\"
  if [[ -z \"\${BUILD_JOBS}\" ]]; then
    AVAIL_MB=\$(awk '/MemAvailable:/ {print int(\$2/1024)}' /proc/meminfo 2>/dev/null || echo 16384)
    SAFE_JOBS=\$(( (AVAIL_MB - 4096) / 1024 ))
    (( SAFE_JOBS < 2 )) && SAFE_JOBS=2
    NPROC=\$(nproc 2>/dev/null || echo 4)
    (( SAFE_JOBS > NPROC )) && SAFE_JOBS=\${NPROC}
    BUILD_JOBS=\${SAFE_JOBS}
  fi
  echo \"[spark-lang] Compiling with -j \${BUILD_JOBS} ...\"
  cmake -S engine -B engine/build -G Ninja \
    -DCMAKE_CUDA_ARCHITECTURES=121a-real \
    -DCMAKE_BUILD_TYPE=Release
  cmake --build engine/build -j \"\${BUILD_JOBS}\"
  ctest --test-dir engine/build --output-on-failure -V
  if python3 -c 'import pytest' >/dev/null 2>&1; then
    SPARK_INFER_BIN=\"\$(pwd)/engine/build/spark-infer\" python3 -m pytest tools/tests -v
  fi
"
