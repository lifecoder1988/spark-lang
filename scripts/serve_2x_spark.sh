#!/usr/bin/env bash
set -euo pipefail

# Standardized 2x DGX Spark cluster launcher for spark-infer (OpenAI HTTP/SSE server).
# Launches worker rank 1 on RANK1_HOST via SSH and runs API rank 0 locally (or on RANK0_HOST).
# Note: Never modifies or kills unrelated user services.

usage() {
  cat <<'EOF'
Usage:
  RANK0_WEIGHTS=/path/to/rank0.spkw \
  RANK1_WEIGHTS=/path/to/rank1.spkw \
  TOKENIZER=/path/to/tokenizer.json \
  bash scripts/serve_2x_spark.sh [options]

Options:
  --rank0-host <host>      SSH host or 'local' for rank 0 (default: local)
  --rank1-host <host>      SSH host for rank 1 (default: spark-node1)
  --peers <ip0:p0,ip1:p1>  RoCE/TCP peer bootstrap endpoints (default: 10.0.0.1:29500,10.0.0.2:29500)
  --vision-spkw <path>     Optional standalone 32-layer vision.spkw sidecar path
  --engram <l1,l14>        Optional comma-separated .spke Engram paths (same path on both ranks)
  --overlay <ablit.spko>   Optional .spko abliteration overlay path
  --host <bind_ip>         HTTP bind host on rank 0 (default: 0.0.0.0)
  --port <port>            HTTP port on rank 0 (default: 8888)
  --bin <path>             Path to spark-infer binary (default: ~/spark-lang/engine/build/spark-infer)
  --transport <mode>       auto|rdma|tcp (default: auto)
  --dry-run                Print resolved commands without executing
  -h, --help               Show this help
EOF
}

RANK0_HOST="local"
RANK1_HOST="spark-node1"
PEERS="10.0.0.1:29500,10.0.0.2:29500"
VISION_SPKW=""
ENGRAM=""
OVERLAY=""
HTTP_HOST="0.0.0.0"
HTTP_PORT="8888"
BIN_PATH="\${HOME}/spark-lang/engine/build/spark-infer"
TRANSPORT="auto"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rank0-host) RANK0_HOST="$2"; shift 2 ;;
    --rank1-host) RANK1_HOST="$2"; shift 2 ;;
    --peers)       PEERS="$2"; shift 2 ;;
    --vision-spkw) VISION_SPKW="$2"; shift 2 ;;
    --engram)      ENGRAM="$2"; shift 2 ;;
    --overlay)    OVERLAY="$2"; shift 2 ;;
    --host)       HTTP_HOST="$2"; shift 2 ;;
    --port)       HTTP_PORT="$2"; shift 2 ;;
    --bin)        BIN_PATH="$2"; shift 2 ;;
    --transport)  TRANSPORT="$2"; shift 2 ;;
    --dry-run)    DRY_RUN=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    *)            echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

: "${RANK0_WEIGHTS:?RANK0_WEIGHTS must be set}"
: "${RANK1_WEIGHTS:?RANK1_WEIGHTS must be set}"
: "${TOKENIZER:?TOKENIZER must be set}"

COMMON_FLAGS="--world-size 2 --peers ${PEERS} --transport ${TRANSPORT} --tokenizer ${TOKENIZER}"
[[ -n "${VISION_SPKW}" ]] && COMMON_FLAGS+=" --vision-spkw ${VISION_SPKW}"
[[ -n "${ENGRAM}" ]] && COMMON_FLAGS+=" --engram ${ENGRAM}"
[[ -n "${OVERLAY}" ]] && COMMON_FLAGS+=" --overlay ${OVERLAY}"

# Propagate consistent SPARK_* runtime environment variables to both nodes
PROP_ENV=""
for var in SPARK_LOG_LEVEL SPARK_RADIX_CACHE_MB SPARK_ENGRAM_CACHE_MB SPARK_PREFILL_CHUNK \
           SPARK_EXPERT_TOPP SPARK_RDMA_FP32 SPARK_RDMA_DUAL_KB SPARK_DISABLE_DECODE_GRAPH \
           SPARK_DISABLE_RADIX_CACHE SPARK_OPTIMAL_STOP SPARK_COPY_DRAFTER SPARK_MAX_BATCH; do
  if [[ -n "${!var:-}" ]]; then
    PROP_ENV+="${var}=${!var} "
  fi
done

CMD_R1="${PROP_ENV}${BIN_PATH} serve --rank 1 --weights ${RANK1_WEIGHTS} ${COMMON_FLAGS}"
CMD_R0="${PROP_ENV}${BIN_PATH} serve --rank 0 --weights ${RANK0_WEIGHTS} ${COMMON_FLAGS} --host ${HTTP_HOST} --port ${HTTP_PORT}"

echo "[serve_2x_spark] Rank 1 (${RANK1_HOST}): ${CMD_R1}"
echo "[serve_2x_spark] Rank 0 (${RANK0_HOST}): ${CMD_R0}"
if [[ "${DRY_RUN}" -eq 1 ]]; then
  exit 0
fi

WORKER_PID=""
cleanup() {
  if [[ -n "${WORKER_PID}" ]] && kill -0 "${WORKER_PID}" 2>/dev/null; then
    kill -TERM "${WORKER_PID}" 2>/dev/null || true
    wait "${WORKER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

ssh -tt "${RANK1_HOST}" "${CMD_R1}" &
WORKER_PID=$!
sleep 1

if [[ "${RANK0_HOST}" == "local" ]]; then
  eval "${CMD_R0}"
else
  ssh -tt "${RANK0_HOST}" "${CMD_R0}"
fi
