#!/usr/bin/env bash
set -euo pipefail

# Standardized 3x DGX Spark TP=3 cluster launcher for spark-infer (OpenAI HTTP/SSE server).
# Launches worker rank 1 and rank 2 via SSH, and runs API rank 0 locally (or on RANK0_HOST).
# Note: Never modifies or kills unrelated user services.

usage() {
  cat <<'EOF'
Usage:
  RANK0_WEIGHTS=/path/to/rank0-tp3-ws3.spkw \
  RANK1_WEIGHTS=/path/to/rank1-tp3-ws3.spkw \
  RANK2_WEIGHTS=/path/to/rank2-tp3-ws3.spkw \
  TOKENIZER=/path/to/tokenizer.json \
  bash scripts/serve_3x_spark.sh \
    --rank1-host <host1> --rank2-host <host2> \
    --peers <ip0:p0,ip1:p1,ip2:p2> [options]

Options:
  --rank0-host <host>        SSH host or 'local' for rank 0 (default: local, or $RANK0_HOST)
  --rank1-host <host>        SSH host for rank 1 (required, or $RANK1_HOST)
  --rank2-host <host>        SSH host for rank 2 (required, or $RANK2_HOST)
  --peers <ip0:p0,ip1:p1,ip2:p2>
                             Bootstrap endpoints for ranks 0,1,2 (required, or $PEERS)
  --engram <l1,l14>          Optional comma-separated .spke Engram paths (same path on all ranks)
  --overlay <ablit.spko>     Optional .spko abliteration overlay path (same path on all ranks)
  --vision-spkw <vis.spkw>   Optional standalone vision.spkw path (same path on all ranks)
  --model-name <name>        Served OpenAI model ID (default: DeepSeek-V4.1-Flash-1214)
  --host <bind_ip>           HTTP bind host on rank 0 (default: 0.0.0.0)
  --port <port>              HTTP port on rank 0 (default: 8888)
  --bin <path>               Path to spark-infer binary (default: ~/spark-lang/engine/build/spark-infer)
  --transport <mode>         auto|rdma|tcp (default: auto)
  --dry-run                  Print resolved commands without executing
  -h, --help                 Show this help
EOF
}

RANK0_HOST="${RANK0_HOST:-local}"
RANK1_HOST="${RANK1_HOST:-}"
RANK2_HOST="${RANK2_HOST:-}"
PEERS="${PEERS:-}"
ENGRAM="${ENGRAM:-}"
OVERLAY="${OVERLAY:-}"
VISION_SPKW="${VISION_SPKW:-}"
MODEL_NAME="${MODEL_NAME:-DeepSeek-V4.1-Flash-1214}"
HTTP_HOST="${HTTP_HOST:-0.0.0.0}"
HTTP_PORT="${HTTP_PORT:-8888}"
BIN_PATH="${BIN_PATH:-}"
TRANSPORT="${TRANSPORT:-auto}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rank0-host)  RANK0_HOST="$2"; shift 2 ;;
    --rank1-host)  RANK1_HOST="$2"; shift 2 ;;
    --rank2-host)  RANK2_HOST="$2"; shift 2 ;;
    --peers)       PEERS="$2"; shift 2 ;;
    --engram)      ENGRAM="$2"; shift 2 ;;
    --overlay)     OVERLAY="$2"; shift 2 ;;
    --vision-spkw) VISION_SPKW="$2"; shift 2 ;;
    --model-name)  MODEL_NAME="$2"; shift 2 ;;
    --host)        HTTP_HOST="$2"; shift 2 ;;
    --port)        HTTP_PORT="$2"; shift 2 ;;
    --bin)         BIN_PATH="$2"; shift 2 ;;
    --transport)   TRANSPORT="$2"; shift 2 ;;
    --dry-run)     DRY_RUN=1; shift ;;
    -h|--help)     usage; exit 0 ;;
    *)             echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

: "${RANK0_WEIGHTS:?RANK0_WEIGHTS must be set}"
: "${RANK1_WEIGHTS:?RANK1_WEIGHTS must be set}"
: "${RANK2_WEIGHTS:?RANK2_WEIGHTS must be set}"
: "${TOKENIZER:?TOKENIZER must be set}"
: "${RANK1_HOST:?--rank1-host (or RANK1_HOST) must be set}"
: "${RANK2_HOST:?--rank2-host (or RANK2_HOST) must be set}"
: "${PEERS:?--peers (or PEERS) must be set (e.g. 10.200.0.1:29500,10.200.0.2:29500,10.200.0.3:29500)}"

COMMON_ARGS=(--world-size 3 --peers "${PEERS}" --transport "${TRANSPORT}" --tokenizer "${TOKENIZER}")
[[ -n "${ENGRAM}" ]] && COMMON_ARGS+=(--engram "${ENGRAM}")
[[ -n "${OVERLAY}" ]] && COMMON_ARGS+=(--overlay "${OVERLAY}")
[[ -n "${VISION_SPKW}" ]] && COMMON_ARGS+=(--vision-spkw "${VISION_SPKW}")

# Propagate all SPARK_* runtime variables consistently (excluding SPARK_API_KEY from worker ranks)
WORKER_ENV=()
for var in "${!SPARK_@}"; do
  [[ "${var}" == "SPARK_API_KEY" ]] && continue
  if [[ -n "${!var:-}" ]]; then
    WORKER_ENV+=("${var}=${!var}")
  fi
done
RANK0_ENV=("${WORKER_ENV[@]}")
RANK0_LOG_ENV=("${WORKER_ENV[@]}")
if [[ -n "${SPARK_API_KEY:-}" ]]; then
  RANK0_ENV+=("SPARK_API_KEY=${SPARK_API_KEY}")
  RANK0_LOG_ENV+=("SPARK_API_KEY=<REDACTED>")
fi

build_ssh_cmd() {
  local -n env_ref=$1
  local bin_arg="$2"
  shift 2
  local cmd=""
  local kv esc
  for kv in "${env_ref[@]}"; do
    printf -v esc '%q' "${kv}"
    cmd+="${esc} "
  done
  if [[ -z "${bin_arg}" ]]; then
    cmd+="\"\$HOME/spark-lang/engine/build/spark-infer\""
  else
    printf -v esc '%q' "${bin_arg}"
    cmd+="${esc}"
  fi
  local a
  for a in "$@"; do
    printf -v esc '%q' "${a}"
    cmd+=" ${esc}"
  done
  printf '%s' "${cmd}"
}

ARGS_R2=(serve --rank 2 --weights "${RANK2_WEIGHTS}" "${COMMON_ARGS[@]}")
ARGS_R1=(serve --rank 1 --weights "${RANK1_WEIGHTS}" "${COMMON_ARGS[@]}")
ARGS_R0=(serve --rank 0 --weights "${RANK0_WEIGHTS}" "${COMMON_ARGS[@]}" --model-name "${MODEL_NAME}" --host "${HTTP_HOST}" --port "${HTTP_PORT}")

CMD_R2="$(build_ssh_cmd WORKER_ENV "${BIN_PATH}" "${ARGS_R2[@]}")"
CMD_R1="$(build_ssh_cmd WORKER_ENV "${BIN_PATH}" "${ARGS_R1[@]}")"
LOG_R0="$(build_ssh_cmd RANK0_LOG_ENV "${BIN_PATH}" "${ARGS_R0[@]}")"

echo "[serve_3x_spark] Rank 2 (${RANK2_HOST}): ${CMD_R2}"
echo "[serve_3x_spark] Rank 1 (${RANK1_HOST}): ${CMD_R1}"
echo "[serve_3x_spark] Rank 0 (${RANK0_HOST}): ${LOG_R0}"
if [[ "${DRY_RUN}" -eq 1 ]]; then
  exit 0
fi

WORKER_PIDS=()
cleanup() {
  for pid in "${WORKER_PIDS[@]:-}"; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
  for pid in "${WORKER_PIDS[@]:-}"; do
    if [[ -n "${pid}" ]]; then
      wait "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT INT TERM

ssh -n -tt "${RANK2_HOST}" "${CMD_R2}" &
WORKER_PIDS+=($!)
ssh -n -tt "${RANK1_HOST}" "${CMD_R1}" &
WORKER_PIDS+=($!)
sleep 1

if [[ "${RANK0_HOST}" == "local" ]]; then
  LOCAL_BIN="${BIN_PATH:-${HOME}/spark-lang/engine/build/spark-infer}"
  env "${RANK0_ENV[@]}" "${LOCAL_BIN}" "${ARGS_R0[@]}"
else
  CMD_R0="$(build_ssh_cmd RANK0_ENV "${BIN_PATH}" "${ARGS_R0[@]}")"
  ssh -tt "${RANK0_HOST}" "${CMD_R0}"
fi
