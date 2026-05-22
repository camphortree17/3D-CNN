#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "${LOG_DIR}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/run_eval_${TIMESTAMP}.log"
PID_FILE="${LOG_DIR}/run_eval_${TIMESTAMP}.pid"

if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
elif [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "${HOME}/anaconda3/etc/profile.d/conda.sh"
else
  echo "[ERROR] 未找到 conda.sh，无法激活环境" >&2
  exit 1
fi

# 这里按你的实际环境改
conda activate PVMMOE

echo "[$(date '+%F %T')] 启动评估..."
echo "[$(date '+%F %T')] 日志文件: ${LOG_FILE}"

# 这里按你的实际评估脚本名改
EVAL_CMD=(python -u "${SCRIPT_DIR}/eval_cdaencoder_filter_missing.py" --config "${SCRIPT_DIR}/sirta_eval.yaml")

if [[ "${FOREGROUND:-0}" == "1" ]]; then
  echo "[$(date '+%F %T')] 以前台模式运行"
  "${EVAL_CMD[@]}" 2>&1 | tee "${LOG_FILE}"
else
  nohup "${EVAL_CMD[@]}" > "${LOG_FILE}" 2>&1 &
  EVAL_PID=$!
  echo "${EVAL_PID}" > "${PID_FILE}"
  echo "[$(date '+%F %T')] 评估已在后台启动, PID=${EVAL_PID}"
  echo "[$(date '+%F %T')] PID 文件: ${PID_FILE}"
  echo "[$(date '+%F %T')] 查看日志: tail -f ${LOG_FILE}"
fi