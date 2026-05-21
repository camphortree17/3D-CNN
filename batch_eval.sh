#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="/home/hmq/zyq/CDAEncoder"
DATA_DIR="/home/hmq/zyq/Missing-data/fixed/folsom_test_data"
EVAL_YAML="${SCRIPT_DIR}/eval.yaml"
RUN_EVAL_SH="${SCRIPT_DIR}/run_eval.sh"

BATCH_TS="$(date +%Y%m%d_%H%M%S)"
MASTER_LOG="${SCRIPT_DIR}/batch_eval_missing_image_${BATCH_TS}.log"
PID_FILE="${SCRIPT_DIR}/batch_eval_missing_image_${BATCH_TS}.pid"

run_batch() {
  echo "[$(date '+%F %T')] 批量评估开始"
  echo "[$(date '+%F %T')] DATA_DIR=${DATA_DIR}"
  echo "[$(date '+%F %T')] EVAL_YAML=${EVAL_YAML}"
  echo "[$(date '+%F %T')] RUN_EVAL_SH=${RUN_EVAL_SH}"

  if [[ ! -d "${DATA_DIR}" ]]; then
    echo "[ERROR] 数据目录不存在: ${DATA_DIR}" >&2
    exit 1
  fi

  if [[ ! -f "${EVAL_YAML}" ]]; then
    echo "[ERROR] eval.yaml 不存在: ${EVAL_YAML}" >&2
    exit 1
  fi

  if [[ ! -f "${RUN_EVAL_SH}" ]]; then
    echo "[ERROR] run_eval.sh 不存在: ${RUN_EVAL_SH}" >&2
    exit 1
  fi

  mapfile -t CSV_FILES < <(find "${DATA_DIR}" -maxdepth 1 -type f -name "*.csv" | sort | grep "image")

  if [[ ${#CSV_FILES[@]} -eq 0 ]]; then
    echo "[ERROR] 未找到文件名包含 image 的 csv 文件" >&2
    exit 1
  fi

  echo "[$(date '+%F %T')] 共找到 ${#CSV_FILES[@]} 个待评估文件"

  for csv_path in "${CSV_FILES[@]}"; do
    file_name="$(basename "${csv_path}")"
    stem="${file_name%.csv}"
    result_dir="./results/folmos/${stem}"

    echo "=================================================="
    echo "[$(date '+%F %T')] 开始处理: ${file_name}"
    echo "[$(date '+%F %T')] result_dir=${result_dir}"
    echo "[$(date '+%F %T')] test_csv=${csv_path}"

    python <<PY
from pathlib import Path
import yaml

yaml_path = Path("${EVAL_YAML}")
with open(yaml_path, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

cfg.setdefault("paths", {})
cfg["paths"]["result_dir"] = "${result_dir}"
cfg["paths"]["log_dir"] = "${result_dir}"
cfg["paths"]["test_csv"] = "${csv_path}"

cfg.setdefault("data", {})
cfg["data"]["test_csv"] = "${csv_path}"

with open(yaml_path, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
PY

    echo "[$(date '+%F %T')] 已更新 eval.yaml"
    echo "[$(date '+%F %T')] 以前台顺序模式调用 run_eval.sh"

    FOREGROUND=1 bash "${RUN_EVAL_SH}"

    echo "[$(date '+%F %T')] 完成: ${file_name}"
  done

  echo "[$(date '+%F %T')] 全部评估完成"
}

if [[ "${1:-}" == "--worker" ]]; then
  run_batch
else
  nohup bash "$0" --worker > "${MASTER_LOG}" 2>&1 &
  BATCH_PID=$!
  echo "${BATCH_PID}" > "${PID_FILE}"
  echo "批量评估已在后台启动, PID=${BATCH_PID}"
  echo "总日志: ${MASTER_LOG}"
  echo "PID 文件: ${PID_FILE}"
fi