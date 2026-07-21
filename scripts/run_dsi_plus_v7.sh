#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_PATH="${ROOT_DIR}/scripts/run_dsi_plus_v7.sh"

if [[ "${1:-}" != "--foreground" && "${RUN_FOREGROUND:-0}" != "1" ]]; then
  TMUX_SESSION="${TMUX_SESSION:-dsi_plus_v7}"
  if tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
    echo "[error] tmux session already exists: ${TMUX_SESSION}" >&2
    exit 1
  fi
  printf -v TMUX_COMMAND 'cd %q && env RUN_FOREGROUND=1' "${ROOT_DIR}"
  for variable in PY RUN_ROOT RUN_NAME RUN_DIR EMBEDDING_CACHE_DIR DATA_ROOT ENCODER_MODEL \
    TOOLHCL_QUERY_PROJ_CKPT BASE_CHECKPOINT_SOURCE GPU DEVICE; do
    if [[ -v "${variable}" ]]; then
      printf -v quoted_value '%q' "${!variable}"
      TMUX_COMMAND+=" ${variable}=${quoted_value}"
    fi
  done
  printf -v quoted_script '%q' "${SCRIPT_PATH}"
  TMUX_COMMAND+=" bash ${quoted_script} --foreground"
  tmux new-session -d -s "${TMUX_SESSION}" "${TMUX_COMMAND}"
  echo "[tmux] started session=${TMUX_SESSION}"
  echo "[tmux] attach: tmux attach -t ${TMUX_SESSION}"
  exit 0
fi

cd "${ROOT_DIR}"

PY="${PY:-/opt/miniconda3/envs/llama-factory/bin/python}"
TIMESTAMP="${TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-/data/ptf/dsi/runs}"
RUN_NAME="${RUN_NAME:-dsi_plus_v7_alpha3_30ep_${TIMESTAMP}}"
RUN_DIR="${RUN_DIR:-${RUN_ROOT}/${RUN_NAME}}"
CHECKPOINT_DIR="${RUN_DIR}/checkpoints"
LOG_DIR="${RUN_DIR}/logs"
METRICS_DIR="${RUN_DIR}/metrics"
CONFIG_DIR="${RUN_DIR}/config"
EMBEDDING_CACHE_DIR="${EMBEDDING_CACHE_DIR:-/data/ptf/dsi/cache/toolhcl_embeddings_seed42_maxlen512}"
SPLIT_PATH="${CONFIG_DIR}/toolhcl_full_seed42.json"
MAPPING_PATH="${CONFIG_DIR}/tool_mapping_seed42.json"

DATA_ROOT="${DATA_ROOT:-../data}"
ENCODER_MODEL="${ENCODER_MODEL:-../ToolHCHL/models_hf/Meta-Llama-3-8B}"
TOOLHCL_QUERY_PROJ_CKPT="${TOOLHCL_QUERY_PROJ_CKPT:-../ToolHCHL/checkpoints/base/ih_prompt_dsi_cls_epoch_0_20260601_012357.pt}"
BASE_CHECKPOINT_SOURCE="${BASE_CHECKPOINT_SOURCE:-}"
EPOCHS=30
BATCH_SIZE=64
LR=5e-4
RHO=0.05
WEIGHT_DECAY=0.01
REPLAY_RATIO=0.25
ALPHA_REPLAY=3.0
SEED=42
GPU="${GPU:-auto}"
DEVICE="${DEVICE:-cuda}"
MAIN_LOG="${LOG_DIR}/train.log"
EVAL_LOG="${LOG_DIR}/eval.log"
METRICS_PATH="${METRICS_DIR}/metrics.json"
EVAL_JSON="${METRICS_DIR}/eval_matrix.json"

select_gpu() {
  if [[ "${GPU}" != "auto" ]]; then
    echo "${GPU}"
    return
  fi
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
    | awk -F, '{gsub(/ /,"",$1); gsub(/ /,"",$2); gsub(/ /,"",$3); print $1, $2, $3}' \
    | sort -k2,2n -k3,3n | awk 'NR==1 {print $1}'
}

GPU="$(select_gpu)"
mkdir -p "${CHECKPOINT_DIR}" "${LOG_DIR}" "${METRICS_DIR}" "${CONFIG_DIR}" "${EMBEDDING_CACHE_DIR}"
exec > >(tee -a "${MAIN_LOG}") 2>&1

echo "[run] command=bash ${SCRIPT_PATH} --foreground"
echo "[run] start_time=$(date -Is)"
echo "[run] protocol=V7_linear_resampled_balanced_alpha3"
echo "[run] run_dir=${RUN_DIR} gpu=${GPU}"
echo "[run] base_checkpoint_source=${BASE_CHECKPOINT_SOURCE:-scratch}"
echo "[run] epochs=30 final_epoch_checkpoint; test eval is not used for selection"

for required in "${PY}" "${TOOLHCL_QUERY_PROJ_CKPT}"; do
  [[ -e "${required}" ]] || { echo "[error] missing required path: ${required}" >&2; exit 1; }
done
[[ -d "${DATA_ROOT}" ]] || { echo "[error] missing data root: ${DATA_ROOT}" >&2; exit 1; }
[[ -d "${ENCODER_MODEL}" ]] || { echo "[error] missing ToolHCL encoder: ${ENCODER_MODEL}" >&2; exit 1; }

CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 "${PY}" -m tool_dsi_plus.toolhcl_mapping \
  --data_root "${DATA_ROOT}" --split_path "${SPLIT_PATH}" --mapping_path "${MAPPING_PATH}" --seed "${SEED}"

cat > "${CONFIG_DIR}/run_args.env" <<EOF
PROTOCOL=V7_linear_resampled_balanced_alpha3
PY=${PY}
GPU=${GPU}
RUN_DIR=${RUN_DIR}
DATA_ROOT=${DATA_ROOT}
ENCODER_MODEL=${ENCODER_MODEL}
TOOLHCL_QUERY_PROJ_CKPT=${TOOLHCL_QUERY_PROJ_CKPT}
BASE_CHECKPOINT_SOURCE=${BASE_CHECKPOINT_SOURCE}
EPOCHS=${EPOCHS}
BATCH_SIZE=${BATCH_SIZE}
LR=${LR}
RHO=${RHO}
WEIGHT_DECAY=${WEIGHT_DECAY}
REPLAY_RATIO=${REPLAY_RATIO}
REPLAY_SAMPLES_PER_TOOL=1
ALPHA_REPLAY=${ALPHA_REPLAY}
REPLAY_MIX_MODE=balanced_tasks
INDEXING_SCOPE=current
SEED=${SEED}
EOF

COMMON_ARGS=(
  --full_data --split_path "${SPLIT_PATH}" --mapping_path "${MAPPING_PATH}" --data_root "${DATA_ROOT}"
  --encoder_backend toolhcl --encoder_model "${ENCODER_MODEL}"
  --toolhcl_query_proj_ckpt "${TOOLHCL_QUERY_PROJ_CKPT}" --encoder_max_length 512
  --use_indexing_task --optimizer sam --replay --replay_ratio "${REPLAY_RATIO}"
  --replay_resample_each_epoch --replay_samples_per_tool 1
  --base_replay_samples_per_tool 1 --incremental_replay_samples_per_tool 1
  --balance_replay_tasks --alpha_replay "${ALPHA_REPLAY}" --reinitialize_new_tool_rows
  --epochs "${EPOCHS}" --batch_size "${BATCH_SIZE}" --learning_rate "${LR}"
  --rho "${RHO}" --weight_decay "${WEIGHT_DECAY}"
  --cache_encoder_embeddings --embedding_cache_dir "${EMBEDDING_CACHE_DIR}"
  --device "${DEVICE}" --seed "${SEED}" --output_dir "${CHECKPOINT_DIR}" --metrics_path "${METRICS_PATH}"
)

run_python() {
  printf '[cmd] CUDA_VISIBLE_DEVICES=%q PYTHONUNBUFFERED=1 %q' "${GPU}" "${PY}"
  printf ' %q' "$@"
  printf '\n'
  CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 "${PY}" "$@"
}

check_checkpoint() {
  local stage="$1" path="${CHECKPOINT_DIR}/$1.pt"
  [[ -s "${path}" ]] || { echo "[error] missing checkpoint: ${path}" >&2; exit 1; }
  "${PY}" - "${path}" "${stage}" <<'PY'
import sys, torch
path, stage = sys.argv[1:]
payload = torch.load(path, map_location="cpu", weights_only=False)
weight = payload["model_state"]["classifier.weight"]
assert tuple(weight.shape) == (13035, 384), tuple(weight.shape)
assert payload["config"]["stage"] == stage
assert int(payload.get("epochs_completed", 30)) == 30
print(f"[check] {stage}: classifier={tuple(weight.shape)} epochs=30")
PY
}

START_SECONDS="$(date +%s)"
if [[ -n "${BASE_CHECKPOINT_SOURCE}" ]]; then
  [[ -s "${BASE_CHECKPOINT_SOURCE}" ]] || { echo "[error] missing base source" >&2; exit 1; }
  cp --reflink=auto "${BASE_CHECKPOINT_SOURCE}" "${CHECKPOINT_DIR}/base.pt"
else
  run_python -m tool_dsi_plus.train --stage base "${COMMON_ARGS[@]}"
fi
check_checkpoint base

for stage in task1 task2 task3; do
  case "${stage}" in task1) previous=base ;; task2) previous=task1 ;; task3) previous=task2 ;; esac
  run_python -m tool_dsi_plus.train --stage "${stage}" --ckpt "${CHECKPOINT_DIR}/${previous}.pt" "${COMMON_ARGS[@]}"
  check_checkpoint "${stage}"
done

{
  echo "[eval] start_time=$(date -Is)"
  run_python -m tool_dsi_plus.eval --eval_all_checkpoints --checkpoint_dir "${CHECKPOINT_DIR}" \
    --full_data --split_path "${SPLIT_PATH}" --mapping_path "${MAPPING_PATH}" --data_root "${DATA_ROOT}" \
    --encoder_backend toolhcl --toolhcl_query_proj_ckpt "${TOOLHCL_QUERY_PROJ_CKPT}" --encoder_max_length 512 \
    --embedding_cache_dir "${EMBEDDING_CACHE_DIR}" --device "${DEVICE}" --batch_size "${BATCH_SIZE}" \
    --seed "${SEED}" --output_path "${EVAL_JSON}"
  echo "[eval] end_time=$(date -Is)"
} 2>&1 | tee -a "${EVAL_LOG}"

"${PY}" scripts/print_eval_matrix.py "${EVAL_JSON}"
echo "[run] end_time=$(date -Is) total_seconds=$(($(date +%s) - START_SECONDS))"
echo "[run] checkpoints=${CHECKPOINT_DIR}"
echo "[run] eval_matrix_csv=${METRICS_DIR}/eval_matrix.csv"
echo "[run] eval_matrix_json=${METRICS_DIR}/eval_matrix.json"
