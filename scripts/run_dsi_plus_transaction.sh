#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_PATH="${ROOT_DIR}/scripts/run_dsi_plus_transaction.sh"

if [[ "${1:-}" != "--foreground" && "${RUN_FOREGROUND:-0}" != "1" ]]; then
  TMUX_SESSION="${TMUX_SESSION:-dsi_plus_transaction}"
  if tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
    echo "[error] tmux session already exists: ${TMUX_SESSION}" >&2
    exit 1
  fi
  printf -v TMUX_COMMAND 'cd %q && env RUN_FOREGROUND=1' "${ROOT_DIR}"
  for variable in PY RUN_ROOT RUN_NAME RUN_DIR EMBEDDING_CACHE_DIR DATA_ROOT ENCODER_MODEL \
    TOOLHCL_QUERY_PROJ_CKPT REPLAY_SAMPLES_PER_TOOL ALPHA_REPLAY SEED GPU DEVICE; do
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
export DSI_NUM_INCREMENTAL_TASKS=4
export DSI_PREFER_SOURCE_TOOL_ID=1

PY="${PY:-/opt/miniconda3/envs/llama-factory/bin/python}"
TIMESTAMP="${TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
SEED="${SEED:-42}"
RUN_ROOT="${RUN_ROOT:-/data/ptf/dsi/runs}"
RUN_NAME="${RUN_NAME:-transaction_v9_norm_replay5_alpha2_seed${SEED}_${TIMESTAMP}}"
RUN_DIR="${RUN_DIR:-${RUN_ROOT}/${RUN_NAME}}"
CHECKPOINT_DIR="${RUN_DIR}/checkpoints"
LOG_DIR="${RUN_DIR}/logs"
METRICS_DIR="${RUN_DIR}/metrics"
CONFIG_DIR="${RUN_DIR}/config"
EMBEDDING_CACHE_DIR="${EMBEDDING_CACHE_DIR:-/data/ptf/dsi/cache/transaction_v9_replay5_canonical_qproj_seed${SEED}_maxlen512}"
SPLIT_PATH="${CONFIG_DIR}/transaction_full_seed${SEED}.json"
MAPPING_PATH="${CONFIG_DIR}/tool_mapping_seed${SEED}.json"

DATA_ROOT="${DATA_ROOT:-/data/ptf/Toolret/Transaction}"
ENCODER_MODEL="${ENCODER_MODEL:-../ToolHCHL/models_hf/Meta-Llama-3-8B}"
TOOLHCL_QUERY_PROJ_CKPT="${TOOLHCL_QUERY_PROJ_CKPT:-../ToolHCHL/checkpoints/base/ih_prompt_dsi_cls_epoch_4_20260521_223848.pt}"
MIN_EPOCHS=10
MAX_EPOCHS=20
LOSS_PATIENCE=2
LOSS_MIN_DELTA=0.05
BATCH_SIZE=128
LR=1e-3
RHO=0.05
WEIGHT_DECAY=0.01
REPLAY_RATIO=0.25
REPLAY_SAMPLES_PER_TOOL="${REPLAY_SAMPLES_PER_TOOL:-5}"
ALPHA_REPLAY="${ALPHA_REPLAY:-2.0}"
GPU="${GPU:-auto}"
DEVICE="${DEVICE:-cuda}"
MAIN_LOG="${LOG_DIR}/train.log"
EVAL_LOG="${LOG_DIR}/eval.log"
METRICS_PATH="${METRICS_DIR}/metrics.json"
EVAL_JSON="${METRICS_DIR}/eval_matrix.json"
STAGES=(base task1 task2 task3 task4)

select_gpu() {
  if [[ "${GPU}" != "auto" ]]; then
    echo "${GPU}"
    return
  fi
  nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits \
    | awk -F, '{gsub(/ /,"",$1); gsub(/ /,"",$2); gsub(/ /,"",$3); print $1, $2, $3}' \
    | sort -k2,2nr -k3,3n | awk 'NR==1 {print $1}'
}

GPU="$(select_gpu)"
[[ ! -e "${RUN_DIR}" ]] || { echo "[error] refusing to overwrite ${RUN_DIR}" >&2; exit 1; }
mkdir -p "${CHECKPOINT_DIR}" "${LOG_DIR}" "${METRICS_DIR}" "${CONFIG_DIR}" "${EMBEDDING_CACHE_DIR}"
exec > >(tee -a "${MAIN_LOG}") 2>&1

echo "[run] command=bash ${SCRIPT_PATH} --foreground"
echo "[run] start_time=$(date -Is)"
echo "[run] protocol=V9_normalized_canonical_qproj_replay5_alpha2"
echo "[run] dataset=Transaction stages=${STAGES[*]}"
echo "[run] run_dir=${RUN_DIR} gpu=${GPU}"
echo "[run] early_stop=min_epochs=${MIN_EPOCHS} max_epochs=${MAX_EPOCHS} patience=${LOSS_PATIENCE} relative_loss_delta=${LOSS_MIN_DELTA}"
echo "[run] final_epoch_checkpoint; test eval is not used for selection"

for required in "${PY}" "${TOOLHCL_QUERY_PROJ_CKPT}"; do
  [[ -e "${required}" ]] || { echo "[error] missing required path: ${required}" >&2; exit 1; }
done
[[ -d "${DATA_ROOT}" ]] || { echo "[error] missing data root: ${DATA_ROOT}" >&2; exit 1; }
[[ -d "${ENCODER_MODEL}" ]] || { echo "[error] missing ToolHCL encoder: ${ENCODER_MODEL}" >&2; exit 1; }

CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 "${PY}" -m tool_dsi_plus.toolhcl_mapping \
  --data_root "${DATA_ROOT}" --split_path "${SPLIT_PATH}" --mapping_path "${MAPPING_PATH}" --seed "${SEED}"

cat > "${CONFIG_DIR}/run_args.env" <<EOF
PROTOCOL=V9_normalized_canonical_qproj_replay5_alpha2
DATASET=Transaction
DSI_NUM_INCREMENTAL_TASKS=4
DSI_PREFER_SOURCE_TOOL_ID=1
PY=${PY}
GPU=${GPU}
RUN_DIR=${RUN_DIR}
DATA_ROOT=${DATA_ROOT}
ENCODER_MODEL=${ENCODER_MODEL}
TOOLHCL_QUERY_PROJ_CKPT=${TOOLHCL_QUERY_PROJ_CKPT}
MIN_EPOCHS=${MIN_EPOCHS}
MAX_EPOCHS=${MAX_EPOCHS}
LOSS_PATIENCE=${LOSS_PATIENCE}
LOSS_MIN_DELTA=${LOSS_MIN_DELTA}
BATCH_SIZE=${BATCH_SIZE}
LR=${LR}
RHO=${RHO}
WEIGHT_DECAY=${WEIGHT_DECAY}
REPLAY_RATIO=${REPLAY_RATIO}
REPLAY_SAMPLES_PER_TOOL=${REPLAY_SAMPLES_PER_TOOL}
ALPHA_REPLAY=${ALPHA_REPLAY}
REPLAY_MIX_MODE=full_per_tool_pool
NORMALIZE_EMBEDDINGS=1
FILTER_EVAL_TRAIN_OVERLAP=1
INDEXING_SCOPE=current
SEED=${SEED}
EOF

COMMON_ARGS=(
  --full_data --split_path "${SPLIT_PATH}" --mapping_path "${MAPPING_PATH}" --data_root "${DATA_ROOT}"
  --encoder_backend toolhcl --encoder_model "${ENCODER_MODEL}"
  --toolhcl_query_proj_ckpt "${TOOLHCL_QUERY_PROJ_CKPT}" --encoder_max_length 512
  --normalize_embeddings --filter_eval_train_overlap
  --use_indexing_task --optimizer sam --replay --replay_ratio "${REPLAY_RATIO}"
  --replay_resample_each_epoch --use_full_replay_pool --replay_samples_per_tool "${REPLAY_SAMPLES_PER_TOOL}"
  --base_replay_samples_per_tool "${REPLAY_SAMPLES_PER_TOOL}" --incremental_replay_samples_per_tool "${REPLAY_SAMPLES_PER_TOOL}"
  --balance_replay_tasks --alpha_replay "${ALPHA_REPLAY}" --reinitialize_new_tool_rows
  --epochs "${MAX_EPOCHS}" --min_epochs "${MIN_EPOCHS}" --max_epochs "${MAX_EPOCHS}"
  --early_stop_after_min_epochs --loss_patience "${LOSS_PATIENCE}" --loss_min_delta "${LOSS_MIN_DELTA}"
  --batch_size "${BATCH_SIZE}" --learning_rate "${LR}" --rho "${RHO}" --weight_decay "${WEIGHT_DECAY}"
  --cache_encoder_embeddings --embedding_cache_dir "${EMBEDDING_CACHE_DIR}"
  --device "${DEVICE}" --seed "${SEED}" --output_dir "${CHECKPOINT_DIR}" --metrics_path "${METRICS_PATH}"
)

run_python() {
  printf '[cmd] DSI_NUM_INCREMENTAL_TASKS=4 DSI_PREFER_SOURCE_TOOL_ID=1 CUDA_VISIBLE_DEVICES=%q PYTHONUNBUFFERED=1 %q' "${GPU}" "${PY}"
  printf ' %q' "$@"
  printf '\n'
  CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 "${PY}" "$@"
}

check_checkpoint() {
  local stage="$1" path="${CHECKPOINT_DIR}/$1.pt"
  [[ -s "${path}" ]] || { echo "[error] missing checkpoint: ${path}" >&2; exit 1; }
  "${PY}" - "${path}" "${stage}" "${MAPPING_PATH}" <<'PY'
import json, sys, torch
path, stage, mapping_path = sys.argv[1:]
payload = torch.load(path, map_location="cpu", weights_only=False)
mapping = json.load(open(mapping_path, encoding="utf-8"))
weight = payload["model_state"]["classifier.weight"]
assert tuple(weight.shape) == (int(mapping["num_total_tools"]), 384), tuple(weight.shape)
assert payload["config"]["stage"] == stage
assert int(payload.get("epochs_completed", 0)) >= 10
print(f"[check] {stage}: classifier={tuple(weight.shape)} epochs={payload.get('epochs_completed')}")
PY
}

START_SECONDS="$(date +%s)"
previous=""
for stage in "${STAGES[@]}"; do
  if [[ "${stage}" == "base" ]]; then
    run_python -m tool_dsi_plus.train --stage base "${COMMON_ARGS[@]}"
  else
    run_python -m tool_dsi_plus.train --stage "${stage}" --ckpt "${CHECKPOINT_DIR}/${previous}.pt" "${COMMON_ARGS[@]}"
  fi
  check_checkpoint "${stage}"
  previous="${stage}"
done

{
  echo "[eval] start_time=$(date -Is)"
  run_python -m tool_dsi_plus.eval --eval_all_checkpoints --checkpoint_dir "${CHECKPOINT_DIR}" \
    --full_data --split_path "${SPLIT_PATH}" --mapping_path "${MAPPING_PATH}" --data_root "${DATA_ROOT}" \
    --encoder_backend toolhcl --toolhcl_query_proj_ckpt "${TOOLHCL_QUERY_PROJ_CKPT}" --encoder_max_length 512 \
    --filter_eval_train_overlap \
    --embedding_cache_dir "${EMBEDDING_CACHE_DIR}" --device "${DEVICE}" --batch_size "${BATCH_SIZE}" \
    --seed "${SEED}" --output_path "${EVAL_JSON}"
  echo "[eval] end_time=$(date -Is)"
} 2>&1 | tee -a "${EVAL_LOG}"

"${PY}" scripts/print_eval_matrix.py "${EVAL_JSON}"
echo "[run] end_time=$(date -Is) total_seconds=$(($(date +%s) - START_SECONDS))"
echo "[run] checkpoints=${CHECKPOINT_DIR}"
echo "[run] eval_matrix_csv=${METRICS_DIR}/eval_matrix.csv"
echo "[run] eval_matrix_json=${METRICS_DIR}/eval_matrix.json"
