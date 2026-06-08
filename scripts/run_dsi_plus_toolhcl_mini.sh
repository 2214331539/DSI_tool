#!/usr/bin/env bash
set -euo pipefail

PY="${PY:-python}"
GPU="${GPU:-0}"
SPLIT_PATH="${SPLIT_PATH:-tool_l2p_runs/splits/mini_seed42.json}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/tool_dsi_plus_toolhcl_mini}"
METRICS_PATH="${METRICS_PATH:-tool_dsi_plus_toolhcl_runs/metrics.json}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-5e-4}"
EPOCHS="${EPOCHS:-5}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda}"

mkdir -p "${OUTPUT_DIR}" "$(dirname "${METRICS_PATH}")"

COMMON_ARGS=(
  --mini_subset
  --split_path "${SPLIT_PATH}"
  --encoder_backend toolhcl
  --use_indexing_task
  --optimizer sam
  --replay
  --epochs "${EPOCHS}"
  --batch_size "${BATCH_SIZE}"
  --learning_rate "${LR}"
  --device "${DEVICE}"
  --seed "${SEED}"
  --output_dir "${OUTPUT_DIR}"
  --metrics_path "${METRICS_PATH}"
)

CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -m tool_dsi_plus.train \
  --stage base \
  "${COMMON_ARGS[@]}"

CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -m tool_dsi_plus.train \
  --stage task1 \
  --ckpt "${OUTPUT_DIR}/base.pt" \
  --replay_ratio 0.25 \
  "${COMMON_ARGS[@]}"

CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -m tool_dsi_plus.train \
  --stage task2 \
  --ckpt "${OUTPUT_DIR}/task1.pt" \
  --replay_ratio 0.25 \
  "${COMMON_ARGS[@]}"

CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -m tool_dsi_plus.train \
  --stage task3 \
  --ckpt "${OUTPUT_DIR}/task2.pt" \
  --replay_ratio 0.25 \
  "${COMMON_ARGS[@]}"

CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -m tool_dsi_plus.eval \
  --eval_all_checkpoints \
  --checkpoint_dir "${OUTPUT_DIR}" \
  --mini_subset \
  --split_path "${SPLIT_PATH}" \
  --encoder_backend toolhcl \
  --device "${DEVICE}" \
  --batch_size "${BATCH_SIZE}" \
  --seed "${SEED}" \
  --output_path "$(dirname "${METRICS_PATH}")/eval_all.json"
