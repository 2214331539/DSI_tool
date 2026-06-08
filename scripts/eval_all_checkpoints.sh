#!/usr/bin/env bash
set -euo pipefail

PY="${PY:-python}"
GPU="${GPU:-0}"
SPLIT_PATH="${SPLIT_PATH:-tool_l2p_runs/splits/mini_seed42.json}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/tool_dsi_plus_toolhcl_mini}"
OUTPUT_PATH="${OUTPUT_PATH:-tool_dsi_plus_toolhcl_runs/eval_all.json}"
BATCH_SIZE="${BATCH_SIZE:-64}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda}"

CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -m tool_dsi_plus.eval \
  --eval_all_checkpoints \
  --checkpoint_dir "${CHECKPOINT_DIR}" \
  --mini_subset \
  --split_path "${SPLIT_PATH}" \
  --encoder_backend toolhcl \
  --device "${DEVICE}" \
  --batch_size "${BATCH_SIZE}" \
  --seed "${SEED}" \
  --output_path "${OUTPUT_PATH}"
