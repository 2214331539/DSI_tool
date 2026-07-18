#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-/opt/miniconda3/envs/fine_tuning/bin/python}"
GPU="${GPU:-4}"
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_ROOT="${RUN_ROOT:-/data/ptf/dsi_tool_runs}"
RUN_NAME="${RUN_NAME:-dsi_plus_tool_t5_er_full_${STAMP}}"
RUN_DIR="${RUN_DIR:-$RUN_ROOT/$RUN_NAME}"
LOG_DIR="$RUN_DIR/logs"
LAUNCH_FILE="${LAUNCH_FILE:-$RUN_DIR/config/launch.txt}"
BASE_MAX_EPOCHS="${BASE_MAX_EPOCHS:-5}"
INCREMENTAL_MAX_EPOCHS="${INCREMENTAL_MAX_EPOCHS:-10}"
MIN_EPOCHS="${MIN_EPOCHS:-1}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-2}"
CONVERGENCE_PATIENCE="${CONVERGENCE_PATIENCE:-0}"
LOSS_CONVERGENCE_DELTA="${LOSS_CONVERGENCE_DELTA:-0.0}"
RECALL_CONVERGENCE_DELTA="${RECALL_CONVERGENCE_DELTA:-0.0}"
mkdir -p "$LOG_DIR" "$RUN_DIR/config"
mkdir -p "$ROOT/runs"
if [[ "$RUN_DIR" != "$ROOT/runs/"* && ! -e "$ROOT/runs/$RUN_NAME" ]]; then
  ln -s "$RUN_DIR" "$ROOT/runs/$RUN_NAME"
fi

export CUDA_VISIBLE_DEVICES="$GPU"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1

COMMON=(
  --model_path "$ROOT/models/t5-base"
  --data_root "$ROOT/../data"
  --output_dir "$RUN_DIR"
  --split_path "$RUN_DIR/config/toolhcl_full_seed42.json"
  --mapping_path "$RUN_DIR/config/tool_mapping_seed42.json"
  --device cuda
  --optimizer sam
  --rho 0.15
  --lr 1e-3
  --effective_batch_size 32
  --micro_batch_size 32
  --indexing_to_retrieval_ratio 2.0
  --current_to_old_indexing_ratio 0.5
  --current_to_replay_retrieval_ratio 0.5
  --retrieval_max_length 128
  --indexing_max_length 512
  --validation_fraction 0.02
  --early_stopping_patience "$EARLY_STOPPING_PATIENCE"
  --convergence_patience "$CONVERGENCE_PATIENCE"
  --loss_convergence_delta "$LOSS_CONVERGENCE_DELTA"
  --recall_convergence_delta "$RECALL_CONVERGENCE_DELTA"
  --min_epochs "$MIN_EPOCHS"
  --eval_batch_size 32
  --save_optimizer_state
  --seed 42
)
if [[ "${NO_GRADIENT_CHECKPOINTING:-0}" == "1" ]]; then
  COMMON+=(--no_gradient_checkpointing)
fi

{
  echo "RUN_DIR=$RUN_DIR"
  echo "GPU=$GPU"
  echo "PY=$PY"
  echo "NO_GRADIENT_CHECKPOINTING=${NO_GRADIENT_CHECKPOINTING:-0}"
  echo "BASE_MAX_EPOCHS=$BASE_MAX_EPOCHS"
  echo "INCREMENTAL_MAX_EPOCHS=$INCREMENTAL_MAX_EPOCHS"
  echo "MIN_EPOCHS=$MIN_EPOCHS"
  echo "EARLY_STOPPING_PATIENCE=$EARLY_STOPPING_PATIENCE"
  echo "CONVERGENCE_PATIENCE=$CONVERGENCE_PATIENCE"
  echo "LOSS_CONVERGENCE_DELTA=$LOSS_CONVERGENCE_DELTA"
  echo "RECALL_CONVERGENCE_DELTA=$RECALL_CONVERGENCE_DELTA"
  printf 'COMMON='; printf ' %q' "${COMMON[@]}"; echo
} | tee "$LAUNCH_FILE"
"$PY" -c 'import platform, torch, transformers; print(f"python={platform.python_version()}"); print(f"torch={torch.__version__}"); print(f"torch_cuda={torch.version.cuda}"); print(f"transformers={transformers.__version__}"); print(f"cuda_available={torch.cuda.is_available()}"); print(f"bf16_supported={torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False}"); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()' \
  | tee -a "$LAUNCH_FILE"
sha256sum "$ROOT/models/t5-base/config.json" "$ROOT/models/t5-base/model.safetensors" \
  "$ROOT/models/t5-base/tokenizer.json" "$ROOT/models/t5-base/spiece.model" \
  | tee "$RUN_DIR/config/model_sha256.txt"

run_stage() {
  local stage="$1"
  local max_epochs="$2"
  shift 2
  if [[ -e "$RUN_DIR/checkpoints/${stage}.pt" && -f "$RUN_DIR/metrics/${stage}_summary.json" ]]; then
    echo "[skip] completed stage summary and checkpoint exist: $stage" | tee -a "$LOG_DIR/train.log"
    return
  fi
  local resume=()
  if [[ -e "$RUN_DIR/stages/$stage/last" ]]; then
    resume=(--resume_last)
  fi
  local cmd=("$PY" -u -m tool_dsi_t5_er.train --stage "$stage" --max_epochs "$max_epochs" "${resume[@]}" "${COMMON[@]}" "$@")
  printf '[command]'; printf ' %q' "${cmd[@]}"; echo | tee -a "$LOG_DIR/train.log"
  "${cmd[@]}" 2>&1 | tee -a "$LOG_DIR/train.log"
}

run_stage base "$BASE_MAX_EPOCHS"
run_stage task1 "$INCREMENTAL_MAX_EPOCHS" --previous_checkpoint "$RUN_DIR/checkpoints/base.pt"
run_stage task2 "$INCREMENTAL_MAX_EPOCHS" --previous_checkpoint "$RUN_DIR/checkpoints/task1.pt"
run_stage task3 "$INCREMENTAL_MAX_EPOCHS" --previous_checkpoint "$RUN_DIR/checkpoints/task2.pt"

EVAL_CMD=(
  "$PY" -u -m tool_dsi_t5_er.eval
  --run_dir "$RUN_DIR"
  --data_root "$ROOT/../data"
  --split_path "$RUN_DIR/config/toolhcl_full_seed42.json"
  --mapping_path "$RUN_DIR/config/tool_mapping_seed42.json"
  --eval_all_checkpoints
  --batch_size 32
  --device cuda
  --seed 42
)
printf '[command]'; printf ' %q' "${EVAL_CMD[@]}"; echo | tee -a "$LOG_DIR/eval.log"
"${EVAL_CMD[@]}" 2>&1 | tee -a "$LOG_DIR/eval.log"

"$PY" -m tool_dsi_t5_er.report --run_dir "$RUN_DIR"
"$PY" -m tool_dsi_t5_er.verify_run --run_dir "$RUN_DIR" | tee "$LOG_DIR/completion_audit.log"
"$PY" -m tool_dsi_t5_er.report --run_dir "$RUN_DIR"
echo "[done] RUN_DIR=$RUN_DIR"
