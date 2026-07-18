# DSI++-Tool Migration Baseline

> The new full-Transformer baseline is documented in
> [`tool_dsi_t5_er/README.md`](tool_dsi_t5_er/README.md). It is named
> **DSI++-Tool-T5-ER** and preserves the older Linear implementation below as
> **DSI++-Tool-Linear**.

This repository contains the source code needed to reproduce the current
DSI-style tool retrieval migration baseline for ToolHCL continual tool
retrieval. It intentionally does not include ToolHCL data, local Llama /
SentenceTransformer weights, training checkpoints, split artifacts, metrics, or
logs.

## What Is Implemented

The current formal baseline is **DSI++-Tool-T5-ER**:

- complete trainable official T5-Base encoder-decoder Transformer memory;
- unified `tool metadata -> atomic tool token` indexing and
  `real query -> atomic tool token` retrieval;
- 13,035 stable one-token global tool IDs with stage-visible masking;
- task-aware indexing/retrieval and current/old sampling;
- full-model SAM with Adafactor;
- deterministic episodic replay of real old training queries.

It is a supervised Tool Retrieval adaptation and does **not** implement DSI++
generative memory, pseudo-query generation, or a query generator. The retained
`tool_dsi_plus` implementation is the legacy **DSI++-Tool-Linear** baseline.

## Source Scope

The reproducible current source boundary is:

- `tool_dsi_t5_er/`
  - `data.py`: exact ToolHCL IDs, retrieval/indexing construction, real-query ER
  - `atomic.py`: stable one-token tool IDs and tied-row checks
  - `sampler.py`: task-aware effective SAM batches
  - `model.py`: complete trainable T5 encoder-decoder and visible atomic CE
  - `sam.py`: same-super-batch full-model SAM
  - `train.py`: sequential inheritance, convergence selection, diagnostics
  - `eval.py`: triangular global retrieval and indexing/continual evaluation
  - `checkpoint.py`: complete snapshots, exact inheritance and artifact verification
  - `verify_run.py`: final formal-run completion audit
  - `report.py`: five required experiment reports
- `scripts/run_dsi_t5_er_full.sh`: formal `base -> task1 -> task2 -> task3` pipeline
- `scripts/download_t5_base.py`: pinned official T5-Base downloader and hash check
- `tool_dsi_plus/toolhcl_mapping.py` and `tool_l2p/data.py`: reused only for
  immutable ToolHCL ID mapping and raw JSON parsing.

The legacy Linear source boundary is:

- `tool_dsi_plus/`
  - `data.py`: retrieval/indexing sample construction, metadata parsing, split reuse
  - `encoders.py`: `--encoder_backend toolhcl` and debug encoder backends
  - `model.py`: frozen encoder + classifier, visible CE, checkpoint save/load
  - `train.py`: base -> task1 -> task2 -> task3 training, SAM, replay, diagnostics
  - `eval.py`: global/local retrieval eval, indexing eval, all-checkpoint tables
  - `metrics.py`: metric wrapper
  - `replay.py`: old retrieval/indexing replay pool and mix logic
  - `sam.py`: Sharpness-Aware Minimization optimizer
  - `utils.py`: stage ordering, device, JSON and metrics helpers
- `tool_l2p/`
  - reused by `tool_dsi_plus` for ToolHCL-compatible data loading, sampled split
    creation/reuse, metrics, and encoder helper classes
- `scripts/`
  - reproducible train/eval shell commands for the current mini-split experiment

Generated data links, model weights, checkpoints, run outputs, and metrics are
ignored and must be supplied or regenerated locally.

## Expected Data Layout

Place ToolHCL data under `data/` with the same layout used by the original
ToolHCL project:

```text
data/train/raw/retrieval_train.json
data/train/raw/retrieval_eval.json
data/train/raw/train_tools_with_id.json
data/task1/raw/retrieval_train.json
data/task1/raw/retrieval_eval.json
data/task1/raw/task1_tools_with_id.json
data/task2/raw/retrieval_train.json
data/task2/raw/retrieval_eval.json
data/task2/raw/task2_tools_with_id.json
data/task3/raw/retrieval_train.json
data/task3/raw/retrieval_eval.json
data/task3/raw/task3_tools_with_id.json
```

The loader also supports the fallback paths already implemented in
`tool_l2p.data`, including `data/base/raw/*` and task cluster metadata paths.

## Legacy Linear Encoder Setup

Formal DSI++-Tool results should use:

```bash
--encoder_backend toolhcl
```

This backend mirrors the ToolHCL query representation path:

```text
Llama token embeddings -> LayerNorm -> attention-mask mean pooling -> query_proj -> 384-d query vector
```

The encoder and `query_proj` are frozen. If you have a ToolHCL checkpoint
containing `query_proj_state_dict`, pass it with:

```bash
--toolhcl_query_proj_ckpt /path/to/toolhcl_checkpoint.pt
```

If no checkpoint is supplied, the code uses the same ToolHCL query-projection
architecture with locally initialized frozen parameters and saves that frozen
state inside each DSI checkpoint for reproducible evaluation. The hashing
backend is debug-only and should not be used as a formal result.

`encoder_model=auto` resolves `ToolHCHL/config.py:LLAMA_PATH` when this
repository is placed next to the original ToolHCL checkout. Otherwise it falls
back to:

```text
ToolHCHL/models_hf/Meta-Llama-3-8B
```

You can override the model path explicitly:

```bash
--encoder_model /path/to/Meta-Llama-3-8B
```

## Environment

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Install a PyTorch build compatible with your CUDA driver separately if needed.
For the original run we used an existing environment with CUDA-visible RTX 4090
GPUs.

Quick CUDA check:

```bash
CUDA_VISIBLE_DEVICES=0 python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')"
```

## Reproduce The Current Mini-Split Run

Set Python and GPU:

```bash
export PY=/opt/miniconda3/envs/llama-factory/bin/python
export GPU=2
```

Run base -> task1 -> task2 -> task3 training and all-checkpoint evaluation:

```bash
bash scripts/run_dsi_plus_toolhcl_mini.sh
```

This script uses the current experiment setting:

```text
--mini_subset
--split_path tool_l2p_runs/splits/mini_seed42.json
--encoder_backend toolhcl
--use_indexing_task
--optimizer sam
--replay
--replay_ratio 0.25
--epochs 5
--batch_size 64
--learning_rate 5e-4
--seed 42
```

If the mini split does not exist, the code will create it with the same sampled
split policy used by the L2P baseline. If it exists, it is reused and not
resampled.

Default outputs:

```text
checkpoints/tool_dsi_plus_toolhcl_mini/base.pt
checkpoints/tool_dsi_plus_toolhcl_mini/task1.pt
checkpoints/tool_dsi_plus_toolhcl_mini/task2.pt
checkpoints/tool_dsi_plus_toolhcl_mini/task3.pt
tool_dsi_plus_toolhcl_runs/metrics.json
tool_dsi_plus_toolhcl_runs/eval_all.json
```

These outputs are intentionally ignored by git.

## Re-run Evaluation Only

After checkpoints exist:

```bash
bash scripts/eval_all_checkpoints.sh
```

The batch evaluator prints and saves:

- `current_task_global_eval`
- `all_seen_global_eval_by_checkpoint`
- `final_task3_global_eval`
- `current_task_local_eval`
- `indexing_accuracy_by_checkpoint`

## Main Result Tables

The main comparison table is `final_task3_global_eval`: final task3 checkpoint
evaluated on all seen task test sets with 650 global visible candidates.

`current_task_global_eval` diagnoses whether each checkpoint learned its own
new task under the correct global visible-tools candidate set.

`current_task_local_eval` and `indexing_accuracy_by_checkpoint` are diagnostics
only.
