# DSI++-Tool Baseline

This package adds an independent DSI++-style tool retrieval baseline without
modifying ToolHCL, `tool_l2p`, or `tool_dsi_sam`.

Implemented first-version scope:

- retrieval task: `query_text -> tool_id`
- indexing task: `tool_text -> tool_id`
- frozen ToolHCL-compatible query encoder for formal runs
- linear parameterized classifier over sampled global tool ids
- visible-tools cross entropy
- SAM or AdamW optimizer
- replay from real old retrieval/indexing samples

Not implemented:

- generative memory
- pseudo-query generation
- query generator
- autoregressive TOOL_ID generation
- encoder fine-tuning
- prompt pool, replay distillation, reranker, or box geometry

## Data

Retrieval samples are loaded through the same robust path logic as `tool_l2p`:

- base: `data/base/raw/*` if present, otherwise `data/train/raw/*`
- task1/task2/task3: `data/task*/raw/*`

Indexing samples use tool metadata from:

- `data/train/raw/train_tools_with_id.json`
- `data/task1/raw/task1_tools_with_id.json`
- `data/task2/raw/task2_tools_with_id.json`
- `data/task3/raw/task3_tools_with_id.json`

Each sampled tool gets at least one indexing text:

```text
Tool Name: ...
API Name: ...
Description: ...
API Description: ...
Schema: ...
Category: ...
```

Missing metadata falls back to the sampled `id_to_tool` identifier.

## Split And Mapping

Mini mode reuses the L2P split and mapping:

```text
tool_l2p_runs/splits/mini_seed42.json
tool_l2p_runs/splits/tool_mapping_seed42.json
```

If the split exists, it is loaded and never resampled. If it is missing, the
same L2P split creation logic is used.

Classifier output size is always `num_total_tools` in the sampled mapping.
Training and global eval use visible tools:

```text
base:  base
task1: base + task1
task2: base + task1 + task2
task3: base + task1 + task2 + task3
```

## Encoder Backends

Formal DSI++-Tool comparisons must use:

```text
--encoder_backend toolhcl
```

This backend mirrors the ToolHCL query representation path:

```text
Llama token embeddings -> LayerNorm -> attention-mask mean pooling -> query_proj -> 384-d query vector
```

The encoder and `query_proj` are frozen. If a ToolHCL checkpoint containing
`query_proj_state_dict` is available, pass it with:

```text
--toolhcl_query_proj_ckpt /path/to/toolhcl_checkpoint.pt
```

If no `query_proj_state_dict` checkpoint is supplied, the code still uses the
same ToolHCL query-projection architecture but initializes it locally and logs
that fact. `--encoder_backend hashing` is kept only for fast debug smoke tests
and should not be reported as a formal result.

## Main Baseline

DSI++-Tool-SAM-Replay:

```bash
python -m tool_dsi_plus.train \
  --stage base \
  --mini_subset \
  --split_path tool_l2p_runs/splits/mini_seed42.json \
  --encoder_backend toolhcl \
  --use_indexing_task \
  --optimizer sam \
  --replay \
  --epochs 5 \
  --seed 42

python -m tool_dsi_plus.train \
  --stage task1 \
  --ckpt checkpoints/tool_dsi_plus/base.pt \
  --mini_subset \
  --split_path tool_l2p_runs/splits/mini_seed42.json \
  --encoder_backend toolhcl \
  --use_indexing_task \
  --optimizer sam \
  --replay \
  --replay_ratio 0.25 \
  --epochs 5 \
  --seed 42

python -m tool_dsi_plus.train \
  --stage task2 \
  --ckpt checkpoints/tool_dsi_plus/task1.pt \
  --mini_subset \
  --split_path tool_l2p_runs/splits/mini_seed42.json \
  --encoder_backend toolhcl \
  --use_indexing_task \
  --optimizer sam \
  --replay \
  --replay_ratio 0.25 \
  --epochs 5 \
  --seed 42

python -m tool_dsi_plus.train \
  --stage task3 \
  --ckpt checkpoints/tool_dsi_plus/task2.pt \
  --mini_subset \
  --split_path tool_l2p_runs/splits/mini_seed42.json \
  --encoder_backend toolhcl \
  --use_indexing_task \
  --optimizer sam \
  --replay \
  --replay_ratio 0.25 \
  --epochs 5 \
  --seed 42
```

Default outputs for the main baseline:

- checkpoints: `checkpoints/tool_dsi_plus/{stage}.pt`
- metrics: `tool_dsi_plus_runs/metrics.json`

## Evaluation

Main retrieval global eval:

```bash
python -m tool_dsi_plus.eval \
  --ckpt checkpoints/tool_dsi_plus/task3.pt \
  --checkpoint_stage task3 \
  --eval_task base \
  --mode global \
  --eval_type retrieval \
  --mini_subset \
  --split_path tool_l2p_runs/splits/mini_seed42.json \
  --encoder_backend toolhcl
```

Diagnostic local retrieval eval:

```bash
python -m tool_dsi_plus.eval \
  --ckpt checkpoints/tool_dsi_plus/task3.pt \
  --checkpoint_stage task3 \
  --eval_task task1 \
  --mode local \
  --eval_type retrieval \
  --mini_subset \
  --split_path tool_l2p_runs/splits/mini_seed42.json \
  --encoder_backend toolhcl
```

Diagnostic indexing eval:

```bash
python -m tool_dsi_plus.eval \
  --ckpt checkpoints/tool_dsi_plus/task3.pt \
  --checkpoint_stage task3 \
  --eval_task task1 \
  --mode global \
  --eval_type indexing \
  --mini_subset \
  --split_path tool_l2p_runs/splits/mini_seed42.json \
  --encoder_backend toolhcl
```

Batch evaluation over `base.pt`, `task1.pt`, `task2.pt`, and `task3.pt`:

```bash
python -m tool_dsi_plus.eval \
  --eval_all_checkpoints \
  --checkpoint_dir checkpoints/tool_dsi_plus \
  --mini_subset \
  --split_path tool_l2p_runs/splits/mini_seed42.json \
  --encoder_backend toolhcl \
  --output_path tool_dsi_plus_runs/eval_all.json
```

Batch eval prints and saves:

- `current_task_global_eval`
- `all_seen_global_eval_by_checkpoint`
- `final_task3_global_eval`
- `current_task_local_eval`
- `indexing_accuracy_by_checkpoint`

Metrics are Recall@1/3/5, NDCG@1/3/5, and MRR. Indexing accuracy is reported
as Recall@1 for `tool_text -> tool_id`.

## Ablations

DSI-Tool-Seq:

```bash
python -m tool_dsi_plus.train \
  --stage base \
  --mini_subset \
  --optimizer adamw \
  --no_replay
```

DSI-Tool-SAM:

```bash
python -m tool_dsi_plus.train \
  --stage base \
  --mini_subset \
  --optimizer sam \
  --no_replay
```

DSI++-Tool-SAM without replay:

```bash
python -m tool_dsi_plus.train \
  --stage base \
  --mini_subset \
  --use_indexing_task \
  --optimizer sam \
  --no_replay
```

DSI++-Tool-SAM-Replay:

```bash
python -m tool_dsi_plus.train \
  --stage base \
  --mini_subset \
  --use_indexing_task \
  --optimizer sam \
  --replay
```

Replay controls:

```text
--replay_ratio 0.25
--max_replay_samples_per_task 500
--replay_indexing_ratio 0.5
--replay_retrieval_ratio 0.5
```

Training logs include current/replay mix counts, old/new classifier norms,
indexing accuracy diagnostics, top-5 task distribution, retrieval global/local
eval, and forgetting summaries.
