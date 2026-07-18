# DSI++-Tool-T5-ER

This module is a full-Transformer generative retrieval baseline for ToolHCL:

```text
retrieve tool: <real user query>  -> <tool_XXXXX>
index tool: <tool metadata>       -> <tool_XXXXX>
```

It uses the complete trainable official T5-Base encoder-decoder, atomic tool-ID
tokens, full-model Sharpness-Aware Minimization (SAM), and real-query episodic
replay (ER). It does **not** implement DSI++ generative memory or pseudo-query
generation. The accurate name is **DSI++-Tool-T5-ER**, a supervised Tool Retrieval
adaptation of DSI++.

The earlier `tool_dsi_plus` implementation remains available as
**DSI++-Tool-Linear**. This package never calls its frozen ToolHCL/LLaMA encoder,
384-dimensional cache, query projection, or linear classifier. It only reuses the
already audited raw-data parser, metadata parser, and exact ToolHCL ID mapping.

## Model

- Official checkpoint: `google-t5/t5-base` downloaded to `models/t5-base`.
- All 232,892,928 parameters after vocabulary expansion are trainable.
- 13,035 tokens `<tool_00000>` through `<tool_13034>` are registered once.
- The T5 shared embedding and LM head remain tied.
- The decoder receives only its start token and predicts the atomic tool token at
  step zero.
- CE and Top-K use only stage-visible atomic token logits.
- FP32 master parameters with bf16 autocast compute, gradient checkpointing,
  dynamic padding, and SAM micro-batches are used. Keeping FP32 master weights is
  necessary so small full-Transformer optimizer updates are not rounded away.

Model weights are intentionally not versioned in Git. Download the pinned official
checkpoint and verify its SHA-256 with:

```bash
$PY scripts/download_t5_base.py --output_dir models/t5-base
```

The pinned Hugging Face revision is
`a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1`; the expected
`model.safetensors` SHA-256 is
`a90903540cc02cbeb7ff9f823f1a80eb778c7e22426a0e620b01c77a5ec8f5b4`.

## ToolHCL IDs

```text
base   0-11111       11112 tools
task1  11112-11751     640 tools
task2  11752-12391     640 tools
task3  12392-13034     643 tools
```

Future atomic rows are excluded from both loss and prediction. Every stage records
an exact before/after future-row comparison.

## Training mixture

Each effective SAM batch defaults to 32 samples:

- indexing:retrieval is approximately 2:1;
- incremental indexing is approximately 50% new and 50% old visible metadata;
- incremental retrieval is approximately 50% current real queries and 50% real
  old-query replay;
- replay deterministically retains one training query per old tool with an
  available real query;
- test queries never enter replay.

One automatic epoch covers every current-stage training retrieval query once through
the sampler's non-replacement cycling. Metadata is deliberately repeated for DSI
memorization.

The 2% training-derived validation split is made per tool and per exact query-target
content group, so duplicate raw rows cannot appear on both training and validation
sides. ToolHCL's official raw train/eval files themselves contain some exact content
duplicates; these are measured and disclosed but retained for parity with ToolHCL's
shared protocol. Training and replay never read an eval-source row.

## Correctness checks

```bash
export PY=/opt/miniconda3/envs/fine_tuning/bin/python

$PY -m tool_dsi_t5_er.data_report \
  --split_path /tmp/dsi_t5_split.json \
  --mapping_path /tmp/dsi_t5_mapping.json \
  --output runs/dsi_t5_er_diagnostics/data_report.json

CUDA_VISIBLE_DEVICES=4 $PY -m tool_dsi_t5_er.diagnostics \
  --split_path /tmp/dsi_t5_split.json \
  --mapping_path /tmp/dsi_t5_mapping.json \
  --output_dir runs/dsi_t5_er_diagnostics \
  --steps 200 --effective_batch_size 32 --micro_batch_size 8
```

The diagnostics cover atomic-token uniqueness, global IDs, visible masking,
full-Transformer gradients, future-row immutability, 128-sample overfitting, SAM's
same-super-batch property, and direct Top-1 versus constrained `generate()`.
The overfit test defaults to the same `SAM(Adafactor)` optimizer used by formal
training. `--overfit_optimizer adamw` is retained only as an optimizer-isolation
debug override and is not sufficient evidence for the formal optimizer path.

`tool_dsi_t5_er.preflight_audit` consolidates the atomic/global-ID/mask,
full-gradient, 128-row overfit, same-batch SAM, 100-step smoke, future-row,
stage-inheritance, leakage/replay, constrained-generation, and old-structure
evidence into `metrics/preflight_correctness_audit.json`. Formal completion
requires every named check to pass.

The old-structure exclusion has a separate executable check:

```bash
$PY -m tool_dsi_t5_er.structure_check \
  --split_path /tmp/dsi_t5_split.json \
  --mapping_path /tmp/dsi_t5_mapping.json \
  --output runs/dsi_t5_er_diagnostics/structure_check.json
```

It requires `t5` to be the model's only top-level PyTorch child and rejects the
old classifier, query projection, embedding cache, and old model/encoder modules.

The 100-step benchmark can be converted into an explicit checkpoint-size and
per-stage runtime projection with `tool_dsi_t5_er.runtime_projection`. The output
labels validation, serialization, and evaluation as excluded rather than presenting
the projection as completed-run wall time.

On the available 48 GiB RTX 4090, the formal launcher uses
`--micro_batch_size 32`. This leaves the effective SAM batch fixed at 32 and
only removes unnecessary internal micro-batch splits. A separate 100-step
micro-batch-32 benchmark is retained with the formal run so the runtime
projection uses the configuration that is actually trained.

The launcher also accepts `NO_GRADIENT_CHECKPOINTING=1`. This is a runtime-only
memory/speed option: it leaves the model, sampler, effective batch, SAM passes,
loss, and optimizer unchanged. On the available 48 GiB card, the audited
100-step comparison reduced mean SAM step time from 0.8586 to 0.6501 seconds
while increasing peak allocated memory from 4.36 to 13.40 GiB. A run that
changes this option at a checkpoint boundary must preserve the earlier
`base_args.json` and write `config/runtime_optimization_transition.json`;
the report generator discloses that transition.

```bash
$PY -m tool_dsi_t5_er.runtime_projection \
  --benchmark_summary runs/<benchmark>/metrics/base_summary.json \
  --benchmark_training_csv runs/<benchmark>/metrics/training_time.csv \
  --checkpoint runs/<benchmark>/checkpoints/base.pt \
  --output_json runs/<formal>/metrics/preflight_runtime_projection.json \
  --output_markdown runs/<formal>/metrics/preflight_runtime_projection.md
```

## Formal run

```bash
GPU=4 bash scripts/run_dsi_t5_er_full.sh
```

`PY` may be overridden, but the interpreter must provide CUDA and bf16-capable
PyTorch. The launch script performs this preflight and records Python, PyTorch,
CUDA, and Transformers versions in `config/launch.txt`. On the current server the
validated environment is `/opt/miniconda3/envs/fine_tuning/bin/python`; the base
Conda environment currently carries a CUDA 13 PyTorch build that is incompatible
with the installed CUDA 12.8-capable driver and must not be used for this run.

The script creates a timestamped run, trains `base -> task1 -> task2 -> task3`, and
then evaluates the full triangular matrix. Defaults follow the experiment contract:

```text
T5-Base, bf16, full-model SAM, rho=0.15, Adafactor lr=1e-3
effective batch=32, micro-batch=32
base max_epochs=5, incremental max_epochs=10, patience=2
retrieval max_length=128, indexing max_length=512
```

Checkpoint selection uses a deterministic training-derived validation split, not the
ToolHCL test files:

```text
retrieval_MRR = macro average of validation MRR across all seen tasks
combined_score = 0.5 * retrieval_MRR + 0.5 * all-visible indexing_Acc@1
```

Macro averaging is used from task1 onward so base's larger validation set cannot
swamp an incremental task, while current-task-only selection cannot silently favor
new-task learning over retention. Every validation row is held out from the raw
training files; no ToolHCL test query participates in selection.

Each epoch writes `last`, `best_retrieval`, `best_indexing`, and `best_combined`
aliases. Identical selections share one snapshot to control disk use. Pass
`--resume_last --save_optimizer_state` to resume an interrupted stage.

Every snapshot is self-auditing rather than depending only on mutable run-level
files. In addition to the complete T5 model, tied atomic rows, tokenizer,
`metadata.json`, and optional optimizer state, `artifacts/` contains the exact
split, ToolHCL mapping, data/replay/integrity manifests, full-Transformer gradient
diagnostic, training history, and all three atomic-token manifests. Saving and
stage inheritance both run `verify_checkpoint_artifacts`; a missing artifact,
mapping/visible-ID mismatch, test-source leakage flag, future-row gradient, or
incomplete atomic vocabulary stops the pipeline. This also backfills a completed
snapshot from its immutable run files when resuming a process launched before the
artifact bundle was introduced.

## Evaluation only

```bash
$PY -m tool_dsi_t5_er.eval \
  --run_dir runs/<run-name> \
  --data_root ../data \
  --eval_all_checkpoints \
  --device cuda
```

Outputs include:

- `metrics/retrieval_eval_matrix.csv`
- `metrics/global_eval.csv`
- `metrics/indexing_eval.csv`
- `metrics/continual_metrics.json`
- `metrics/metrics.json`
- `metrics/training_time.csv`
- `metrics/training_time.json`
- `metrics/evaluation_time.json`
- `metrics/completion_audit.json`
- `metrics/summary.md`

The launcher finishes with `tool_dsi_t5_er.verify_run`. It rejects incomplete
checkpoint artifacts, broken stage inheritance, a non-triangular retrieval matrix,
wrong candidate/sample counts, invalid or non-monotonic ranking metrics, missing
indexing scopes, inconsistent timing files, or absent final reports. A run is not
considered complete until `metrics/completion_audit.json` records `verified: true`.

`tool_dsi_t5_er.report` auto-discovers the newest compatible
`fair_dsi_plus_toolhcl_main_*` Linear reference when present, or accepts an
explicit `--linear_reference_run`. Missing reference evidence is reported as
missing rather than estimated.
