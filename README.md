# DSI++-Tool V7

This branch contains one reproducible baseline only: **DSI++-Tool V7 Linear
Resampled Balanced alpha=3**. It adapts DSI++ to continual tool retrieval with:

- ToolHCL's frozen embedding-only Llama query representation and frozen
  `query_proj` (384 dimensions);
- a trainable linear parametric tool index over all 13,035 tools;
- query-to-tool retrieval and current-stage tool-text-to-tool indexing;
- SAM over the linear classifier;
- one real retrieval and one indexing memory item per old tool;
- a 25% replay mixture, divided equally between old tasks and resampled every
  epoch;
- replay examples weighted by `alpha_replay=3` in visible-tools cross entropy;
- 30 fixed epochs for each of base, task1, task2, and task3.

No dataset, ToolHCL model, ToolHCL checkpoint, embedding cache, or DSI
checkpoint is stored in Git.

## Required layout

By default the runner expects this repository beside the ToolHCL resources:

```text
ToolHCL/
|-- data/
|-- ToolHCHL/
|   |-- models_hf/Meta-Llama-3-8B/
|   `-- checkpoints/base/ih_prompt_dsi_cls_epoch_0_20260601_012357.pt
`-- dsi_tool_publish/
```

Override `DATA_ROOT`, `ENCODER_MODEL`, and `TOOLHCL_QUERY_PROJ_CKPT` when the
layout differs. Python dependencies are listed in `requirements.txt`.

## Reproduce

The runner selects an idle GPU and starts in tmux:

```bash
bash scripts/run_dsi_plus_v7.sh
tmux attach -t dsi_plus_v7
```

Foreground execution:

```bash
RUN_FOREGROUND=1 GPU=0 bash scripts/run_dsi_plus_v7.sh --foreground
```

The default output root is `/data/ptf/dsi/runs/`. Every invocation creates a
timestamped directory containing `checkpoints/`, `config/`, `logs/`, and
`metrics/`. The script trains `base -> task1 -> task2 -> task3`, verifies each
classifier shape, runs the full triangular evaluation matrix, and prints it.

To initialize from the archived base used by the published V7 run:

```bash
BASE_CHECKPOINT_SOURCE=/data/ptf/dsi/runs/v7_linear_resampled_balanced_alpha3_30ep/checkpoints/base.pt \
  RUN_FOREGROUND=1 bash scripts/run_dsi_plus_v7.sh --foreground
```

Without that variable, base is trained from scratch with the same protocol and
seed. Test data is never used for checkpoint selection; the official checkpoint
is the final epoch.

## Published result

The exact triangular matrix is committed at
`results/v7_linear_resampled_balanced_alpha3_30ep/eval_matrix.csv`. The retained
local run is managed outside Git under:

```text
/data/ptf/dsi/runs/v7_linear_resampled_balanced_alpha3_30ep
```

Implementation details and CLI examples are in `tool_dsi_plus/README.md`.
