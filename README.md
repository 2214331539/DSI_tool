# DSI++-Tool V9 for ToolRet

This branch contains one reproducible experiment only: **DSI++-Tool V9
Normalized Canonical-QProj Replay-5 Alpha-2** on the five-stage ToolRet
Transaction benchmark.

The protocol trains `base -> task1 -> task2 -> task3 -> task4` with:

- the frozen Llama-3-8B input-embedding representation used by ToolHCL;
- ToolHCL's canonical frozen 384-dimensional `query_proj`;
- parameter-free LayerNorm on projected features;
- a trainable linear parametric index over all 23,639 ToolRet tools;
- SAM optimization over the classifier;
- current-stage retrieval and indexing objectives;
- up to five real retrieval examples and one indexing example per old tool;
- the complete replay pool, weighted by `alpha_replay=2`;
- exact train-query overlap removed from evaluation;
- 10--20 epochs per stage, with loss-based stopping after epoch 10.

No dataset, model, ToolHCL checkpoint, embedding cache, or trained DSI++
checkpoint is stored in Git.

## Required layout

The defaults expect this repository beside the ToolHCL model resources:

```text
ToolHCL/
|-- ToolHCHL/
|   |-- models_hf/Meta-Llama-3-8B/
|   `-- checkpoints/base/ih_prompt_dsi_cls_epoch_4_20260521_223848.pt
`-- dsi_tool_publish/
```

The ToolRet Transaction dataset defaults to:

```text
/data/ptf/Toolret/Transaction/
|-- base/raw/{retrieval_train.json,retrieval_eval.json,train_tools_with_id.json}
|-- task1/raw/{retrieval_train.json,retrieval_eval.json,toolret_task1_tools_with_id.json}
|-- task2/raw/{retrieval_train.json,retrieval_eval.json,toolret_task2_tools_with_id.json}
|-- task3/raw/{retrieval_train.json,retrieval_eval.json,toolret_task3_tools_with_id.json}
`-- task4/raw/{retrieval_train.json,retrieval_eval.json,toolret_task4_tools_with_id.json}
```

Override `DATA_ROOT`, `ENCODER_MODEL`, and `TOOLHCL_QUERY_PROJ_CKPT` when the
layout differs. Python dependencies are listed in `requirements.txt`.

## Reproduce

The runner selects an idle GPU and launches the complete train/eval pipeline in
tmux:

```bash
bash scripts/run_dsi_plus_transaction.sh
tmux attach -t dsi_plus_transaction
```

Foreground execution:

```bash
RUN_FOREGROUND=1 GPU=0 \
DATA_ROOT=/data/ptf/Toolret/Transaction \
RUN_ROOT=/data/ptf/dsi/runs \
bash scripts/run_dsi_plus_transaction.sh --foreground
```

Every invocation creates an isolated run directory with `checkpoints/`,
`config/`, `logs/`, and `metrics/`. The runner builds stable global tool IDs,
trains all five stages, verifies every checkpoint, evaluates the full lower
triangular matrix, and writes `metrics/eval_matrix.{csv,json}`.

Implementation details are in `tool_dsi_plus/README.md`.
