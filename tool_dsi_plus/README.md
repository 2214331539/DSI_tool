# DSI++-Tool V9 implementation

## Data and model flow

`toolhcl_mapping.py` reads the five ToolRet Transaction stages and creates one
stable global ID space containing 23,639 tools. For each text,
`ToolHCLQueryEncoder` performs:

```text
tokenize (max 512)
  -> frozen Llama input embeddings
  -> LayerNorm
  -> attention-mask mean pooling
  -> frozen ToolHCL query_proj (384 dimensions)
  -> parameter-free feature LayerNorm
  -> Linear(384, 23639)
```

The same classifier supports two objectives:

1. retrieval: query text -> global tool ID;
2. indexing: tool name/description/schema -> global tool ID.

Cross entropy is masked to tools visible at the current stage. Incremental
checkpoints inherit the complete previous classifier and initialize only newly
visible rows. The Llama embeddings and ToolHCL projection remain frozen.

## Replay

At an incremental stage, each old tool contributes at most five real retrieval
examples and one indexing example. V9 uses the complete stratified replay pool;
the nominal `--replay_ratio` therefore does not cap the final mixed dataset.
Replay loss is weighted by `alpha_replay=2`. No generated query, pseudo memory,
prompt pool, or autoregressive ID generation is used.

## Evaluation

Evaluation removes exact query strings that also appear in the corresponding
stage's training split. It reports:

- global and local Recall@1/3/5, NDCG@1/3/5, and MRR;
- the full checkpoint-by-seen-task triangular matrix;
- final-stage performance and forgetting;
- indexing accuracy, classifier norms, and top-k task distribution.

Embedding caches store both a sample fingerprint and an encoder/projection
signature, preventing silent reuse across different frozen projections.

## Exact V9 configuration

| Parameter | Value |
|---|---:|
| stages | base, task1, task2, task3, task4 |
| cumulative tools | 14,175 -> 16,557 -> 18,930 -> 21,291 -> 23,639 |
| minimum / maximum epochs | 10 / 20 |
| early stopping | two consecutive relative loss decreases below 5% after epoch 10 |
| batch size | 128 |
| optimizer | SAM(AdamW) |
| learning rate | 1e-3 |
| rho | 0.05 |
| weight decay | 0.01 |
| replay memory | up to 5 retrieval + 1 indexing per old tool |
| replay mix | complete per-tool pool |
| alpha retrieval/indexing/replay | 1.0 / 1.0 / 2.0 |
| feature normalization | enabled |
| eval/train exact-query filter | enabled |
| seed | 42 by default |

## Entry points

- `bash scripts/run_dsi_plus_transaction.sh`: complete five-stage train/eval pipeline.
- `python -m tool_dsi_plus.toolhcl_mapping`: build stable ToolRet global IDs.
- `python -m tool_dsi_plus.train`: train one stage.
- `python -m tool_dsi_plus.eval`: evaluate one checkpoint or all checkpoints.
- `python scripts/print_eval_matrix.py`: print an existing matrix.

Run the complete pipeline with:

```bash
bash scripts/run_dsi_plus_transaction.sh
```

Or run it in the foreground with explicit paths:

```bash
RUN_FOREGROUND=1 GPU=0 \
DATA_ROOT=/data/ptf/Toolret/Transaction \
RUN_ROOT=/data/ptf/dsi/runs \
bash scripts/run_dsi_plus_transaction.sh --foreground
```
