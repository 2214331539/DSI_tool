# DSI++-Tool V7 implementation

## Training mechanism

For every input text, `ToolHCLQueryEncoder` tokenizes to at most 512 tokens,
loads the frozen Llama input embeddings, applies LayerNorm and attention-mask
mean pooling, and applies the frozen ToolHCL `query_proj`. The resulting
384-dimensional vector is passed to `nn.Linear(384, 13035)`.

Two real-data objectives share that classifier:

1. retrieval: user query -> atomic global tool ID;
2. indexing: current-stage tool name/description/schema -> atomic global tool
   ID.

Cross entropy is always masked to all tools visible at the current checkpoint.
At incremental stages the replay pool contains one real retrieval sample and
one indexing sample per old tool. A replay count corresponding to 25% of the
mixed epoch is divided equally between old tasks, split 1:1 between retrieval
and indexing, sampled with replacement, and redrawn deterministically each
epoch. Replay CE receives weight 3.0. SAM performs two classifier forward and
backward passes with `rho=0.05`; the encoder and projection stay frozen.

The classifier always has 13,035 rows. Incremental checkpoints load the full
previous classifier, reinitialize only newly visible rows, train with global
visible-tool CE, and save the final epoch. There is no prompt pool, generated
memory, pseudo query, autoregressive ID generation, classifier anchoring, or
test-set checkpoint selection in V7.

## Exact hyperparameters

| Parameter | Value |
|---|---:|
| stages | base, task1, task2, task3 |
| epochs | 30 per stage |
| batch size | 64 |
| optimizer | SAM(AdamW) |
| learning rate | 5e-4 |
| rho | 0.05 |
| weight decay | 0.01 |
| replay ratio | 0.25 |
| replay samples per old tool | 1 retrieval + 1 indexing |
| replay task allocation | uniform over old tasks |
| alpha retrieval/indexing | 1.0 / 1.0 |
| alpha replay | 3.0 |
| seed | 42 |

## Entry points

- `python -m tool_dsi_plus.toolhcl_mapping`: build ToolHCL-preserving global IDs.
- `python -m tool_dsi_plus.train`: train one stage.
- `python -m tool_dsi_plus.eval`: evaluate one checkpoint or all checkpoints.
- `bash scripts/run_dsi_plus_v7.sh`: complete formal pipeline.

The complete command sequence is encoded in the runner and printed into the run
log. For a single full triangular evaluation:

```bash
python -m tool_dsi_plus.eval \
  --eval_all_checkpoints \
  --checkpoint_dir /path/to/run/checkpoints \
  --full_data \
  --split_path /path/to/run/config/toolhcl_full_seed42.json \
  --mapping_path /path/to/run/config/tool_mapping_seed42.json \
  --data_root ../data \
  --encoder_backend toolhcl \
  --toolhcl_query_proj_ckpt ../ToolHCHL/checkpoints/base/ih_prompt_dsi_cls_epoch_0_20260601_012357.pt \
  --embedding_cache_dir /data/ptf/dsi/cache/toolhcl_embeddings_seed42_maxlen512 \
  --output_path /path/to/run/metrics/eval_matrix.json
```
