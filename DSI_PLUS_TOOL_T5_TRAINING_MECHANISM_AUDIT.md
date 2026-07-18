# DSI++-Tool-T5-ER 完整训练机制与低准确率诊断

## 0. 结论先行

当前正式实现是 **DSI++-Tool-T5-ER**，而不是旧版的“冻结 encoder + Linear classifier”。它使用完整可训练的 T5-Base，把用户 query 或工具 metadata 直接映射成一个 atomic tool-ID token：

```text
retrieve tool: <real user query>  -> <tool_XXXXX>
index tool: <tool metadata>       -> <tool_XXXXX>
```

它保留了 DSI 风格的参数化索引、参数化检索和 SAM，但没有实现 DSI++ generative memory，也不生成 pseudo query。旧数据保持机制被替换为真实训练 query 的 episodic replay（ER）。因此准确名称是“DSI++ 思路的 Tool Retrieval 监督式适配”，不是完整原版 DSI++。

当前 base retrieval 准确率低并不像单一的 label mapping bug，更主要是以下机制共同造成的：

1. 训练是 11,112 类 global retrieval，而不是几十个候选的 local retrieval。
2. 每个 base batch 中 indexing 为 21 条、retrieval 只有 11 条，固定 metadata 被过度重复。
3. indexing 文本和用户 query 分布差异很大，代码没有 query-tool 对比对齐，也没有 pseudo-query bridge。
4. 13,035 个 atomic ID token 没有语义，绝大多数输出行从随机状态开始学习。
5. 完整 2.33 亿参数 T5 使用固定 `lr=1e-3`、`rho=0.15`、无 warmup/scheduler/gradient clipping，训练曲线已经表现出不稳定。
6. checkpoint 以 `0.5 * retrieval_MRR + 0.5 * indexing_Acc@1` 选择，而 indexing 数值远高于 retrieval，最终选中的不一定是 retrieval 最好的 epoch。
7. 当前实现没有 DSI++ generative memory，这会显著削弱 query 分布覆盖和持续学习保持能力。

---

## 1. 分析范围与关键源码

本文只依据 `dsi_tool_publish` 目录中的当前源码，不使用旧实验说明代替实际代码行为。

| 功能 | 文件 | 关键位置 |
|---|---|---|
| 正式实现说明 | `tool_dsi_t5_er/README.md` | 1-29, 58-78, 151-200 |
| 顺序运行入口 | `scripts/run_dsi_t5_er_full.sh` | 24-50, 65-103 |
| 单阶段训练入口 | `tool_dsi_t5_er/train.py` | `main`, `_train_epoch`, `_validation` |
| ToolHCL ID 映射 | `tool_dsi_plus/toolhcl_mapping.py` | `build_toolhcl_mapping` |
| 样本与 replay | `tool_dsi_t5_er/data.py` | `build_retrieval_samples`, `build_indexing_samples`, `build_replay_samples` |
| Batch 采样 | `tool_dsi_t5_er/sampler.py` | `TaskAwareBatchSampler` |
| T5 模型和 loss | `tool_dsi_t5_er/model.py` | `DSIPlusToolT5ER` |
| Atomic token | `tool_dsi_t5_er/atomic.py` | `register_atomic_tokens` |
| SAM | `tool_dsi_t5_er/sam.py` | `SAM.first_step`, `SAM.second_step` |
| Checkpoint | `tool_dsi_t5_er/checkpoint.py` | `save_snapshot`, `verify_checkpoint_artifacts` |
| Retrieval eval | `tool_dsi_t5_er/evaluator.py` | `evaluate_retrieval` |
| 排名指标 | `tool_dsi_t5_er/metrics.py` | `ranking_sums`, `merge_sums` |

旧目录 `tool_dsi_plus` 中的 Linear baseline 不是本文描述的模型。当前 T5 实现只复用了其中经过审计的 ToolHCL ID mapping 逻辑。

---

## 2. 从 DSI/DSI++ 到 Tool Retrieval 的迁移

| DSI/DSI++ 概念 | 当前实现 | 保留情况 |
|---|---|---|
| document | 工具 name/description/schema/API metadata | 等价替换 |
| document ID | ToolHCL 全局 tool ID | 等价替换 |
| query | 用户真实 query | 直接保留 |
| document -> docid indexing | tool metadata -> atomic tool token | 保留 |
| query -> docid retrieval | query -> atomic tool token | 保留 |
| T5 参数化索引 | 完整可训练 T5-Base | 保留 |
| 自回归 docid 序列 | 单个 `<tool_XXXXX>` token | 明显简化 |
| SAM | 全模型 `SAM(Adafactor)` | 保留 |
| generative memory | 未实现 | 删除 |
| pseudo queries | 未生成 | 删除 |
| 旧任务保持 | 每个旧工具一条真实训练 query replay | 替换 |
| 静态文档集合 | base -> task3 扩展 visible tools | ToolHCL 适配 |

这里最重要的偏差是：当前代码只保留了 DSI++ 的部分核心思想。它没有原论文 generative memory 带来的 query 扩增能力，所以 indexing 学到的 tool-ID 记忆不能依靠生成 query 扩展到更多用户表达。

---

## 3. Tool ID、Atomic Token 与输出空间

### 3.1 固定全局 ID

`load_or_build_exact_mapping()` 强制检查：

```text
base  = 11,112 tools
task1 =    640 new tools
task2 =    640 new tools
task3 =    643 new tools
total = 13,035 tools
```

全局 ID 必须严格连续为 `0..13034`。各阶段 visible IDs 为：

```text
base  : 0..11111   -> 11,112 candidates
task1 : 0..11751   -> 11,752 candidates
task2 : 0..12391   -> 12,392 candidates
task3 : 0..13034   -> 13,035 candidates
```

代码依据：

- `tool_dsi_t5_er/data.py:28-67`
- `tool_dsi_t5_er/common.py:31-43`
- `tool_dsi_plus/toolhcl_mapping.py:119-189`

### 3.2 Atomic tool token

每个全局 ID 对应一个 tokenizer 特殊 token：

```text
0     -> <tool_00000>
1     -> <tool_00001>
...
13034 -> <tool_13034>
```

`register_atomic_tokens()` 检查每个 token 必须恰好编码成一个 tokenizer ID，不能被拆成多个 subword。

本地 T5-Base tokenizer 长度为 32,100，加入 13,035 个工具 token 后长度为 45,135；`d_model=768`。atomic rows 一共包含：

```text
13,035 * 768 = 10,010,880 parameters
```

T5 input embedding 与 LM head 保持 tied weights，所以 atomic row 同时属于 shared embedding 和输出 LM head。代码依据：

- `tool_dsi_t5_er/atomic.py:11-27`
- `tool_dsi_t5_er/atomic.py:54-56`
- `tool_dsi_t5_er/model.py:28-50`

### 3.3 没有独立 classifier

当前模型不存在：

- `nn.Linear(D, num_tools)`；
- frozen ToolHCL/LLaMA encoder；
- 384 维 query projection；
- prompt pool；
- cosine similarity tool index。

所谓“工具分类权重”实际就是 T5 LM head 中 13,035 个 atomic-token rows。`structure_check.py` 还会拒绝旧 classifier/query projection/embedding cache 结构。

---

## 4. 训练样本构造

### 4.1 Retrieval 样本

`build_retrieval_samples()` 从 raw retrieval 文件提取 query 与目标工具别名，再通过 stage-qualified mapping 映射为全局 ID：

```python
{
    "input_text": "retrieve tool: " + query,
    "raw_text": query,
    "target_tool_id": global_id,
    "target_atomic_token": f"<tool_{global_id:05d}>",
    "task_id": stage,
    "source_split": "train" or "eval",
    "sample_type": "retrieval",
    "is_replay": False,
}
```

代码位置：`tool_dsi_t5_er/data.py:70-103`。

### 4.2 Indexing 样本

每个 sampled/current tool 构造一条 metadata indexing 样本：

```text
index tool:
Tool Name: ...
API Name: ...
Description: ...
API Description: ...
Schema: ...
Category: ...
```

内部格式为：

```python
{
    "input_text": "index tool:\n" + tool_text,
    "target_tool_id": global_id,
    "target_atomic_token": f"<tool_{global_id:05d}>",
    "source_split": "metadata",
    "sample_type": "indexing",
    "is_replay": False,
}
```

每个工具通常只有一个固定 metadata 文本。字段缺失时至少回退为 tool name。schema 的 dict/list 使用稳定 JSON 序列化。代码位置：

- `tool_dsi_t5_er/data.py:150-181`
- `tool_dsi_t5_er/data.py:222-277`

### 4.3 Training-derived validation

raw train 被按 tool 分组，再按精确 `(input_text, target_tool_id)` 内容组划分 2% validation。完全相同的 query-target 重复记录不会同时进入 train 和 validation。

代码位置：`tool_dsi_t5_er/data.py:106-147`。

这部分 validation 只用于 checkpoint selection，不读取 ToolHCL official eval 文件。

### 4.4 真实 query replay

增量阶段对每个旧工具执行：

1. 收集该工具的旧 retrieval train rows；
2. 按文本和 source index 排序；
3. 使用固定 seed 确定性选择一条；
4. 标记 `is_replay=True`；
5. 不读取 eval query。

代码位置：`tool_dsi_t5_er/data.py:280-319`。

Replay 不是一个随 checkpoint 增长的神经生成 memory，也不是 pseudo query。它只是从真实旧训练数据重建出来的一条-per-tool ER 集合。

---

## 5. 四个训练池与 Batch 组成

`build_stage_pools()` 构造四个池：

```text
index_current      当前阶段新工具 metadata
index_old          所有旧阶段工具 metadata
retrieval_current 当前阶段真实训练 query
retrieval_replay  每个旧工具一条真实训练 query
```

代码位置：`tool_dsi_t5_er/data.py:362-423`。

正式 effective batch size 为 32，`indexing_to_retrieval_ratio=2.0`。采样器先计算：

```text
indexing = round(32 * 2 / 3) = 21
retrieval = 32 - 21 = 11
```

### 5.1 Base batch

base 没有旧工具和 replay，因此每批为：

```text
index_current       21
index_old            0
retrieval_current   11
retrieval_replay     0
total               32
```

### 5.2 增量 batch

增量阶段当前/旧 indexing 约 1:1，current/replay retrieval 约 1:1。由于整数取整，实际为：

```text
index_current       10
index_old           11
retrieval_current    6
retrieval_replay     5
total               32
```

代码位置：`tool_dsi_t5_er/sampler.py:53-99`。

### 5.3 一个 epoch 如何定义

如果没有显式指定 steps：

```python
steps_per_epoch = ceil(len(retrieval_current) / retrieval_current_per_batch)
```

因此一个 epoch 让当前阶段 retrieval train rows 大约遍历一次。其他较小数据池通过 `_Cycler` 循环，并在每轮池耗尽后重新 shuffle。

暂停前 base run 中：

```text
retrieval_current train rows = 222,779
retrieval_current per batch  = 11
steps per epoch              = ceil(222779 / 11) = 20,253

indexing draws per epoch     = 20,253 * 21 = 425,313
retrieval draws per epoch    = 20,253 * 11 = 222,783
```

base 只有 11,112 条 indexing metadata，所以每条 metadata 平均每个 epoch 被重复约：

```text
425,313 / 11,112 = 38.27 times
```

这是当前训练严重偏向 metadata memorization 的直接证据。

---

## 6. 一条样本的完整 Forward

```mermaid
flowchart LR
    A[Raw JSON query / tool metadata] --> B[build_retrieval_samples / build_indexing_samples]
    B --> C[PooledSamplesDataset]
    C --> D[TaskAwareBatchSampler: effective batch 32]
    D --> E[collate_raw_samples: Python lists]
    E --> F[_prepare_microbatches: group by sample_type]
    F --> G[Tokenizer + truncation + dynamic padding]
    G --> H[T5 encoder]
    H --> I[T5 decoder with one start token]
    I --> J[First-position vocabulary logits]
    J --> K[Select stage-visible atomic-token columns]
    K --> L[Global target -> visible local index]
    L --> M[Cross-entropy]
```

### 6.1 Collate

`collate_raw_samples()` 不直接生成 tensor，而是返回：

```python
{
    "input_text": list[str],
    "target_tool_id": list[int],
    "sample_type": list[str],
    "is_replay": list[bool],
    "sampling_pool": list[str],
    "source_task_id": list[str],
    "source_index": list[int],
}
```

代码位置：`tool_dsi_t5_er/data.py:350-359`。

### 6.2 分组、tokenize 与动态 padding

`_prepare_microbatches()` 按 `sample_type` 分成 indexing/retrieval 两组，因为最大长度不同：

```text
retrieval_max_length = 128
indexing_max_length  = 512
```

每组先 tokenize、按长度排序，再动态 padding。最终包含：

```text
input_ids      [micro_batch, sequence_length], torch.long
attention_mask [micro_batch, sequence_length], torch.long
target IDs     [micro_batch],                  torch.long
```

正式 launcher 的 `micro_batch_size=32`。因为一个 effective batch 中 indexing/retrieval 已分组，通常一次 SAM pass 会分别 forward 一个 21-row indexing microbatch 和一个 11-row retrieval microbatch。

代码位置：`tool_dsi_t5_er/train.py:136-178`。

### 6.3 Encoder-decoder forward

模型创建：

```python
decoder_input_ids = full([B, 1], decoder_start_token_id)
outputs = t5(
    input_ids=input_ids,
    attention_mask=attention_mask,
    decoder_input_ids=decoder_input_ids,
    use_cache=False,
)
vocabulary_logits = outputs.logits[:, 0, :]
```

shape 流程为：

```text
input_ids          [B, L]
encoder hidden     [B, L, 768]
decoder input      [B, 1]
decoder hidden     [B, 1, 768]
vocabulary logits  [B, 45135]
```

CUDA 上 forward 使用 bf16 autocast，但主模型参数以 FP32 保存。代码位置：`tool_dsi_t5_er/model.py:106-157`。

### 6.4 Visible atomic logits

模型根据当前阶段 global IDs 找到对应 tokenizer IDs，再从完整 vocabulary logits 中抽取：

```text
base visible logits  [B, 11112]
task1 visible logits [B, 11752]
task2 visible logits [B, 12392]
task3 visible logits [B, 13035]
```

普通词汇和 future tool tokens 不参与 CE。代码位置：`tool_dsi_t5_er/model.py:159-169`。

### 6.5 Global target 映射

训练标签保持全局 tool ID。loss 内部创建 lookup：

```python
lookup = full([num_total_tools], -1)
lookup[visible_global_ids] = arange(num_visible_tools)
target_local = lookup[target_global_id]
```

任何目标不在 visible set 中都会立即抛错，而不是静默跳过。代码位置：`tool_dsi_t5_er/model.py:208-224`。

---

## 7. Loss 的真实形式

对样本 `(x, y)`，阶段可见工具集合为 `V_s`，工具 `j` 的 atomic tokenizer ID 为 `a(j)`。loss 为：

```math
L(x,y) = -\log \frac{\exp z_{a(y)}}{\sum_{j \in V_s}\exp z_{a(j)}}
```

即只在所有已见工具上计算 global visible CE。

### 7.1 隐式负样本

一条 query 的正例是目标工具；其他所有 visible tools 都是 softmax 隐式负例。代码没有显式 negative sampling。

### 7.2 Indexing、retrieval、replay 使用同一个 CE

没有独立的：

- `loss_indexing` 权重；
- `loss_retrieval` 权重；
- `loss_replay` 权重；
- contrastive loss；
- distillation loss；
- old-logit regularization。

三个来源的实际权重完全由 batch 数量决定。因此 base 中约 `21/32=65.625%` 的 loss 来自 indexing，只有 `34.375%` 来自 retrieval。

### 7.3 Microbatch 等价平均

每个 microbatch 使用 `reduction="sum"`，随后除以整个 effective batch 的 32 个样本，再依次 backward：

```python
loss_micro = CE(..., reduction="sum")
(loss_micro / total_effective_samples).backward()
```

所以累积梯度等价于完整 32-row effective batch 的 sample-average CE。代码位置：`tool_dsi_t5_er/train.py:196-218`。

---

## 8. SAM + Adafactor 的完整更新

正式配置：

```text
optimizer        = SAM(Adafactor)
rho              = 0.15
lr               = 1e-3
relative_step    = False
scale_parameter  = False
warmup_init      = False
weight_decay     = 0
```

代码位置：`tool_dsi_t5_er/train.py:122-133`。

### 8.1 第一次 forward/backward

```python
optimizer.zero_grad()
loss_first = backward_on_all_microbatches(same_effective_batch)
```

得到完整 T5 所有参数的梯度 `g`。

### 8.2 SAM 邻域扰动

非 adaptive SAM 使用：

```math
\epsilon = \rho \frac{g}{\lVert g \rVert_2 + 10^{-12}}
```

然后临时执行：

```python
parameter += epsilon
```

代码位置：`tool_dsi_t5_er/sam.py:27-43`。

### 8.3 第二次 forward/backward

代码复用第一次已经 tokenize/pad 的同一个 effective batch：

```python
loss_second = backward_on_all_microbatches(same_effective_batch)
```

然后：

```python
parameter -= epsilon
Adafactor.step()  # 使用扰动点上的第二次梯度更新原参数
```

代码位置：

- `tool_dsi_t5_er/train.py:305-339`
- `tool_dsi_t5_er/sam.py:45-54`

### 8.4 一个重要的 SAM 风险

`_batch_signature()` 只验证两次 SAM forward 使用相同样本，没有保存和恢复 dropout RNG state。模型处于 `model.train()`，所以第二次 forward 的 dropout mask 通常不同。

这不是确定性代码崩溃 bug，很多 SAM 实现也接受不同 dropout mask；但它意味着第二次 loss 不完全是“同一个随机目标在扰动权重下的 loss”，而混入了额外 dropout 噪声。对于全参数 2.33 亿 T5、`rho=0.15` 的设置，这可能增加不稳定性。

### 8.5 没有的优化机制

当前正式代码没有：

- learning-rate scheduler；
- warmup；
- gradient clipping；
- gradient scaler；
- layer-wise learning rate；
- encoder/decoder 分组学习率；
- early layer freeze；
- old-parameter regularization。

---

## 9. 哪些参数会更新

扩展词表后，共 232,892,928 个参数，代码要求全部 `requires_grad=True`。

| 模块 | 是否训练 | 说明 |
|---|---|---|
| T5 encoder 12 layers | 是 | query/tool 文本表示会持续变化 |
| T5 decoder 12 layers | 是 | 主要通过 cross-attention/FFN 学习 |
| Shared embedding | 是 | 普通词 token 与 tool atomic rows 共用矩阵 |
| LM head | 是 | 与 shared embedding tied |
| 当前 visible atomic rows | 是 | 正类和 visible negative 都产生梯度 |
| 旧 visible atomic rows | 是 | replay/indexing 产生正梯度，当前样本将其作为负类 |
| Future atomic rows | 参数存在，但要求梯度为零 | 不在输入和 visible logits 中 |

代码位置：`tool_dsi_t5_er/model.py:77-104`。

### 9.1 单 token decoder 的实际效果

decoder 序列长度永远为 1。源码明确指出，在单 token decoder sequence 下，decoder self-attention 的 Q/K 梯度数学上为零；有效路径主要是：

```text
encoder representation
-> decoder cross-attention
-> decoder FFN
-> first-token LM logits
```

代码位置：`tool_dsi_t5_er/train.py:221-280`。

所以当前虽然使用“完整 T5”，但它没有真正利用多 token 自回归 ID 序列的 decoder self-attention 能力。计算结构更接近一个昂贵的 T5 cross-attention classifier。

### 9.2 Future atomic rows

13,035 个 atomic rows 在 base 时一次性创建。未来工具 rows 在变为 visible 前：

- 不参与 softmax；
- 不作为输入 token；
- 梯度必须严格为零；
- stage 结束时要求与初始 reference 逐元素完全相等。

代码位置：

- `tool_dsi_t5_er/train.py:714-717`
- `tool_dsi_t5_er/train.py:851-876`
- `tool_dsi_t5_er/atomic.py:59-80`

---

## 10. Base -> Task3 阶段继承

### 10.1 顺序

launcher 固定执行：

```text
official T5-Base
-> base best_combined
-> task1 best_combined
-> task2 best_combined
-> task3 best_combined
```

代码位置：`scripts/run_dsi_t5_er_full.sh:82-85`。

### 10.2 Base

base 从 `models/t5-base` 初始化，然后一次性加入全部 13,035 atomic tokens。训练时只允许 11,112 个 base tokens 参与 loss。

### 10.3 Task1/Task2/Task3

每个增量 stage：

1. 必须加载紧邻的上一阶段 checkpoint；
2. 加载完整 tokenizer 和完整 T5；
3. 比较 checkpoint 中每个序列化 tensor 与刚加载模型，要求 exact match；
4. 保持输出词表维度不变；
5. 扩大 visible global IDs；
6. 为新阶段重新创建 optimizer；
7. 从旧 raw train 文件重新构建 replay；
8. 训练全模型。

代码位置：`tool_dsi_t5_er/train.py:570-630`。

### 10.4 真正继承的状态

跨阶段继承：

- T5 encoder/decoder 全部权重；
- shared embedding 和 LM head；
- 所有 old atomic rows；
- tokenizer 与 atomic-token mapping；
- Transformer 中的参数化记忆。

跨阶段不继承：

- 上一阶段 optimizer moment/state；
- sampler 运行位置；
- 内存 replay buffer；
- scheduler（本来就没有）；
- 上一阶段梯度。

新 stage 的 replay 由固定 seed 和旧 train rows 重新确定性构建。

只有同一 stage 使用 `--resume_last` 时才加载该 stage 的 `optimizer.pt`。代码位置：`tool_dsi_t5_er/train.py:698-705`。

### 10.5 增量阶段的旧类压低机制

在 task1 中，每条 task1 query 的 CE denominator 包含 base+task1 全部工具。即使这条样本只监督一个 task1 工具，其余 11,751 个工具都是负类，其中绝大部分是 base 工具。

因此当前 query 会持续压低 old atomic logits。旧 retrieval replay 每批只有 5 条，还要覆盖 11,112 个 base 工具；每个旧工具收到的 query 正向校准非常稀疏。旧 indexing 每批 11 条可以保持 metadata -> ID，但不一定保持 old query -> ID 的校准。

这是增量阶段“新任务 local 尚可、旧任务/global 很差”的直接机制来源。

---

## 11. Checkpoint、验证与停止标准

每个 epoch 后执行：

1. 所有已见任务的 training-derived retrieval validation；
2. 所有 visible tools 的 indexing validation；
3. 计算 combined score；
4. 保存完整 snapshot；
5. 更新 `last`、`best_retrieval`、`best_indexing`、`best_combined`；
6. 清理未被任何 alias 选中的冗余 snapshot；
7. 检查 early stopping。

Retrieval validation 在所有已见任务间做 macro average：

```text
retrieval_MRR = mean(MRR_base, MRR_task1, ...)
combined_score = 0.5 * retrieval_MRR + 0.5 * all_visible_indexing_Acc@1
```

代码位置：`tool_dsi_t5_er/train.py:376-431`。

默认：

```text
base max_epochs        = 5
incremental max_epochs = 10
patience               = 2
min_delta              = 1e-4
```

stage 最终 `checkpoints/<stage>.pt` 指向 `best_combined`，下一阶段也继承该 checkpoint，而不是 `best_retrieval`。代码位置：`tool_dsi_t5_er/train.py:789-850`。

Snapshot 包含完整 T5、tokenizer、metadata、optimizer、split、mapping、replay manifest、data-integrity、gradient diagnostics、history 和 atomic manifests。代码位置：

- `tool_dsi_t5_er/checkpoint.py:15-69`
- `tool_dsi_t5_er/checkpoint.py:79-150`

---

## 12. Eval 机制

Retrieval eval 使用：

```text
eval query
-> "retrieve tool: ..."
-> T5 first decoder position logits
-> stage-visible atomic logits
-> 按 logits 排序
-> 与 target local index 比较
```

不需要 softmax，因为 softmax 不改变排序。候选工具严格由 checkpoint stage 的 visible IDs 决定。代码位置：`tool_dsi_t5_er/evaluator.py:29-77`。

单正例 rank 定义：

```python
rank = count(logit > target_logit) + 1
```

然后：

```text
R@K    = mean(rank <= K)
MRR    = mean(1 / rank)
NDCG@K = mean(I(rank <= K) / log2(rank + 1))
```

最终乘以 100，以百分数输出。代码位置：`tool_dsi_t5_er/metrics.py:11-31`。

---

## 13. 暂停前结果给出的证据

### 13.1 Training-derived validation

| Epoch | Loss | Retrieval R@1 | Retrieval R@5 | Retrieval MRR | Indexing Acc@1 | Combined |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8.1707 | 0.46 | 1.70 | 1.59 | 4.91 | 3.25 |
| 2 | 5.9044 | **0.72** | **2.72** | **2.29** | 16.68 | 9.48 |
| 3 | 5.4791 | 0.59 | 2.11 | 1.90 | 14.30 | 8.10 |
| 4 | 5.8958 | 0.51 | 2.32 | 1.98 | **18.21** | **10.09** |

这个趋势说明：

1. indexing 记忆明显增强；
2. retrieval 在 epoch 2 后没有继续增强；
3. epoch 4 loss 重新上升；
4. epoch 4 因 indexing 更高而成为 `best_combined`；
5. `best_combined` 不等于 retrieval 最优 checkpoint。

### 13.2 Epoch 4 完整 base eval

```text
samples     = 54,348
candidates  = 11,112
R@1         = 0.94%
R@3         = 2.48%
R@5         = 3.71%
NDCG@5      = 2.33%
MRR         = 3.12%
```

随机期望约为：

```text
random R@1 = 100 / 11112 = 0.0090%
random R@5 = 500 / 11112 = 0.0450%
```

所以模型确实学到了高于随机的映射，但距离可用 retrieval 仍很远。

---

## 14. 为什么 Retrieval 数据差：按证据排序

### 14.1 确定性机制问题：Indexing 过度主导

**证据：** base 每批 21 indexing、11 retrieval；每条 metadata 每 epoch 重复约 38 次。

**影响：** 模型主要优化固定 metadata 的 atomic-ID memorization。Indexing Acc@1 达到 18.21%，而 query R@1 只有 0.94%，与采样偏置完全一致。

**结论：** 这是当前低 retrieval 的第一原因，不是猜测。

### 14.2 确定性目标错位：Indexing 与 Retrieval 缺少显式桥梁

**证据：** 两类样本仅共享 tool ID 和 T5 参数；没有对比 loss、共享 embedding 相似度或 pseudo queries。

**影响：** 记住一段 schema/description 对应哪个随机 ID，不代表模型能把任意自然语言请求映射到该 ID。

**结论：** 当前 indexing 对 query retrieval 的帮助只能依赖 T5 参数共享间接产生，不能保证。

### 14.3 确定性选择偏差：主任务是 Retrieval，但按 Combined 选 checkpoint

**证据：** epoch 2 retrieval MRR=2.29，高于 epoch 4 的 1.98；epoch 4 仍因 indexing Acc@1 更高而被 `best_combined` 选中。

**影响：** 下一阶段继承的 checkpoint 可能不是 retrieval 最优模型。

**结论：** 对以 retrieval 为主结果的 baseline，这个 selection criterion 不匹配主指标。

### 14.4 任务难度：11,112 个无语义 atomic classes

**证据：** base 已经是 11,112-way global CE；ID token 没有名称、类别或 API 语义。

**影响：** T5 预训练不能直接知道 `<tool_08341>` 的含义，每个 ID 决策边界都需要监督学习。

**结论：** 不能把该结果与 50/500 candidates 的 local/mini eval 直接比较。

### 14.5 模型错觉：T5 更大，不代表其预训练更适合检索

**证据：** 当前代码不使用 ToolHCL/LLaMA query encoder，也不使用 sentence embedding。完整 T5 预训练目标是 text-to-text generation。

**影响：** frozen retrieval encoder 已有的语义几何被替换成全参数随机-ID 学习；模型规模更大，但优化问题也更难。

### 14.6 高风险优化设置：全模型 `lr=1e-3 + rho=0.15`

**证据：** 2.33 亿参数全部更新，无 warmup/scheduler/clipping；epoch 4 loss 从 epoch 3 的 5.48 上升到 5.90，retrieval validation 在 epoch 2 后下降。

**影响：** 可能出现 pretrained representation drift、atomic row 校准震荡和 SAM 二次梯度噪声。

**结论：** 尚不能仅凭四个 epoch 证明某一个超参数必然错误，但现有曲线足以将其列为高风险。

### 14.7 结构简化：单 token 输出削弱 T5 decoder 的生成优势

**证据：** decoder sequence length=1；代码承认 decoder self-attention Q/K 梯度为零。

**影响：** 完整 T5 的一部分生成建模能力没有被使用，模型更接近昂贵的一步分类器。

### 14.8 DSI++ 机制缺失：没有 generative memory

**证据：** README 和代码明确不生成 pseudo query。

**影响：** 缺少旧 query 分布扩增，也缺少用文档/tool metadata 生成多样 query 的路径。真实一条-per-tool replay 只能覆盖很小的语言变化。

### 14.9 持续学习阶段额外风险：旧类负梯度远多于旧类正向 replay

**证据：** incremental CE 对所有 visible tools 分类；每批只有 5 条 old retrieval replay，但 current query 会把几乎所有 old tools 当负类。

**影响：** old query logits 容易整体下降，新工具 logits 容易占优；old indexing 保留并不等于 old retrieval 保留。

### 14.10 公平性口径

如果目标是“尊重 DSI 的原始生成检索形式”，使用 T5 是合理的。如果目标是“与 ToolHCL 仅比较 continual mechanism，并严格控制相同 encoder representation”，当前实现则不满足，因为它明确没有使用 ToolHCL encoder。

这两种公平性定义不能混为一谈：

```text
方法忠实性公平：允许 DSI 使用其原生 T5 结构
表征控制公平：要求 DSI 与 ToolHCL 使用同一 encoder
```

当前实现优先选择前者。

---

## 15. 当前没有证据支持的问题

以下问题已经通过源码检查或暂停前只读 eval 基本排除，不能作为低准确率的主要解释：

| 怀疑 | 当前证据 |
|---|---|
| target ID 完全错位 | global ID、stage mapping、candidate membership 均有硬检查 |
| eval 只在当前 task candidates 上 | global eval 使用 checkpoint-stage visible IDs |
| future tools 混入 base loss | visible atomic-token index-select 排除了 future rows |
| R@K 计算顺序错误 | rank、R@K、MRR、NDCG 使用同一 logits 排序 |
| 大量 query 被 128 token 截断 | 已观测 base eval 截断率约 0.48%，不足以解释整体低结果 |
| train/eval 重复抬高了全部结果 | 原始数据存在少量重复，但去除后估算指标几乎不变 |
| 模型完全无法拟合 | 仓库有 128-row overfit 和 full-gradient diagnostics；正式训练也显著高于随机 |

---

## 16. 在重新训练前最值得执行的诊断

以下顺序可以定位问题，不需要先完成 base->task3 全量训练。

### 16.1 用同一完整 base eval 比较 epoch 2 与 epoch 4

目的：验证 `best_retrieval` 是否明显优于 `best_combined`。如果成立，首先说明 checkpoint selection 错配，而不是模型完全没学会。

### 16.2 分开记录 retrieval/indexing train loss 和 accuracy

当前 epoch history 只记录混合 loss。建议至少诊断：

```text
loss_index_current
loss_retrieval_current
Acc_index_current
R1_retrieval_current
```

如果 indexing loss 快速下降、retrieval loss 长期停滞，就能直接确认 batch/objective imbalance。

### 16.3 记录 atomic logit 分布

分别统计：

```text
target logit
top negative logit
old/new atomic row norm
normal vocabulary row norm
prediction tool frequency
```

可判断问题来自 representation、输出 row scale，还是少数工具 dominance。

### 16.4 检查 SAM 两次 forward 的随机一致性

在固定小 batch 上比较：

```text
same samples + independent dropout
same samples + restored RNG/dropout mask
```

如果 second loss/gradient 差异很大，当前 SAM 实际受到明显随机噪声干扰。

### 16.5 用很短的受控训练验证采样比例

无需做论文消融，只需在同一小数据诊断中比较 retrieval 是否能学会：

```text
current 21 indexing : 11 retrieval
versus retrieval-dominant diagnostic batch
```

该测试用于定位，不应直接作为正式结果。

---

## 17. 最终判断

当前代码的数据流、global-ID mapping、visible mask 和 CE 形式总体自洽，暂时没有发现一个能单独解释低准确率的“标签完全错位”式严重 bug。

实验数据差的核心是 **训练目标和主评估目标不匹配**：

```text
训练主要重复 tool metadata -> atomic ID
主评估却要求自然语言 query -> atomic ID
```

同时，模型使用 13,035 个无语义 atomic classes、完整 T5 全参数更新、固定大学习率和较大 SAM rho；checkpoint 又被 indexing 指标主导。结果表现为 indexing 记忆上升而 retrieval 泛化长期很低，这是当前机制的自然产物。

在恢复正式训练前，优先级应是：

1. 先比较 epoch 2 `best_retrieval` 与 epoch 4 `best_combined` 的完整 base eval；
2. 将 checkpoint selection 与主 retrieval 指标对齐；
3. 重新审视 indexing/retrieval 采样权重；
4. 验证全模型 `lr=1e-3`、`rho=0.15` 与 dropout 下 SAM 的稳定性；
5. 明确论文对比采用“DSI 原生 T5 公平”还是“相同 ToolHCL encoder 公平”的口径。

只有完成这些诊断后，继续跑 task1-task3 才有意义；否则增量阶段会在一个 base retrieval 尚未学好的 checkpoint 上继续累积遗忘。
