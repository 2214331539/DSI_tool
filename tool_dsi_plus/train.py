import argparse
import csv
import hashlib
import os
import shutil
import time
from collections import Counter
from typing import Any, Dict, Iterable, List, Sequence

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from .data import (
    DSIPlusDataset,
    build_eval_retrieval_samples,
    build_indexing_samples,
    build_retrieval_samples,
    collate_dsi_plus_batch,
    load_or_create_split,
)
from .eval import candidate_ids_for_mode, run_indexing_evaluation, run_retrieval_evaluation, topk_task_distribution
from .encoders import encoder_cache_signature
from .metrics import format_metrics, merge_metric_batches, ranking_metrics
from .model import (
    DSIPlusToolModel,
    build_model,
    checkpoint_config,
    dsi_plus_loss,
    load_checkpoint_model,
    save_checkpoint,
)
from .replay import build_replay_pool, mix_current_and_replay
from .sam import SAM
from .utils import (
    STAGES,
    append_metrics,
    build_continual_summary,
    check_stage,
    current_task_tool_ids,
    default_metrics_path,
    default_output_dir,
    default_split_path,
    ensure_dir,
    load_json,
    previous_visible_tool_ids,
    print_json,
    resolve_device,
    save_json,
    set_seed,
    stage_index,
    variant_name,
    visible_tool_ids,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the DSI++-Tool baseline.")
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--ckpt", default=None, help="Previous-stage checkpoint for incremental training.")
    parser.add_argument("--mini_subset", action="store_true")
    parser.add_argument("--full_data", action="store_true")
    parser.add_argument("--max_base_tools", type=int, default=500)
    parser.add_argument("--max_incremental_tools", type=int, default=50)
    parser.add_argument("--max_train_samples_per_tool", type=int, default=5)
    parser.add_argument("--max_eval_samples_per_tool", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split_path", default=None)
    parser.add_argument("--mapping_path", default=None)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--metrics_path", default=None)
    parser.add_argument("--save_path", default=None)

    parser.add_argument(
        "--encoder_backend",
        default=None,
        choices=["toolhcl"],
    )
    parser.add_argument("--encoder_model", default="auto")
    parser.add_argument("--encoder_model_path", default=None)
    parser.add_argument(
        "--toolhcl_query_proj_ckpt",
        default=None,
        help="Optional ToolHCL checkpoint containing query_proj_state_dict.",
    )
    parser.add_argument("--llm_pooling", default="embedding_only", choices=["embedding_only", "transformer_layer"])
    parser.add_argument("--hidden_dim", type=int, default=384)
    parser.add_argument("--encoder_max_length", type=int, default=512)
    parser.add_argument(
        "--normalize_embeddings",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply parameter-free LayerNorm to frozen 384-d embeddings before the classifier.",
    )
    parser.add_argument(
        "--filter_eval_train_overlap",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Remove eval queries that occur verbatim in the same stage's training split.",
    )

    parser.add_argument("--use_indexing_task", action="store_true")
    parser.add_argument("--replay", dest="replay", action="store_true", default=None)
    parser.add_argument("--no_replay", dest="replay", action="store_false")
    parser.add_argument("--replay_ratio", type=float, default=0.25)
    parser.add_argument("--max_replay_samples_per_task", type=int, default=500)
    parser.add_argument("--replay_indexing_ratio", type=float, default=0.5)
    parser.add_argument("--replay_retrieval_ratio", type=float, default=0.5)
    parser.add_argument(
        "--replay_samples_per_tool",
        type=int,
        default=0,
        help="When positive, retain this many old retrieval samples per old tool.",
    )
    parser.add_argument(
        "--base_replay_samples_per_tool",
        type=int,
        default=None,
        help="Optional override for replay samples per base tool.",
    )
    parser.add_argument(
        "--incremental_replay_samples_per_tool",
        type=int,
        default=None,
        help="Optional override for replay samples per old incremental-task tool.",
    )
    parser.add_argument(
        "--use_full_replay_pool",
        action="store_true",
        help="Use the complete stratified replay pool instead of ratio-based resampling.",
    )
    parser.add_argument(
        "--balance_replay_tasks",
        action="store_true",
        help="Split the requested replay count equally across old task buffers.",
    )
    parser.add_argument(
        "--replay_resample_each_epoch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Draw a new deterministic replay subset from the fixed buffer every epoch.",
    )
    parser.add_argument(
        "--index_all_visible_tools",
        action="store_true",
        help="Continually index one metadata sample for every visible old and new tool.",
    )
    parser.add_argument(
        "--reinitialize_new_tool_rows",
        action="store_true",
        help="Freshly initialize classifier rows when their tools first become visible.",
    )

    parser.add_argument("--alpha_retrieval", type=float, default=1.0)
    parser.add_argument("--alpha_indexing", type=float, default=1.0)
    parser.add_argument("--alpha_replay", type=float, default=1.0)

    parser.add_argument("--optimizer", choices=["adamw", "sam"], default="sam")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--min_epochs", type=int, default=None)
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--early_stop_after_min_epochs", action="store_true")
    parser.add_argument("--loss_patience", type=int, default=5)
    parser.add_argument("--loss_min_delta", type=float, default=0.001)
    parser.add_argument(
        "--best_eval_each_epoch",
        action="store_true",
        help="Evaluate current-task global R@5 after every epoch and save best checkpoints.",
    )
    parser.add_argument(
        "--select_best_checkpoint",
        action="store_true",
        help="Write the official stage checkpoint from the best current-task R@5 checkpoint.",
    )
    parser.add_argument(
        "--cache_encoder_embeddings",
        action="store_true",
        help="Precompute frozen ToolHCL encoder embeddings once per stage and train the classifier on cached tensors.",
    )
    parser.add_argument("--embedding_cache_dir", default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--rho", type=float, default=0.05)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--topk_distribution_max_samples", type=int, default=2000)
    return parser.parse_args()


def normalize_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.mini_subset and args.full_data:
        raise ValueError("Choose only one of --mini_subset or --full_data.")
    args.encoder_backend_override = args.encoder_backend is not None
    if args.replay is None:
        args.replay = True
    if not args.full_data:
        args.mini_subset = True
    if args.full_data:
        args.max_base_tools = 0
        args.max_incremental_tools = 0
        args.max_train_samples_per_tool = 0
        args.max_eval_samples_per_tool = 0
    if args.encoder_model_path:
        args.encoder_model = args.encoder_model_path
    if args.encoder_backend is None:
        args.encoder_backend = "toolhcl"
    if args.full_data and args.encoder_backend == "toolhcl" and not args.toolhcl_query_proj_ckpt:
        raise ValueError(
            "Formal full-data ToolHCL comparisons require --toolhcl_query_proj_ckpt so the exact "
            "frozen ToolHCL representation is shared."
        )
    if args.learning_rate is not None:
        args.lr = args.learning_rate
    if args.min_epochs is None:
        args.min_epochs = args.epochs
    if args.max_epochs is None:
        args.max_epochs = args.epochs
    if args.min_epochs < 1 or args.max_epochs < 1:
        raise ValueError("--min_epochs and --max_epochs must be positive.")
    if args.max_epochs < args.min_epochs:
        raise ValueError("--max_epochs must be >= --min_epochs.")
    args.epochs = args.max_epochs if args.early_stop_after_min_epochs else args.epochs
    if args.split_path is None:
        args.split_path = default_split_path(args.seed, args.mini_subset)
    if args.output_dir is None:
        args.output_dir = default_output_dir(
            use_indexing_task=args.use_indexing_task,
            optimizer=args.optimizer,
            replay=args.replay,
        )
    if args.metrics_path is None:
        args.metrics_path = default_metrics_path(
            use_indexing_task=args.use_indexing_task,
            optimizer=args.optimizer,
            replay=args.replay,
        )
    return args


def _build_current_samples(args: argparse.Namespace, mapping: Dict[str, Any]) -> Dict[str, Any]:
    retrieval_samples = build_retrieval_samples(
        stage=args.stage,
        split="train",
        mapping=mapping,
        data_root=args.data_root,
        max_samples_per_tool=args.max_train_samples_per_tool,
        seed=args.seed,
    )
    indexing_by_task: Dict[str, int] = {}
    indexing_samples: List[Dict[str, Any]] = []
    if args.use_indexing_task:
        indexing_stages = (
            STAGES[: stage_index(args.stage) + 1]
            if args.index_all_visible_tools
            else [args.stage]
        )
        for indexing_stage in indexing_stages:
            rows = build_indexing_samples(
                stage=indexing_stage,
                mapping=mapping,
                data_root=args.data_root,
            )
            indexing_samples.extend(rows)
            indexing_by_task[indexing_stage] = len(rows)
    current_samples = retrieval_samples + indexing_samples
    return {
        "retrieval_samples": retrieval_samples,
        "indexing_samples": indexing_samples,
        "current_samples": current_samples,
        "summary": {
            "retrieval_samples": len(retrieval_samples),
            "indexing_samples": len(indexing_samples),
            "indexing_samples_by_task": indexing_by_task,
            "current_samples": len(current_samples),
        },
    }


def _build_train_samples(args: argparse.Namespace, mapping: Dict[str, Any]) -> Dict[str, Any]:
    current = _build_current_samples(args, mapping)
    replay_pool, replay_summary = build_replay_pool(
        stage=args.stage,
        mapping=mapping,
        data_root=args.data_root,
        max_train_samples_per_tool=args.max_train_samples_per_tool,
        seed=args.seed,
        use_indexing_task=args.use_indexing_task and not args.index_all_visible_tools,
        max_replay_samples_per_task=args.max_replay_samples_per_task,
        replay_retrieval_ratio=args.replay_retrieval_ratio,
        replay_indexing_ratio=args.replay_indexing_ratio,
        replay_samples_per_tool=args.replay_samples_per_tool,
        base_replay_samples_per_tool=args.base_replay_samples_per_tool,
        incremental_replay_samples_per_tool=args.incremental_replay_samples_per_tool,
    ) if args.replay and args.stage != "base" else ([], {"enabled": False, "num_samples": 0, "by_task": {}})

    train_samples, mix_summary = _mix_samples_for_epoch(
        args,
        current_samples=current["current_samples"],
        replay_pool=replay_pool,
        epoch=1,
    )
    old_stages = set(STAGES[: stage_index(args.stage)])
    old_knowledge_samples = [
        item for item in train_samples
        if str(item.get("task_id")) in old_stages
    ]
    old_retrieval_samples = sum(
        str(item.get("sample_type")) == "retrieval"
        for item in old_knowledge_samples
    )
    old_indexing_samples = sum(
        str(item.get("sample_type")) == "indexing"
        for item in old_knowledge_samples
    )
    mix_summary.update(
        {
            "old_knowledge_samples": len(old_knowledge_samples),
            "old_retrieval_samples": old_retrieval_samples,
            "old_indexing_samples": old_indexing_samples,
            "current_stage_samples": len(train_samples) - len(old_knowledge_samples),
            "effective_old_knowledge_ratio": (
                len(old_knowledge_samples) / max(len(train_samples), 1)
            ),
        }
    )
    return {
        **current,
        "replay_pool": replay_pool,
        "train_samples": train_samples,
        "replay_summary": replay_summary,
        "mix_summary": mix_summary,
    }


def _mix_samples_for_epoch(
    args: argparse.Namespace,
    *,
    current_samples: List[Dict[str, Any]],
    replay_pool: List[Dict[str, Any]],
    epoch: int,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    seed = args.seed + stage_index(args.stage) * 100003 + max(int(epoch) - 1, 0) * 1000003
    return mix_current_and_replay(
        current_samples=current_samples,
        replay_pool=replay_pool,
        replay_ratio=args.replay_ratio if args.replay and args.stage != "base" else 0.0,
        seed=seed,
        use_full_replay_pool=args.use_full_replay_pool,
        balance_replay_tasks=args.balance_replay_tasks,
        replay_retrieval_ratio=args.replay_retrieval_ratio,
        replay_indexing_ratio=args.replay_indexing_ratio,
    )


def _build_or_load_model(
    args: argparse.Namespace,
    mapping: Dict[str, Any],
    device: torch.device,
) -> DSIPlusToolModel:
    num_total_tools = int(mapping.get("num_total_tools") or len(mapping["tool_to_id"]))
    if args.ckpt:
        model, ckpt_config, _ = load_checkpoint_model(
            args.ckpt,
            device=device,
            encoder_backend_override=args.encoder_backend if args.encoder_backend_override else None,
            toolhcl_query_proj_ckpt_override=args.toolhcl_query_proj_ckpt,
            encoder_max_length_override=args.encoder_max_length,
        )
        if model.num_tools != num_total_tools:
            raise ValueError(
                f"Checkpoint classifier size ({model.num_tools}) does not match sampled mapping "
                f"num_total_tools ({num_total_tools}). Use the same split_path/mapping_path."
            )
        print(f"[train] loaded checkpoint {args.ckpt} from stage={ckpt_config.get('stage')}")
    else:
        if args.stage != "base":
            print(f"[train] warning: no --ckpt supplied for {args.stage}; initializing from scratch.")
        model = build_model(
            encoder_backend=args.encoder_backend,
            encoder_model=args.encoder_model,
            hidden_dim=args.hidden_dim,
            num_tools=num_total_tools,
            device=device,
            llm_pooling=args.llm_pooling,
            toolhcl_query_proj_ckpt=args.toolhcl_query_proj_ckpt,
            encoder_max_length=args.encoder_max_length,
            normalize_embeddings=args.normalize_embeddings,
        )

    for name, param in model.named_parameters():
        param.requires_grad = not name.startswith("encoder.")
    return model


def _parameter_trainability(model: DSIPlusToolModel) -> Dict[str, Any]:
    trainable_names: List[str] = []
    trainable_params = 0
    frozen_params = 0
    for name, param in model.named_parameters():
        count = int(param.numel())
        if param.requires_grad:
            trainable_names.append(name)
            trainable_params += count
        else:
            frozen_params += count
    return {
        "trainable_names": trainable_names,
        "trainable_parameter_count": trainable_params,
        "frozen_parameter_count": frozen_params,
    }


@torch.no_grad()
def _reinitialize_classifier_rows(
    model: DSIPlusToolModel,
    row_ids: Sequence[int],
) -> Dict[str, float]:
    """Activate newly visible atomic IDs with fresh Linear-layer initialization."""
    ids = [int(x) for x in row_ids]
    if not ids:
        return {"num_rows": 0, "weight_norm_mean": 0.0, "bias_mean": 0.0}
    device = model.classifier.weight.device
    dtype = model.classifier.weight.dtype
    bound = 1.0 / float(model.classifier.in_features) ** 0.5
    weights = torch.empty((len(ids), model.classifier.in_features), device=device, dtype=dtype)
    bias = torch.empty((len(ids),), device=device, dtype=dtype)
    weights.uniform_(-bound, bound)
    bias.uniform_(-bound, bound)
    index = torch.tensor(ids, dtype=torch.long, device=device)
    model.classifier.weight.index_copy_(0, index, weights)
    model.classifier.bias.index_copy_(0, index, bias)
    return {
        "num_rows": len(ids),
        "weight_norm_mean": float(weights.norm(dim=1).mean().cpu()),
        "bias_mean": float(bias.mean().cpu()),
    }


def _make_optimizer(args: argparse.Namespace, model: DSIPlusToolModel):
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found. The DSI++ classifier head should be trainable.")
    if args.optimizer == "sam":
        return SAM(
            trainable_params,
            AdamW,
            rho=args.rho,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    return AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)


class EncodedDSIPlusDataset(Dataset):
    def __init__(self, samples: List[Dict[str, Any]], embeddings: torch.Tensor):
        if int(embeddings.shape[0]) != len(samples):
            raise ValueError(f"Embedding rows ({embeddings.shape[0]}) do not match samples ({len(samples)}).")
        self.samples = samples
        self.embeddings = embeddings.cpu().float().contiguous()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = dict(self.samples[idx])
        item["embedding"] = self.embeddings[idx]
        return item


def collate_encoded_dsi_plus_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = collate_dsi_plus_batch(batch)
    out["embedding"] = torch.stack([item["embedding"].float() for item in batch], dim=0)
    return out


def _embedding_cache_path(args: argparse.Namespace, name: str) -> str | None:
    if not args.embedding_cache_dir:
        return None
    ensure_dir(args.embedding_cache_dir)
    safe_name = name.replace("/", "_")
    return os.path.join(
        args.embedding_cache_dir,
        f"{args.stage}_{safe_name}_seed{args.seed}_maxlen{args.encoder_max_length}.pt",
    )


def _shared_eval_embedding_cache_path(args: argparse.Namespace, eval_type: str, eval_task: str) -> str | None:
    if not args.embedding_cache_dir:
        return None
    ensure_dir(args.embedding_cache_dir)
    return os.path.join(
        args.embedding_cache_dir,
        f"{eval_type}_eval_{eval_task}_seed{args.seed}_maxlen{args.encoder_max_length}.pt",
    )


def _sample_fingerprint(samples: Sequence[Dict[str, Any]]) -> str:
    """Fingerprint cache row identity and order, not only its tensor shape."""
    digest = hashlib.sha256()
    for item in samples:
        fields = (
            str(item.get("task_id", "")),
            str(item.get("sample_type", "")),
            "1" if item.get("is_replay", False) else "0",
            str(item.get("target_tool_id", "")),
            str(item.get("input_text", "")),
        )
        for field in fields:
            encoded = field.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
    return digest.hexdigest()


@torch.no_grad()
def _precompute_embeddings(
    *,
    model: DSIPlusToolModel,
    samples: List[Dict[str, Any]],
    batch_size: int,
    device: torch.device,
    cache_path: str | None,
    name: str,
) -> torch.Tensor:
    sample_fingerprint = _sample_fingerprint(samples)
    encoder_signature = encoder_cache_signature(model.encoder)
    if cache_path and os.path.exists(cache_path):
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        embeddings = payload["embeddings"] if isinstance(payload, dict) else payload
        cached_fingerprint = payload.get("sample_fingerprint") if isinstance(payload, dict) else None
        cached_encoder_signature = payload.get("encoder_signature") if isinstance(payload, dict) else None
        if (
            int(embeddings.shape[0]) == len(samples)
            and int(embeddings.shape[1]) == model.hidden_dim
            and cached_fingerprint == sample_fingerprint
            and cached_encoder_signature == encoder_signature
        ):
            print(f"[cache] loaded {name} embeddings {tuple(embeddings.shape)} from {cache_path}")
            return embeddings.float().cpu()
        print(
            f"[cache] ignoring stale {name} cache at {cache_path}: "
            f"shape={tuple(embeddings.shape)} fingerprint_match={cached_fingerprint == sample_fingerprint} "
            f"encoder_match={cached_encoder_signature == encoder_signature}"
        )

    model.eval()
    model.encoder.eval()
    pieces: List[torch.Tensor] = []
    start_time = time.perf_counter()
    total = len(samples)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        texts = [str(item["input_text"]) for item in samples[start:end]]
        embeddings = model.encoder(texts, device=device).detach().cpu().float()
        pieces.append(embeddings)
        if start == 0 or end == total or (end // max(batch_size, 1)) % 500 == 0:
            print(f"[cache] {name}: encoded {end}/{total}")
    out = torch.cat(pieces, dim=0) if pieces else torch.empty((0, model.hidden_dim), dtype=torch.float32)
    seconds = time.perf_counter() - start_time
    print(f"[cache] built {name} embeddings shape={tuple(out.shape)} seconds={seconds:.2f}")
    if cache_path:
        ensure_dir(os.path.dirname(cache_path))
        torch.save(
            {
                "embeddings": out,
                "num_samples": total,
                "hidden_dim": model.hidden_dim,
                "sample_fingerprint": sample_fingerprint,
                "encoder_signature": encoder_signature,
            },
            cache_path,
        )
        print(f"[cache] saved {name} embeddings to {cache_path}")
    return out


@torch.no_grad()
def _evaluate_cached_embeddings(
    *,
    model: DSIPlusToolModel,
    samples: List[Dict[str, Any]],
    embeddings: torch.Tensor,
    candidate_ids: Sequence[int],
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    metric_batches: List[Dict[str, float]] = []
    targets = torch.tensor([int(item["target_tool_id"]) for item in samples], dtype=torch.long)
    for start in range(0, len(samples), batch_size):
        end = min(start + batch_size, len(samples))
        emb = embeddings[start:end].to(device=device, dtype=model.classifier.weight.dtype, non_blocking=True)
        logits = model.classify_embeddings(emb)
        metrics = ranking_metrics(logits, targets[start:end].to(device), candidate_ids, ks=(1, 3, 5))
        metric_batches.append(metrics)
    out = merge_metric_batches(metric_batches)
    out["num_eval_samples"] = len(samples)
    out["num_candidates"] = len(candidate_ids)
    out["eval_type"] = "retrieval"
    return out


def _current_lr(optimizer) -> float:
    base_optimizer = getattr(optimizer, "base_optimizer", optimizer)
    param_groups = getattr(base_optimizer, "param_groups", [])
    if not param_groups:
        return 0.0
    return float(param_groups[0].get("lr", 0.0))


def _loss_for_batch(
    *,
    model: DSIPlusToolModel,
    batch: Dict[str, Any],
    visible_ids: Sequence[int],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, Dict[str, float]]:
    if "embedding" in batch:
        embedding = batch["embedding"].to(device=device, dtype=model.classifier.weight.dtype, non_blocking=True)
        outputs = {
            "logits": model.classify_embeddings(embedding),
            "embedding": embedding,
            "query_embedding": embedding,
        }
    else:
        outputs = model(batch["input_text"])
    return dsi_plus_loss(
        outputs,
        batch["target_tool_id"].to(device),
        visible_ids,
        model.num_tools,
        sample_types=batch["sample_type"],
        is_replay=batch["is_replay"].to(device),
        alpha_retrieval=args.alpha_retrieval,
        alpha_indexing=args.alpha_indexing,
        alpha_replay=args.alpha_replay,
    )


def _train_one_epoch(
    model: DSIPlusToolModel,
    loader: DataLoader,
    optimizer,
    optimizer_type: str,
    visible_ids: Sequence[int],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    sums = {
        "loss": 0.0,
        "loss_ce": 0.0,
        "loss_second": 0.0,
        "loss_retrieval": 0.0,
        "loss_indexing": 0.0,
        "loss_replay": 0.0,
        "loss_current": 0.0,
        "candidate_count_mean": 0.0,
    }
    total = 0
    sample_type_counts: Counter[str] = Counter()
    replay_count = 0
    num_batches = 0
    epoch_start = time.perf_counter()

    for batch in loader:
        num_batches += 1
        batch_size = len(batch["input_text"])
        if optimizer_type == "sam":
            optimizer.zero_grad(set_to_none=True)
            loss, parts = _loss_for_batch(model=model, batch=batch, visible_ids=visible_ids, args=args, device=device)
            loss.backward()
            optimizer.first_step(zero_grad=True)

            loss_second, _ = _loss_for_batch(model=model, batch=batch, visible_ids=visible_ids, args=args, device=device)
            loss_second.backward()
            optimizer.second_step(zero_grad=True)
            parts["loss_second"] = loss_second.detach()
        else:
            optimizer.zero_grad(set_to_none=True)
            loss, parts = _loss_for_batch(model=model, batch=batch, visible_ids=visible_ids, args=args, device=device)
            loss.backward()
            optimizer.step()
            parts["loss_second"] = 0.0

        total += batch_size
        replay_count += int(batch["is_replay"].sum().item())
        sample_type_counts.update(str(x) for x in batch["sample_type"])
        for key in sums:
            value = parts.get(key, 0.0)
            if torch.is_tensor(value):
                value = value.detach()
            sums[key] = sums[key] + value * batch_size

    if total == 0:
        return sums
    epoch_seconds = time.perf_counter() - epoch_start
    averaged = {
        key: float((value / total).item()) if torch.is_tensor(value) else float(value / total)
        for key, value in sums.items()
    }
    averaged["num_samples"] = total
    averaged["num_batches"] = num_batches
    averaged["epoch_seconds"] = epoch_seconds
    averaged["avg_batch_seconds"] = epoch_seconds / max(num_batches, 1)
    averaged["num_replay_samples"] = replay_count
    averaged["replay_ratio_observed"] = replay_count / max(total, 1)
    averaged["retrieval_samples_seen"] = int(sample_type_counts.get("retrieval", 0))
    averaged["indexing_samples_seen"] = int(sample_type_counts.get("indexing", 0))
    return averaged


@torch.no_grad()
def classifier_norm_diagnostics(
    model: DSIPlusToolModel,
    *,
    task_to_tool_ids: Dict[str, List[int]],
    old_tool_ids: Iterable[int],
    new_tool_ids: Iterable[int],
    visible_ids: Iterable[int],
) -> Dict[str, Any]:
    def stats(ids: Iterable[int]) -> Dict[str, float]:
        idx = [int(x) for x in ids]
        if not idx:
            return {
                "num_tools": 0,
                "weight_norm_mean": 0.0,
                "weight_norm_max": 0.0,
                "bias_mean": 0.0,
                "bias_max": 0.0,
                "bias_abs_max": 0.0,
            }
        tensor_idx = torch.tensor(idx, dtype=torch.long, device=model.classifier.weight.device)
        weights = model.classifier.weight.index_select(0, tensor_idx).detach()
        bias = model.classifier.bias.index_select(0, tensor_idx).detach()
        norms = weights.norm(dim=1)
        return {
            "num_tools": len(idx),
            "weight_norm_mean": float(norms.mean().cpu()),
            "weight_norm_max": float(norms.max().cpu()),
            "bias_mean": float(bias.mean().cpu()),
            "bias_max": float(bias.max().cpu()),
            "bias_abs_max": float(bias.abs().max().cpu()),
        }

    return {
        "old_tools": stats(old_tool_ids),
        "new_tools": stats(new_tool_ids),
        "visible_tools": stats(visible_ids),
        "by_task": {stage: stats(task_to_tool_ids.get(stage, [])) for stage in STAGES},
    }


def _post_train_retrieval_eval(
    args: argparse.Namespace,
    model: DSIPlusToolModel,
    mapping: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Dict[str, Any]]:
    eval_results: Dict[str, Dict[str, Any]] = {}
    eval_plan = [(args.stage, "local"), (args.stage, "global")]
    for prior in STAGES[: stage_index(args.stage)]:
        eval_plan.append((prior, "global"))

    cached_samples: Dict[str, List[Dict[str, Any]]] = {}
    cached_embeddings: Dict[str, torch.Tensor] = {}
    for eval_task, mode in eval_plan:
        key = f"{eval_task}_{mode}"
        try:
            start = time.perf_counter()
            if args.cache_encoder_embeddings:
                if eval_task not in cached_samples:
                    cached_samples[eval_task] = build_eval_retrieval_samples(
                        eval_task=eval_task,
                        mapping=mapping,
                        data_root=args.data_root,
                        max_eval_samples_per_tool=args.max_eval_samples_per_tool,
                        seed=args.seed,
                        filter_train_overlap=args.filter_eval_train_overlap,
                    )
                    cached_embeddings[eval_task] = _precompute_embeddings(
                        model=model,
                        samples=cached_samples[eval_task],
                        batch_size=args.batch_size,
                        device=device,
                        cache_path=_shared_eval_embedding_cache_path(args, "retrieval", eval_task),
                        name=f"retrieval_eval/{eval_task}",
                    )
                candidates = candidate_ids_for_mode(
                    mode=mode,
                    checkpoint_stage=args.stage,
                    eval_task=eval_task,
                    mapping=mapping,
                )
                metrics = _evaluate_cached_embeddings(
                    model=model,
                    samples=cached_samples[eval_task],
                    embeddings=cached_embeddings[eval_task],
                    candidate_ids=candidates,
                    batch_size=args.batch_size,
                    device=device,
                )
            else:
                metrics = run_retrieval_evaluation(
                    model=model,
                    checkpoint_stage=args.stage,
                    eval_task=eval_task,
                    mode=mode,
                    mapping=mapping,
                    data_root=args.data_root,
                    max_eval_samples_per_tool=args.max_eval_samples_per_tool,
                    seed=args.seed,
                    batch_size=args.batch_size,
                    device=device,
                    filter_train_overlap=args.filter_eval_train_overlap,
                )
            metrics["eval_seconds"] = time.perf_counter() - start
            eval_results[key] = metrics
            print(
                f"[eval:{key}] {format_metrics(metrics)} candidates={metrics['num_candidates']} "
                f"seconds={metrics['eval_seconds']:.2f}"
            )
        except FileNotFoundError as exc:
            eval_results[key] = {"error": str(exc), "valid_samples": 0}
            print(f"[eval:{key}] skipped: {exc}")
    return eval_results


def _post_train_indexing_eval(
    args: argparse.Namespace,
    model: DSIPlusToolModel,
    mapping: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Dict[str, Any]]:
    if not args.use_indexing_task:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for eval_task in STAGES[: stage_index(args.stage) + 1]:
        key = f"{eval_task}_global_indexing"
        start = time.perf_counter()
        if args.cache_encoder_embeddings:
            samples = build_indexing_samples(stage=eval_task, mapping=mapping, data_root=args.data_root)
            embeddings = _precompute_embeddings(
                model=model,
                samples=samples,
                batch_size=args.batch_size,
                device=device,
                cache_path=_shared_eval_embedding_cache_path(args, "indexing", eval_task),
                name=f"indexing_eval/{eval_task}",
            )
            candidates = candidate_ids_for_mode(
                mode="global",
                checkpoint_stage=args.stage,
                eval_task=eval_task,
                mapping=mapping,
            )
            metrics = _evaluate_cached_embeddings(
                model=model,
                samples=samples,
                embeddings=embeddings,
                candidate_ids=candidates,
                batch_size=args.batch_size,
                device=device,
            )
            metrics["indexing_accuracy"] = float(metrics.get("recall@1", 0.0))
            metrics["eval_type"] = "indexing"
        else:
            metrics = run_indexing_evaluation(
                model=model,
                checkpoint_stage=args.stage,
                eval_task=eval_task,
                mode="global",
                mapping=mapping,
                data_root=args.data_root,
                batch_size=args.batch_size,
                device=device,
            )
        metrics["eval_seconds"] = time.perf_counter() - start
        out[key] = metrics
        print(
            f"[indexing:{key}] acc={metrics.get('indexing_accuracy', 0.0):.2f} "
            f"valid={metrics.get('valid_samples', 0)} candidates={metrics.get('num_candidates', 0)} "
            f"seconds={metrics['eval_seconds']:.2f}"
        )
    return out


def _topk_distribution_diagnostic(
    args: argparse.Namespace,
    model: DSIPlusToolModel,
    mapping: Dict[str, Any],
    visible_ids: Sequence[int],
    device: torch.device,
) -> Dict[str, Any]:
    samples: List[Dict[str, Any]] = []
    for eval_task in STAGES[: stage_index(args.stage) + 1]:
        samples.extend(
            build_eval_retrieval_samples(
                eval_task=eval_task,
                mapping=mapping,
                data_root=args.data_root,
                max_eval_samples_per_tool=args.max_eval_samples_per_tool,
                seed=args.seed + stage_index(eval_task) * 1777,
                filter_train_overlap=args.filter_eval_train_overlap,
            )
        )
    return topk_task_distribution(
        model=model,
        samples=samples,
        candidate_tool_ids=visible_ids,
        mapping=mapping,
        batch_size=args.batch_size,
        device=device,
        k=5,
        max_samples=args.topk_distribution_max_samples,
        seed=args.seed + stage_index(args.stage) * 2917,
    )


def _args_config(args: argparse.Namespace) -> Dict[str, Any]:
    keys = [
        "stage",
        "ckpt",
        "mini_subset",
        "full_data",
        "max_base_tools",
        "max_incremental_tools",
        "max_train_samples_per_tool",
        "max_eval_samples_per_tool",
        "seed",
        "split_path",
        "mapping_path",
        "data_root",
        "encoder_backend",
        "encoder_model",
        "toolhcl_query_proj_ckpt",
        "llm_pooling",
        "hidden_dim",
        "encoder_max_length",
        "normalize_embeddings",
        "filter_eval_train_overlap",
        "use_indexing_task",
        "replay",
        "replay_ratio",
        "max_replay_samples_per_task",
        "replay_indexing_ratio",
        "replay_retrieval_ratio",
        "replay_samples_per_tool",
        "base_replay_samples_per_tool",
        "incremental_replay_samples_per_tool",
        "use_full_replay_pool",
        "balance_replay_tasks",
        "replay_resample_each_epoch",
        "index_all_visible_tools",
        "reinitialize_new_tool_rows",
        "alpha_retrieval",
        "alpha_indexing",
        "alpha_replay",
        "optimizer",
        "epochs",
        "min_epochs",
        "max_epochs",
        "early_stop_after_min_epochs",
        "loss_patience",
        "loss_min_delta",
        "best_eval_each_epoch",
        "select_best_checkpoint",
        "cache_encoder_embeddings",
        "embedding_cache_dir",
        "batch_size",
        "lr",
        "weight_decay",
        "rho",
        "device",
    ]
    return {key: getattr(args, key) for key in keys if hasattr(args, key)}


def _metric_row(
    *,
    checkpoint_stage: str,
    eval_task: str,
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "checkpoint_stage": checkpoint_stage,
        "eval_task": eval_task,
        "candidates": int(metrics.get("num_candidates", 0)),
        "valid_samples": int(metrics.get("valid_samples", 0)),
        "Recall@1": float(metrics.get("recall@1", 0.0)),
        "Recall@3": float(metrics.get("recall@3", 0.0)),
        "Recall@5": float(metrics.get("recall@5", 0.0)),
        "NDCG@1": float(metrics.get("ndcg@1", 0.0)),
        "NDCG@3": float(metrics.get("ndcg@3", 0.0)),
        "NDCG@5": float(metrics.get("ndcg@5", 0.0)),
        "MRR": float(metrics.get("mrr", 0.0)),
    }


def _build_summary_tables(metrics_payload: Dict[str, Any]) -> Dict[str, Any]:
    current_task_global_eval: List[Dict[str, Any]] = []
    all_seen_global_eval_by_checkpoint: List[Dict[str, Any]] = []
    current_task_local_eval: List[Dict[str, Any]] = []
    indexing_accuracy_by_checkpoint: List[Dict[str, Any]] = []
    classifier_norm_by_checkpoint: Dict[str, Any] = {}
    topk_task_distribution: Dict[str, Any] = {}

    for stage in STAGES:
        payload = metrics_payload.get(stage)
        if not isinstance(payload, dict):
            continue
        evals = payload.get("eval", {})
        current_global = evals.get(f"{stage}_global")
        if isinstance(current_global, dict):
            current_task_global_eval.append(
                _metric_row(checkpoint_stage=stage, eval_task=stage, metrics=current_global)
            )
        current_local = evals.get(f"{stage}_local")
        if isinstance(current_local, dict):
            current_task_local_eval.append(
                _metric_row(checkpoint_stage=stage, eval_task=stage, metrics=current_local)
            )
        for eval_task in STAGES[: stage_index(stage) + 1]:
            metrics = evals.get(f"{eval_task}_global")
            if isinstance(metrics, dict):
                all_seen_global_eval_by_checkpoint.append(
                    _metric_row(checkpoint_stage=stage, eval_task=eval_task, metrics=metrics)
                )

        diagnostics = payload.get("diagnostics", {})
        idx_eval = diagnostics.get("indexing_eval", {}) if isinstance(diagnostics, dict) else {}
        for key, value in sorted(idx_eval.items()):
            if not isinstance(value, dict):
                continue
            eval_task = key.replace("_global_indexing", "")
            indexing_accuracy_by_checkpoint.append(
                {
                    "checkpoint_stage": stage,
                    "eval_task": eval_task,
                    "indexing_accuracy": float(value.get("indexing_accuracy", value.get("recall@1", 0.0))),
                    "valid_samples": int(value.get("valid_samples", 0)),
                    "candidates": int(value.get("num_candidates", 0)),
                }
            )
        classifier_norm_by_checkpoint[stage] = diagnostics.get("classifier_norm", {})
        topk_task_distribution[stage] = diagnostics.get("topk_task_distribution", {})

    final_stage = STAGES[-1]
    final_stage_global_eval = [
        {
            key: value
            for key, value in row.items()
            if key != "checkpoint_stage"
        }
        for row in all_seen_global_eval_by_checkpoint
        if row.get("checkpoint_stage") == final_stage
    ]

    forgetting_metrics: Dict[str, Any] = {}
    task_best: Dict[str, Dict[str, Any]] = {}
    task_final: Dict[str, Dict[str, Any]] = {}
    for row in current_task_global_eval:
        task_best[str(row["eval_task"])] = row
    for row in final_stage_global_eval:
        task_final[str(row["eval_task"])] = row
    for task, learned in task_best.items():
        final = task_final.get(task)
        if not final:
            continue
        forgetting_metrics[task] = {
            "Recall@1_drop": float(learned.get("Recall@1", 0.0)) - float(final.get("Recall@1", 0.0)),
            "Recall@5_drop": float(learned.get("Recall@5", 0.0)) - float(final.get("Recall@5", 0.0)),
            "MRR_drop": float(learned.get("MRR", 0.0)) - float(final.get("MRR", 0.0)),
        }

    return {
        "current_task_global_eval": current_task_global_eval,
        "all_seen_global_eval_by_checkpoint": all_seen_global_eval_by_checkpoint,
        f"final_{final_stage}_global_eval": final_stage_global_eval,
        "current_task_local_eval": current_task_local_eval,
        "indexing_accuracy_by_checkpoint": indexing_accuracy_by_checkpoint,
        "classifier_norm_by_checkpoint": classifier_norm_by_checkpoint,
        "topk_task_distribution": topk_task_distribution,
        "forgetting_metrics": forgetting_metrics,
    }


def _refresh_summary_tables(metrics_path: str) -> None:
    if not os.path.exists(metrics_path):
        return
    payload = load_json(metrics_path)
    if not isinstance(payload, dict):
        return
    payload["summary_tables"] = _build_summary_tables(payload)
    save_json(payload, metrics_path)


def _verify_checkpoint(path: str, expected_num_tools: int) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint was not written: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model_state", {})
    weight = state.get("classifier.weight")
    bias = state.get("classifier.bias")
    if weight is None or bias is None:
        raise ValueError(f"Checkpoint {path} is missing classifier weights.")
    if int(weight.shape[0]) != int(expected_num_tools) or int(bias.shape[0]) != int(expected_num_tools):
        raise ValueError(
            f"Checkpoint classifier rows mismatch: weight={tuple(weight.shape)} "
            f"bias={tuple(bias.shape)} expected_num_tools={expected_num_tools}"
        )
    return {
        "path": path,
        "exists": True,
        "classifier_weight_shape": list(weight.shape),
        "classifier_bias_shape": list(bias.shape),
        "num_tools": int(weight.shape[0]),
    }


def _metrics_dir(metrics_path: str) -> str:
    directory = os.path.dirname(os.path.abspath(metrics_path))
    ensure_dir(directory)
    return directory


def _append_csv(path: str, rows: List[Dict[str, Any]], fields: List[str]) -> None:
    if not rows:
        return
    ensure_dir(os.path.dirname(path))
    write_header = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _write_stage_loss_csv(metrics_path: str, stage: str, epoch_logs: List[Dict[str, Any]]) -> str:
    rows: List[Dict[str, Any]] = []
    for index, metrics in enumerate(epoch_logs, start=1):
        rows.append(
            {
                "stage": stage,
                "epoch": index,
                "loss": metrics.get("loss", 0.0),
                "loss_ce": metrics.get("loss_ce", 0.0),
                "loss_second": metrics.get("loss_second", 0.0),
                "loss_retrieval": metrics.get("loss_retrieval", 0.0),
                "loss_indexing": metrics.get("loss_indexing", 0.0),
                "loss_replay": metrics.get("loss_replay", 0.0),
                "loss_current": metrics.get("loss_current", 0.0),
                "current_global_R@5": metrics.get("current_global_R@5", ""),
                "learning_rate": metrics.get("learning_rate", 0.0),
                "num_samples": metrics.get("num_samples", 0),
                "num_batches": metrics.get("num_batches", 0),
                "epoch_seconds": metrics.get("epoch_seconds", 0.0),
                "avg_batch_seconds": metrics.get("avg_batch_seconds", 0.0),
                "num_replay_samples": metrics.get("num_replay_samples", 0),
                "replay_ratio_observed": metrics.get("replay_ratio_observed", 0.0),
            }
        )
    path = os.path.join(_metrics_dir(metrics_path), "loss_curve.csv")
    _append_csv(
        path,
        rows,
        [
            "stage",
            "epoch",
            "loss",
            "loss_ce",
            "loss_second",
            "loss_retrieval",
            "loss_indexing",
            "loss_replay",
            "loss_current",
            "current_global_R@5",
            "learning_rate",
            "num_samples",
            "num_batches",
            "epoch_seconds",
            "avg_batch_seconds",
            "num_replay_samples",
            "replay_ratio_observed",
        ],
    )
    return path


def _write_stage_time_csv(metrics_path: str, row: Dict[str, Any]) -> str:
    path = os.path.join(_metrics_dir(metrics_path), "training_time.csv")
    _append_csv(
        path,
        [row],
        [
            "stage",
            "epochs_completed",
            "stopped_early",
            "stop_reason",
            "training_seconds",
            "indexing_eval_seconds",
            "topk_distribution_seconds",
            "retrieval_eval_seconds",
            "stage_total_seconds",
            "num_train_samples",
            "num_batches",
        ],
    )
    return path


def _write_replay_csv(metrics_path: str, stage: str, replay_summary: Dict[str, Any], mix_summary: Dict[str, Any]) -> str:
    rows: List[Dict[str, Any]] = []
    by_task = replay_summary.get("by_task", {}) if isinstance(replay_summary, dict) else {}
    if isinstance(by_task, dict) and by_task:
        sampled_by_task = mix_summary.get("sampled_replay_by_task", {})
        for source_task, summary in by_task.items():
            if not isinstance(summary, dict):
                continue
            rows.append(
                {
                    "stage": stage,
                    "source_task": source_task,
                    "retrieval_available": summary.get("retrieval_available", 0),
                    "indexing_available": summary.get("indexing_available", 0),
                    "retrieval_kept": summary.get("retrieval_kept", 0),
                    "indexing_kept": summary.get("indexing_kept", 0),
                    "total_kept": summary.get("total_kept", 0),
                    "samples_per_tool_requested": summary.get("samples_per_tool_requested", 0),
                    "sampled_replay_for_source_task": sampled_by_task.get(source_task, 0),
                    "sampled_replay_samples": mix_summary.get("sampled_replay_samples", 0),
                    "replay_mix_strategy": mix_summary.get("replay_mix_strategy", "unknown"),
                    "effective_replay_ratio": mix_summary.get("effective_replay_ratio", 0.0),
                    "old_retrieval_samples": mix_summary.get("old_retrieval_samples", 0),
                    "old_indexing_samples": mix_summary.get("old_indexing_samples", 0),
                    "old_knowledge_samples": mix_summary.get("old_knowledge_samples", 0),
                    "current_stage_samples": mix_summary.get("current_stage_samples", 0),
                    "effective_old_knowledge_ratio": mix_summary.get("effective_old_knowledge_ratio", 0.0),
                }
            )
    else:
        rows.append(
            {
                "stage": stage,
                "source_task": "",
                "retrieval_available": 0,
                "indexing_available": 0,
                "retrieval_kept": 0,
                "indexing_kept": 0,
                "total_kept": 0,
                "samples_per_tool_requested": 0,
                "sampled_replay_for_source_task": 0,
                "sampled_replay_samples": mix_summary.get("sampled_replay_samples", 0),
                "replay_mix_strategy": mix_summary.get("replay_mix_strategy", "none"),
                "effective_replay_ratio": mix_summary.get("effective_replay_ratio", 0.0),
                "old_retrieval_samples": mix_summary.get("old_retrieval_samples", 0),
                "old_indexing_samples": mix_summary.get("old_indexing_samples", 0),
                "old_knowledge_samples": mix_summary.get("old_knowledge_samples", 0),
                "current_stage_samples": mix_summary.get("current_stage_samples", 0),
                "effective_old_knowledge_ratio": mix_summary.get("effective_old_knowledge_ratio", 0.0),
            }
        )
    path = os.path.join(_metrics_dir(metrics_path), "replay_summary.csv")
    _append_csv(
        path,
        rows,
        [
            "stage",
            "source_task",
            "retrieval_available",
            "indexing_available",
            "retrieval_kept",
            "indexing_kept",
            "total_kept",
            "samples_per_tool_requested",
            "sampled_replay_for_source_task",
            "sampled_replay_samples",
            "replay_mix_strategy",
            "effective_replay_ratio",
            "old_retrieval_samples",
            "old_indexing_samples",
            "old_knowledge_samples",
            "current_stage_samples",
            "effective_old_knowledge_ratio",
        ],
    )
    return path


def _write_classifier_norm_csv(metrics_path: str, stage: str, norm_diag: Dict[str, Any]) -> str:
    rows: List[Dict[str, Any]] = []
    for group, stats in norm_diag.items():
        if group == "by_task" and isinstance(stats, dict):
            for task, task_stats in stats.items():
                if isinstance(task_stats, dict):
                    rows.append({"stage": stage, "group": f"task:{task}", **task_stats})
        elif isinstance(stats, dict):
            rows.append({"stage": stage, "group": str(group), **stats})
    path = os.path.join(_metrics_dir(metrics_path), "classifier_norm.csv")
    _append_csv(
        path,
        rows,
        [
            "stage",
            "group",
            "num_tools",
            "weight_norm_mean",
            "weight_norm_max",
            "bias_mean",
            "bias_max",
            "bias_abs_max",
        ],
    )
    return path


def _write_topk_distribution_csv(metrics_path: str, stage: str, topk: Dict[str, Any]) -> str:
    rows = [
        {
            "stage": stage,
            "task": task,
            "count": count,
            "percent": topk.get("task_percent", {}).get(task, 0.0),
            "k": topk.get("k", 0),
            "num_samples": topk.get("num_samples", 0),
            "num_candidates": topk.get("num_candidates", 0),
        }
        for task, count in sorted((topk.get("task_counts") or {}).items())
    ]
    path = os.path.join(_metrics_dir(metrics_path), "topk_task_distribution.csv")
    _append_csv(
        path,
        rows,
        ["stage", "task", "count", "percent", "k", "num_samples", "num_candidates"],
    )
    return path


def _loss_converged(epoch_logs: List[Dict[str, Any]], *, patience: int, min_delta: float) -> bool:
    if patience <= 0 or len(epoch_logs) < patience + 1:
        return False
    window = [float(item.get("loss", 0.0)) for item in epoch_logs[-(patience + 1) :]]
    relative_improvements = []
    for previous, current in zip(window, window[1:]):
        denom = max(abs(previous), 1e-12)
        relative_improvements.append(max(previous - current, 0.0) / denom)
    return all(value < float(min_delta) for value in relative_improvements)


def _save_training_checkpoint(
    path: str,
    *,
    model: DSIPlusToolModel,
    args: argparse.Namespace,
    mapping_path: str,
    split: Dict[str, Any],
    visible_ids: Sequence[int],
    current_ids: Sequence[int],
    epoch_logs: List[Dict[str, Any]],
    sample_payload: Dict[str, Any],
    best_selection: Dict[str, Any],
) -> None:
    ensure_dir(os.path.dirname(path))
    config = checkpoint_config(
        model,
        stage=args.stage,
        encoder_backend=args.encoder_backend,
        encoder_model=args.encoder_model,
        llm_pooling=args.llm_pooling,
        split_path=args.split_path,
        mapping_path=mapping_path,
        optimizer=args.optimizer,
        use_indexing_task=args.use_indexing_task,
        replay=args.replay,
        toolhcl_query_proj_ckpt=args.toolhcl_query_proj_ckpt,
        encoder_max_length=args.encoder_max_length,
    )
    save_checkpoint(
        path,
        model,
        config,
        extra={
            "train_epochs": list(epoch_logs),
            "split": split,
            "visible_tool_ids": list(visible_ids),
            "current_task_tool_ids": list(current_ids),
            "replay_summary": sample_payload["replay_summary"],
            "mix_summary": sample_payload["mix_summary"],
            "best_selection": dict(best_selection),
        },
    )


def main() -> None:
    stage_start = time.perf_counter()
    args = normalize_args(parse_args())
    args.stage = check_stage(args.stage)

    set_seed(args.seed)
    device = resolve_device(args.device)
    ensure_dir(args.output_dir)

    split, mapping, mapping_path = load_or_create_split(
        split_path=args.split_path,
        mapping_path=args.mapping_path,
        seed=args.seed,
        data_root=args.data_root,
        max_base_tools=args.max_base_tools,
        max_incremental_tools=args.max_incremental_tools,
        full_data=args.full_data,
    )
    task_to_tool_ids = mapping["task_to_tool_ids"]
    visible_ids = visible_tool_ids(args.stage, task_to_tool_ids)
    current_ids = current_task_tool_ids(args.stage, task_to_tool_ids)
    old_ids = previous_visible_tool_ids(args.stage, task_to_tool_ids)
    variant = variant_name(use_indexing_task=args.use_indexing_task, optimizer=args.optimizer, replay=args.replay)

    print(
        f"[split] loaded split={args.split_path} mapping={mapping_path} "
        f"num_total_tools={mapping.get('num_total_tools', len(mapping['tool_to_id']))}"
    )
    print(f"[mode] {'mini_subset' if args.mini_subset else 'full_data'} variant={variant}")
    print(
        f"[stage] {args.stage}: current_task_tool_ids={len(current_ids)} "
        f"visible_tool_ids={len(visible_ids)} old_tool_ids={len(old_ids)}"
    )
    print(
        f"[inheritance] stage={args.stage} checkpoint_source={args.ckpt or 'scratch'} "
        f"old_num_tools={len(old_ids)} new_num_tools={len(current_ids)} "
        f"total_num_tools={mapping.get('num_total_tools', len(mapping['tool_to_id']))}"
    )
    print_json("[config] training run summary", _args_config(args))

    sample_payload = _build_train_samples(args, mapping)
    train_samples = sample_payload["train_samples"]
    if not train_samples:
        raise RuntimeError(
            f"No train samples for stage={args.stage} after sampled-split filtering. "
            "Check retrieval files, tool metadata, and split_path."
        )
    print_json("[data] current sample summary", sample_payload["summary"])
    print_json("[data] replay pool summary", sample_payload["replay_summary"])
    print_json("[data] epoch mix summary", sample_payload["mix_summary"])
    print(
        f"[data_counts] stage={args.stage} current_samples={len(sample_payload['current_samples'])} "
        f"sampled_replay_samples={sample_payload['mix_summary'].get('sampled_replay_samples', 0)} "
        f"total_samples={len(train_samples)} batch_size={args.batch_size} "
        f"batches={(len(train_samples) + args.batch_size - 1) // args.batch_size}"
    )

    model = _build_or_load_model(args, mapping, device)
    if args.ckpt and args.reinitialize_new_tool_rows:
        reinit = _reinitialize_classifier_rows(model, current_ids)
        print_json("[inheritance] reinitialized newly visible classifier rows", reinit)
    trainability = _parameter_trainability(model)
    print_json("[diagnostic] parameter trainability", trainability)
    print(
        f"[trainability] trainable_parameter_count={trainability['trainable_parameter_count']} "
        f"frozen_parameter_count={trainability['frozen_parameter_count']}"
    )

    optimizer = _make_optimizer(args, model)
    current_eval_samples: List[Dict[str, Any]] = []
    current_eval_embeddings: torch.Tensor | None = None
    resample_replay_each_epoch = bool(
        args.replay_resample_each_epoch
        and args.replay
        and args.stage != "base"
        and sample_payload["replay_pool"]
        and not args.use_full_replay_pool
    )
    epoch_current_samples = sample_payload["current_samples"]
    epoch_replay_pool = sample_payload["replay_pool"]
    embedding_pool_samples: List[Dict[str, Any]] = []
    if resample_replay_each_epoch:
        for item in epoch_current_samples + epoch_replay_pool:
            tagged = dict(item)
            tagged["_embedding_pool_index"] = len(embedding_pool_samples)
            embedding_pool_samples.append(tagged)
        current_count = len(epoch_current_samples)
        epoch_current_samples = embedding_pool_samples[:current_count]
        epoch_replay_pool = embedding_pool_samples[current_count:]
        print(
            f"[replay] resample_each_epoch=True embedding_pool_samples={len(embedding_pool_samples)} "
            f"current_pool={len(epoch_current_samples)} replay_pool={len(epoch_replay_pool)}"
        )
    else:
        embedding_pool_samples = train_samples
        print("[replay] resample_each_epoch=False")

    static_loader: DataLoader | None = None
    embedding_pool: torch.Tensor | None = None
    if args.cache_encoder_embeddings:
        if not args.embedding_cache_dir:
            args.embedding_cache_dir = os.path.join(os.path.dirname(args.metrics_path), "embedding_cache")
        embedding_pool = _precompute_embeddings(
            model=model,
            samples=embedding_pool_samples,
            batch_size=args.batch_size,
            device=device,
            cache_path=_embedding_cache_path(args, "train_pool" if resample_replay_each_epoch else "train"),
            name=f"{args.stage}/{'train_pool' if resample_replay_each_epoch else 'train'}",
        )
        if not resample_replay_each_epoch:
            static_loader = DataLoader(
                EncodedDSIPlusDataset(train_samples, embedding_pool),
                batch_size=args.batch_size,
                shuffle=True,
                collate_fn=collate_encoded_dsi_plus_batch,
            )
        if args.best_eval_each_epoch:
            current_eval_samples = build_eval_retrieval_samples(
                eval_task=args.stage,
                mapping=mapping,
                data_root=args.data_root,
                max_eval_samples_per_tool=args.max_eval_samples_per_tool,
                seed=args.seed,
                filter_train_overlap=args.filter_eval_train_overlap,
            )
            current_eval_embeddings = _precompute_embeddings(
                model=model,
                samples=current_eval_samples,
                batch_size=args.batch_size,
                device=device,
                cache_path=_embedding_cache_path(args, "current_eval"),
                name=f"{args.stage}/current_eval",
            )
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        static_loader = DataLoader(
            DSIPlusDataset(train_samples),
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate_dsi_plus_batch,
        )

    save_path = args.save_path or os.path.join(args.output_dir, f"{args.stage}.pt")
    save_stem = save_path[:-3] if save_path.endswith(".pt") else save_path
    last_path = f"{save_stem}_last.pt"
    best_r5_path = f"{save_stem}_best_by_current_R5.pt"
    best_loss_path = f"{save_stem}_best_by_loss.pt"
    best_alias_path = os.path.join(os.path.dirname(save_path), f"{args.stage}_best.pt")

    epoch_logs: List[Dict[str, float]] = []
    best_loss = float("inf")
    best_r5 = float("-inf")
    best_selection: Dict[str, Any] = {
        "best_by_loss": None,
        "best_by_current_R5": None,
        "official_checkpoint_rule": "best_by_current_R5" if args.select_best_checkpoint else "last",
    }
    stopped_early = False
    stop_reason = "max_epochs_reached"
    replay_tools_seen: Dict[str, Dict[str, set[int]]] = {}
    training_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        if resample_replay_each_epoch:
            epoch_samples, epoch_mix = _mix_samples_for_epoch(
                args,
                current_samples=epoch_current_samples,
                replay_pool=epoch_replay_pool,
                epoch=epoch,
            )
            for item in epoch_samples:
                if not item.get("is_replay", False):
                    continue
                task = str(item.get("task_id", "unknown"))
                sample_type = str(item.get("sample_type", "unknown"))
                replay_tools_seen.setdefault(task, {}).setdefault(sample_type, set()).add(
                    int(item["target_tool_id"])
                )
            coverage = {
                task: {sample_type: len(tool_ids) for sample_type, tool_ids in by_type.items()}
                for task, by_type in replay_tools_seen.items()
            }
            sample_payload["mix_summary"]["resample_each_epoch"] = True
            sample_payload["mix_summary"]["epochs_sampled"] = epoch
            sample_payload["mix_summary"]["cumulative_unique_replay_tools_by_task_and_type"] = coverage
            if embedding_pool is not None:
                indices = torch.tensor(
                    [int(item["_embedding_pool_index"]) for item in epoch_samples],
                    dtype=torch.long,
                )
                epoch_embeddings = embedding_pool.index_select(0, indices)
                loader = DataLoader(
                    EncodedDSIPlusDataset(epoch_samples, epoch_embeddings),
                    batch_size=args.batch_size,
                    shuffle=True,
                    collate_fn=collate_encoded_dsi_plus_batch,
                )
            else:
                loader = DataLoader(
                    DSIPlusDataset(epoch_samples),
                    batch_size=args.batch_size,
                    shuffle=True,
                    collate_fn=collate_dsi_plus_batch,
                )
            print(
                f"[replay_epoch] stage={args.stage} epoch={epoch} "
                f"sampled={epoch_mix.get('sampled_replay_samples', 0)} "
                f"by_task={epoch_mix.get('sampled_replay_by_task', {})} "
                f"cumulative_unique_tools={coverage}"
            )
        else:
            if static_loader is None:
                raise RuntimeError("Training loader was not initialized.")
            loader = static_loader
        metrics = _train_one_epoch(
            model=model,
            loader=loader,
            optimizer=optimizer,
            optimizer_type=args.optimizer,
            visible_ids=visible_ids,
            args=args,
            device=device,
        )
        metrics["learning_rate"] = _current_lr(optimizer)
        epoch_logs.append(metrics)

        if float(metrics["loss"]) < best_loss:
            best_loss = float(metrics["loss"])
            best_selection["best_by_loss"] = {
                "epoch": epoch,
                "loss": best_loss,
                "path": best_loss_path,
            }
            _save_training_checkpoint(
                best_loss_path,
                model=model,
                args=args,
                mapping_path=mapping_path,
                split=split,
                visible_ids=visible_ids,
                current_ids=current_ids,
                epoch_logs=epoch_logs,
                sample_payload=sample_payload,
                best_selection=best_selection,
            )

        if args.best_eval_each_epoch:
            eval_start = time.perf_counter()
            if current_eval_embeddings is not None:
                current_eval = _evaluate_cached_embeddings(
                    model=model,
                    samples=current_eval_samples,
                    embeddings=current_eval_embeddings,
                    candidate_ids=visible_ids,
                    batch_size=args.batch_size,
                    device=device,
                )
            else:
                current_eval = run_retrieval_evaluation(
                    model=model,
                    checkpoint_stage=args.stage,
                    eval_task=args.stage,
                    mode="global",
                    mapping=mapping,
                    data_root=args.data_root,
                    max_eval_samples_per_tool=args.max_eval_samples_per_tool,
                    seed=args.seed,
                    batch_size=args.batch_size,
                    device=device,
                    filter_train_overlap=args.filter_eval_train_overlap,
                )
            current_eval_seconds = time.perf_counter() - eval_start
            current_r5 = float(current_eval.get("recall@5", 0.0))
            metrics["current_global_R@1"] = float(current_eval.get("recall@1", 0.0))
            metrics["current_global_R@3"] = float(current_eval.get("recall@3", 0.0))
            metrics["current_global_R@5"] = current_r5
            metrics["current_global_MRR"] = float(current_eval.get("mrr", 0.0))
            metrics["current_global_eval_seconds"] = current_eval_seconds
            if current_r5 > best_r5:
                best_r5 = current_r5
                best_selection["best_by_current_R5"] = {
                    "epoch": epoch,
                    "Recall@5": best_r5,
                    "path": best_r5_path,
                    "eval_seconds": current_eval_seconds,
                }
                _save_training_checkpoint(
                    best_r5_path,
                    model=model,
                    args=args,
                    mapping_path=mapping_path,
                    split=split,
                    visible_ids=visible_ids,
                    current_ids=current_ids,
                    epoch_logs=epoch_logs,
                    sample_payload=sample_payload,
                    best_selection=best_selection,
                )
                shutil.copyfile(best_r5_path, best_alias_path)
                print(
                    f"[best] stage={args.stage} epoch={epoch} new_best_current_R@5={best_r5:.4f} "
                    f"path={best_r5_path}"
                )
            print(
                f"[epoch_eval] stage={args.stage} epoch={epoch} current_global "
                f"{format_metrics(current_eval)} candidates={current_eval.get('num_candidates', 0)} "
                f"seconds={current_eval_seconds:.2f}"
            )

        extra = f" second={metrics['loss_second']:.4f}" if args.optimizer == "sam" else ""
        print(
            f"[train] stage={args.stage} epoch={epoch}/{args.epochs} loss={metrics['loss']:.4f} "
            f"retrieval={metrics['loss_retrieval']:.4f} indexing={metrics['loss_indexing']:.4f} "
            f"replay={metrics['loss_replay']:.4f}{extra} lr={metrics['learning_rate']:.8f} "
            f"batches={int(metrics['num_batches'])} epoch_seconds={metrics['epoch_seconds']:.2f} "
            f"avg_batch_seconds={metrics['avg_batch_seconds']:.4f}"
        )
        if (
            args.early_stop_after_min_epochs
            and epoch >= int(args.min_epochs)
            and _loss_converged(epoch_logs, patience=int(args.loss_patience), min_delta=float(args.loss_min_delta))
        ):
            stopped_early = True
            stop_reason = (
                f"loss_converged_after_min_epochs: patience={args.loss_patience} "
                f"min_delta={args.loss_min_delta}"
            )
            print(f"[early_stop] stage={args.stage} epoch={epoch} reason={stop_reason}")
            break
    training_seconds = time.perf_counter() - training_start
    epochs_completed = len(epoch_logs)
    if not stopped_early:
        stop_reason = "completed_configured_epochs"
    print(
        f"[train] stage={args.stage} epochs_completed={epochs_completed} "
        f"training_seconds={training_seconds:.2f} stopped_early={stopped_early} reason={stop_reason}"
    )

    _save_training_checkpoint(
        last_path,
        model=model,
        args=args,
        mapping_path=mapping_path,
        split=split,
        visible_ids=visible_ids,
        current_ids=current_ids,
        epoch_logs=epoch_logs,
        sample_payload=sample_payload,
        best_selection=best_selection,
    )
    print(f"[ckpt] saved last checkpoint {last_path}")
    if not os.path.exists(best_loss_path):
        shutil.copyfile(last_path, best_loss_path)
    if not os.path.exists(best_r5_path):
        shutil.copyfile(last_path, best_r5_path)
        shutil.copyfile(best_r5_path, best_alias_path)

    selected_source = best_r5_path if args.select_best_checkpoint else last_path
    shutil.copyfile(selected_source, save_path)
    if args.select_best_checkpoint:
        shutil.copyfile(save_path, best_alias_path)
    selected_payload = torch.load(save_path, map_location=device, weights_only=False)
    model.load_state_dict(selected_payload["model_state"], strict=False)
    print(f"[ckpt] official_checkpoint={save_path} selected_from={selected_source}")

    norm_diag = classifier_norm_diagnostics(
        model,
        task_to_tool_ids=task_to_tool_ids,
        old_tool_ids=old_ids,
        new_tool_ids=current_ids,
        visible_ids=visible_ids,
    )
    print_json("[diagnostic] classifier norm old/new/by_task", norm_diag)

    indexing_start = time.perf_counter()
    indexing_eval = _post_train_indexing_eval(args, model, mapping, device)
    indexing_seconds = time.perf_counter() - indexing_start
    topk_start = time.perf_counter()
    topk_distribution = _topk_distribution_diagnostic(args, model, mapping, visible_ids, device)
    topk_seconds = time.perf_counter() - topk_start
    print_json("[diagnostic] top-5 task distribution", topk_distribution)

    config = checkpoint_config(
        model,
        stage=args.stage,
        encoder_backend=args.encoder_backend,
        encoder_model=args.encoder_model,
        llm_pooling=args.llm_pooling,
        split_path=args.split_path,
        mapping_path=mapping_path,
        optimizer=args.optimizer,
        use_indexing_task=args.use_indexing_task,
        replay=args.replay,
        toolhcl_query_proj_ckpt=args.toolhcl_query_proj_ckpt,
        encoder_max_length=args.encoder_max_length,
    )
    save_checkpoint(
        save_path,
        model,
        config,
        extra={
            "train_epochs": epoch_logs,
            "epochs_completed": epochs_completed,
            "stopped_early": stopped_early,
            "stop_reason": stop_reason,
            "best_selection": best_selection,
            "classifier_norm": norm_diag,
            "topk_task_distribution": topk_distribution,
            "replay_summary": sample_payload["replay_summary"],
            "mix_summary": sample_payload["mix_summary"],
            "split": split,
            "visible_tool_ids": visible_ids,
            "current_task_tool_ids": current_ids,
        },
    )
    print(f"[ckpt] saved {save_path}")
    if args.select_best_checkpoint:
        shutil.copyfile(save_path, best_alias_path)
    ckpt_check = _verify_checkpoint(
        save_path,
        int(mapping.get("num_total_tools") or len(mapping["tool_to_id"])),
    )
    print_json("[ckpt] verified", ckpt_check)

    retrieval_eval_start = time.perf_counter()
    eval_results = _post_train_retrieval_eval(args, model, mapping, device)
    retrieval_eval_seconds = time.perf_counter() - retrieval_eval_start
    cl_summary = build_continual_summary(args.metrics_path, args.stage, eval_results)
    print_json("[continual] summary", cl_summary)
    stage_total_seconds = time.perf_counter() - stage_start

    stage_payload = {
        "variant": variant,
        "checkpoint": save_path,
        "split_path": args.split_path,
        "mapping_path": mapping_path,
        "args": _args_config(args),
        "train": {
            "num_samples": len(train_samples),
            "epochs": epoch_logs,
            "epochs_completed": epochs_completed,
            "stopped_early": stopped_early,
            "stop_reason": stop_reason,
            "best_selection": best_selection,
            "training_seconds": training_seconds,
            "visible_tool_ids": len(visible_ids),
            "current_task_tool_ids": len(current_ids),
            "old_tool_ids": len(old_ids),
            "retrieval_samples": len(sample_payload["retrieval_samples"]),
            "indexing_samples": len(sample_payload["indexing_samples"]),
            "replay_pool_samples": len(sample_payload["replay_pool"]),
        },
        "timing": {
            "training_seconds": training_seconds,
            "indexing_eval_seconds": indexing_seconds,
            "topk_distribution_seconds": topk_seconds,
            "retrieval_eval_seconds": retrieval_eval_seconds,
            "stage_total_seconds": stage_total_seconds,
        },
        "replay": {
            "pool": sample_payload["replay_summary"],
            "mix": sample_payload["mix_summary"],
        },
        "diagnostics": {
            "classifier_norm": norm_diag,
            "trainability": trainability,
            "indexing_eval": indexing_eval,
            "topk_task_distribution": topk_distribution,
            "checkpoint_verification": ckpt_check,
        },
        "eval": eval_results,
        "continual_summary": cl_summary,
    }
    append_metrics(
        args.metrics_path,
        args.stage,
        stage_payload,
    )
    _refresh_summary_tables(args.metrics_path)
    loss_csv = _write_stage_loss_csv(args.metrics_path, args.stage, epoch_logs)
    time_csv = _write_stage_time_csv(
        args.metrics_path,
        {
            "stage": args.stage,
            "epochs_completed": epochs_completed,
            "stopped_early": stopped_early,
            "stop_reason": stop_reason,
            "training_seconds": training_seconds,
            "indexing_eval_seconds": indexing_seconds,
            "topk_distribution_seconds": topk_seconds,
            "retrieval_eval_seconds": retrieval_eval_seconds,
            "stage_total_seconds": stage_total_seconds,
            "num_train_samples": len(train_samples),
            "num_batches": epoch_logs[-1].get("num_batches", 0) if epoch_logs else 0,
        },
    )
    replay_csv = _write_replay_csv(
        args.metrics_path,
        args.stage,
        sample_payload["replay_summary"],
        sample_payload["mix_summary"],
    )
    norm_csv = _write_classifier_norm_csv(args.metrics_path, args.stage, norm_diag)
    topk_csv = _write_topk_distribution_csv(args.metrics_path, args.stage, topk_distribution)
    print(f"[metrics] updated {args.metrics_path}")
    print(f"[metrics] loss_curve_csv={loss_csv}")
    print(f"[metrics] training_time_csv={time_csv}")
    print(f"[metrics] replay_summary_csv={replay_csv}")
    print(f"[metrics] classifier_norm_csv={norm_csv}")
    print(f"[metrics] topk_task_distribution_csv={topk_csv}")


if __name__ == "__main__":
    main()
