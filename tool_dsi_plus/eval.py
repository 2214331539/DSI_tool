import argparse
import csv
import hashlib
import os
import random
import time
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional

import torch
from torch.utils.data import DataLoader

from .data import (
    DSIPlusDataset,
    build_eval_retrieval_samples,
    build_indexing_samples,
    collate_dsi_plus_batch,
    load_split_and_mapping,
)
from .metrics import format_metrics, merge_metric_batches, ranking_metrics
from .encoders import encoder_cache_signature
from .model import DSIPlusToolModel, load_checkpoint_model
from .utils import (
    STAGES,
    check_stage,
    current_task_tool_ids,
    default_mapping_path,
    default_split_path,
    ensure_parent,
    resolve_device,
    save_json,
    set_seed,
    stage_index,
    visible_tool_ids,
)


@torch.no_grad()
def evaluate_samples(
    model: DSIPlusToolModel,
    samples: List[Dict[str, Any]],
    candidate_tool_ids: Iterable[int],
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    loader = DataLoader(DSIPlusDataset(samples), batch_size=batch_size, shuffle=False, collate_fn=collate_dsi_plus_batch)
    candidate_ids = [int(x) for x in candidate_tool_ids]
    metric_batches: List[Dict[str, float]] = []
    for batch in loader:
        outputs = model(batch["input_text"])
        metrics = ranking_metrics(
            outputs["logits"],
            batch["target_tool_id"].to(device),
            candidate_ids,
            ks=(1, 3, 5),
        )
        metric_batches.append(metrics)
    return merge_metric_batches(metric_batches)


def _sample_fingerprint(samples: List[Dict[str, Any]]) -> str:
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


def _eval_cache_path(args: argparse.Namespace, eval_type: str, eval_task: str) -> Optional[str]:
    if not args.embedding_cache_dir:
        return None
    os.makedirs(args.embedding_cache_dir, exist_ok=True)
    return os.path.join(
        args.embedding_cache_dir,
        f"{eval_type}_eval_{eval_task}_seed{args.seed}_maxlen{args.encoder_max_length}.pt",
    )


@torch.no_grad()
def _load_or_build_eval_embeddings(
    *,
    model: DSIPlusToolModel,
    samples: List[Dict[str, Any]],
    cache_path: Optional[str],
    batch_size: int,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    fingerprint = _sample_fingerprint(samples)
    encoder_signature = encoder_cache_signature(model.encoder)
    if cache_path and os.path.isfile(cache_path):
        payload = torch.load(cache_path, map_location="cpu", weights_only=False, mmap=True)
        embeddings = payload.get("embeddings") if isinstance(payload, dict) else payload
        cached_fingerprint = payload.get("sample_fingerprint") if isinstance(payload, dict) else None
        cached_encoder_signature = payload.get("encoder_signature") if isinstance(payload, dict) else None
        if (
            torch.is_tensor(embeddings)
            and int(embeddings.shape[0]) == len(samples)
            and cached_fingerprint == fingerprint
            and cached_encoder_signature == encoder_signature
        ):
            print(f"[eval_cache] loaded {name} {tuple(embeddings.shape)} from {cache_path}")
            return embeddings.float()
        print(f"[eval_cache] rejected stale cache for {name}: {cache_path}")

    rows: List[torch.Tensor] = []
    model.eval()
    loader = DataLoader(DSIPlusDataset(samples), batch_size=batch_size, shuffle=False, collate_fn=collate_dsi_plus_batch)
    for batch in loader:
        rows.append(model.encoder(batch["input_text"]).detach().cpu().float())
    embeddings = torch.cat(rows, dim=0) if rows else torch.empty((0, model.hidden_dim), dtype=torch.float32)
    if cache_path:
        torch.save(
            {
                "embeddings": embeddings,
                "num_samples": len(samples),
                "hidden_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
                "sample_fingerprint": fingerprint,
                "encoder_signature": encoder_signature,
            },
            cache_path,
        )
        print(f"[eval_cache] saved {name} {tuple(embeddings.shape)} to {cache_path}")
    return embeddings


@torch.no_grad()
def _evaluate_embeddings(
    *,
    model: DSIPlusToolModel,
    samples: List[Dict[str, Any]],
    embeddings: torch.Tensor,
    candidate_ids: List[int],
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    targets = torch.tensor([int(item["target_tool_id"]) for item in samples], dtype=torch.long)
    metric_batches: List[Dict[str, float]] = []
    for start in range(0, len(samples), batch_size):
        end = min(start + batch_size, len(samples))
        batch_embeddings = embeddings[start:end].to(
            device=device,
            dtype=model.classifier.weight.dtype,
            non_blocking=True,
        )
        logits = model.classify_embeddings(batch_embeddings)
        metric_batches.append(
            ranking_metrics(logits, targets[start:end].to(device), candidate_ids, ks=(1, 3, 5))
        )
    return merge_metric_batches(metric_batches)


def candidate_ids_for_mode(
    *,
    mode: str,
    checkpoint_stage: str,
    eval_task: str,
    mapping: Dict[str, Any],
) -> List[int]:
    task_to_tool_ids = mapping["task_to_tool_ids"]
    if mode == "global":
        return visible_tool_ids(checkpoint_stage, task_to_tool_ids)
    if mode == "local":
        return current_task_tool_ids(eval_task, task_to_tool_ids)
    raise ValueError("mode must be global or local")


def run_retrieval_evaluation(
    *,
    model: DSIPlusToolModel,
    checkpoint_stage: str,
    eval_task: str,
    mode: str,
    mapping: Dict[str, Any],
    data_root: str,
    max_eval_samples_per_tool: int,
    seed: int,
    batch_size: int,
    device: torch.device,
    filter_train_overlap: bool = False,
) -> Dict[str, float]:
    samples = build_eval_retrieval_samples(
        eval_task=eval_task,
        mapping=mapping,
        data_root=data_root,
        max_eval_samples_per_tool=max_eval_samples_per_tool,
        seed=seed,
        filter_train_overlap=filter_train_overlap,
    )
    candidates = candidate_ids_for_mode(
        mode=mode,
        checkpoint_stage=checkpoint_stage,
        eval_task=eval_task,
        mapping=mapping,
    )
    metrics = evaluate_samples(model, samples, candidates, batch_size=batch_size, device=device)
    metrics["num_eval_samples"] = len(samples)
    metrics["num_candidates"] = len(candidates)
    metrics["eval_type"] = "retrieval"
    return metrics


def run_indexing_evaluation(
    *,
    model: DSIPlusToolModel,
    checkpoint_stage: str,
    eval_task: str,
    mode: str,
    mapping: Dict[str, Any],
    data_root: str,
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    samples = build_indexing_samples(stage=eval_task, mapping=mapping, data_root=data_root)
    candidates = candidate_ids_for_mode(
        mode=mode,
        checkpoint_stage=checkpoint_stage,
        eval_task=eval_task,
        mapping=mapping,
    )
    metrics = evaluate_samples(model, samples, candidates, batch_size=batch_size, device=device)
    metrics["indexing_accuracy"] = float(metrics.get("recall@1", 0.0))
    metrics["num_eval_samples"] = len(samples)
    metrics["num_candidates"] = len(candidates)
    metrics["eval_type"] = "indexing"
    return metrics


@torch.no_grad()
def topk_task_distribution(
    *,
    model: DSIPlusToolModel,
    samples: List[Dict[str, Any]],
    candidate_tool_ids: Iterable[int],
    mapping: Dict[str, Any],
    batch_size: int,
    device: torch.device,
    k: int = 5,
    max_samples: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    rows = list(samples)
    if max_samples and max_samples > 0 and len(rows) > max_samples:
        rng = random.Random(seed)
        rows = [rows[i] for i in sorted(rng.sample(range(len(rows)), max_samples))]

    id_to_task: Dict[int, str] = {}
    for task, ids in mapping["task_to_tool_ids"].items():
        for tool_id in ids:
            id_to_task[int(tool_id)] = str(task)

    candidate_ids = [int(x) for x in candidate_tool_ids]
    candidate_tensor = torch.tensor(candidate_ids, dtype=torch.long, device=device)
    task_counts: Counter[str] = Counter()
    position_counts: Dict[str, Counter[str]] = {f"rank_{i+1}": Counter() for i in range(k)}
    total_predictions = 0
    total_rows = 0

    model.eval()
    loader = DataLoader(DSIPlusDataset(rows), batch_size=batch_size, shuffle=False, collate_fn=collate_dsi_plus_batch)
    for batch in loader:
        outputs = model(batch["input_text"])
        logits = outputs["logits"].index_select(1, candidate_tensor)
        top_local = torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices.detach().cpu()
        for row in top_local.tolist():
            total_rows += 1
            for pos, local_id in enumerate(row):
                tool_id = candidate_ids[int(local_id)]
                task = id_to_task.get(int(tool_id), "unknown")
                task_counts[task] += 1
                position_counts[f"rank_{pos+1}"][task] += 1
                total_predictions += 1

    pct = {task: count / max(total_predictions, 1) * 100.0 for task, count in task_counts.items()}
    return {
        "k": k,
        "num_samples": total_rows,
        "num_candidates": len(candidate_ids),
        "task_counts": dict(task_counts),
        "task_percent": pct,
        "position_counts": {key: dict(value) for key, value in position_counts.items()},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the DSI++-Tool baseline.")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--checkpoint_stage", choices=STAGES, default=None)
    parser.add_argument("--eval_task", choices=STAGES, default=None)
    parser.add_argument("--mode", choices=["global", "local"], default="global")
    parser.add_argument("--eval_type", choices=["retrieval", "indexing"], default="retrieval")
    parser.add_argument("--eval_all_checkpoints", action="store_true")
    parser.add_argument("--checkpoint_dir", default="checkpoints/tool_dsi_plus")
    parser.add_argument("--output_path", default=None)
    parser.add_argument("--mini_subset", action="store_true")
    parser.add_argument("--full_data", action="store_true")
    parser.add_argument("--split_path", default=None)
    parser.add_argument("--mapping_path", default=None)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--max_eval_samples_per_tool", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--encoder_backend",
        default=None,
        choices=["toolhcl"],
        help="Optional checkpoint-load override.",
    )
    parser.add_argument(
        "--toolhcl_query_proj_ckpt",
        default=None,
        help="Optional ToolHCL checkpoint containing query_proj_state_dict.",
    )
    parser.add_argument("--encoder_max_length", type=int, default=512)
    parser.add_argument("--embedding_cache_dir", default=None)
    parser.add_argument(
        "--filter_eval_train_overlap",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Remove eval queries that occur verbatim in the same stage's training split.",
    )
    return parser.parse_args()


def normalize_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.mini_subset and args.full_data:
        raise ValueError("Choose only one of --mini_subset or --full_data.")
    args.encoder_backend_override = args.encoder_backend is not None
    if not args.full_data:
        args.mini_subset = True
    if args.full_data:
        args.max_eval_samples_per_tool = 0
    return args


def _metric_row(checkpoint_stage: str, eval_task: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "checkpoint": f"{checkpoint_stage}.pt",
        "checkpoint_stage": checkpoint_stage,
        "eval_task": eval_task,
        "num_samples": int(metrics.get("num_eval_samples", metrics.get("valid_samples", 0))),
        "num_candidates": int(metrics.get("num_candidates", 0)),
        "candidates": int(metrics.get("num_candidates", 0)),
        "valid_samples": int(metrics.get("valid_samples", 0)),
        "Recall@1": float(metrics.get("recall@1", 0.0)),
        "Recall@3": float(metrics.get("recall@3", 0.0)),
        "Recall@5": float(metrics.get("recall@5", 0.0)),
        "NDCG@1": float(metrics.get("ndcg@1", 0.0)),
        "NDCG@3": float(metrics.get("ndcg@3", 0.0)),
        "NDCG@5": float(metrics.get("ndcg@5", 0.0)),
        "MRR": float(metrics.get("mrr", 0.0)),
        "eval_seconds": float(metrics.get("eval_seconds", 0.0)),
    }


def _print_table(name: str, rows: List[Dict[str, Any]], columns: List[str]) -> None:
    print(f"\n{name}")
    if not rows:
        print("(empty)")
        return
    widths = {col: len(col) for col in columns}
    for row in rows:
        for col in columns:
            value = row.get(col, "")
            if isinstance(value, float):
                text = f"{value:.2f}"
            else:
                text = str(value)
            widths[col] = max(widths[col], len(text))
    header = " | ".join(col.ljust(widths[col]) for col in columns)
    sep = "-+-".join("-" * widths[col] for col in columns)
    print(header)
    print(sep)
    for row in rows:
        parts = []
        for col in columns:
            value = row.get(col, "")
            text = f"{value:.2f}" if isinstance(value, float) else str(value)
            parts.append(text.ljust(widths[col]))
        print(" | ".join(parts))


def _eval_matrix_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        out.append(
            {
                "checkpoint": row.get("checkpoint", f"{row.get('checkpoint_stage', '')}.pt"),
                "eval_task": row.get("eval_task", ""),
                "num_samples": int(row.get("num_samples", row.get("valid_samples", 0))),
                "num_candidates": int(row.get("num_candidates", row.get("candidates", 0))),
                "R@1": float(row.get("Recall@1", 0.0)),
                "R@3": float(row.get("Recall@3", 0.0)),
                "R@5": float(row.get("Recall@5", 0.0)),
                "NDCG@1": float(row.get("NDCG@1", 0.0)),
                "NDCG@3": float(row.get("NDCG@3", 0.0)),
                "NDCG@5": float(row.get("NDCG@5", 0.0)),
                "MRR": float(row.get("MRR", 0.0)),
                "eval_seconds": float(row.get("eval_seconds", 0.0)),
            }
        )
    ordered_pairs = [
        (f"{checkpoint_stage}.pt", eval_task)
        for checkpoint_index, checkpoint_stage in enumerate(STAGES)
        for eval_task in STAGES[: checkpoint_index + 1]
    ]
    order = {pair: index for index, pair in enumerate(ordered_pairs)}
    return sorted(out, key=lambda item: order.get((str(item["checkpoint"]), str(item["eval_task"])), 999))


def _print_eval_matrix(rows: List[Dict[str, Any]]) -> None:
    columns = ["checkpoint", "eval_task", "R@1", "R@3", "R@5", "NDCG@1", "NDCG@3", "NDCG@5", "MRR"]
    widths = {col: len(col) for col in columns}
    for row in rows:
        for col in columns:
            value = row.get(col, "")
            text = f"{value:.2f}" if isinstance(value, float) else str(value)
            widths[col] = max(widths[col], len(text))

    print("\neval_matrix")
    print(" | ".join(col.ljust(widths[col]) for col in columns))
    print("-+-".join("-" * widths[col] for col in columns))
    for row in rows:
        parts = []
        for col in columns:
            value = row.get(col, "")
            parts.append((f"{value:.2f}" if isinstance(value, float) else str(value)).ljust(widths[col]))
        print(" | ".join(parts))


def _write_eval_matrix_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    ensure_parent(path)
    fields = [
        "checkpoint",
        "eval_task",
        "num_samples",
        "num_candidates",
        "R@1",
        "R@3",
        "R@5",
        "NDCG@1",
        "NDCG@3",
        "NDCG@5",
        "MRR",
        "eval_seconds",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _write_rows_csv(path: str, rows: List[Dict[str, Any]], fields: List[str]) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _metric_csv_fields() -> List[str]:
    return [
        "checkpoint",
        "checkpoint_stage",
        "eval_task",
        "num_samples",
        "num_candidates",
        "candidates",
        "valid_samples",
        "Recall@1",
        "Recall@3",
        "Recall@5",
        "NDCG@1",
        "NDCG@3",
        "NDCG@5",
        "MRR",
        "eval_seconds",
    ]


def _flatten_classifier_norm(checkpoint_stage: str, norm: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not isinstance(norm, dict):
        return rows
    for group, stats in norm.items():
        if group == "by_task" and isinstance(stats, dict):
            for task, task_stats in stats.items():
                if isinstance(task_stats, dict):
                    rows.append({"checkpoint_stage": checkpoint_stage, "group": f"task:{task}", **task_stats})
        elif isinstance(stats, dict):
            rows.append({"checkpoint_stage": checkpoint_stage, "group": str(group), **stats})
    return rows


def _flatten_topk(checkpoint_stage: str, topk: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(topk, dict):
        return []
    return [
        {
            "checkpoint_stage": checkpoint_stage,
            "task": task,
            "count": count,
            "percent": topk.get("task_percent", {}).get(task, 0.0),
            "k": topk.get("k", 0),
            "num_samples": topk.get("num_samples", 0),
            "num_candidates": topk.get("num_candidates", 0),
        }
        for task, count in sorted((topk.get("task_counts") or {}).items())
    ]


def _build_forgetting_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_task.setdefault(str(row.get("eval_task")), []).append(row)

    final_stage = STAGES[-1]
    final_rows = {
        str(row.get("eval_task")): row
        for row in rows
        if str(row.get("checkpoint_stage")) == final_stage
    }
    out: List[Dict[str, Any]] = []
    for task, task_rows in sorted(by_task.items(), key=lambda item: STAGES.index(item[0]) if item[0] in STAGES else 999):
        final = final_rows.get(task)
        if not final:
            continue
        best_r1 = max(float(row.get("Recall@1", 0.0)) for row in task_rows)
        best_r5 = max(float(row.get("Recall@5", 0.0)) for row in task_rows)
        best_mrr = max(float(row.get("MRR", 0.0)) for row in task_rows)
        final_r1 = float(final.get("Recall@1", 0.0))
        final_r5 = float(final.get("Recall@5", 0.0))
        final_mrr = float(final.get("MRR", 0.0))
        out.append(
            {
                "eval_task": task,
                "best_previous_R@1": best_r1,
                "best_previous_R@5": best_r5,
                "best_previous_MRR": best_mrr,
                "final_R@1": final_r1,
                "final_R@5": final_r5,
                "final_MRR": final_mrr,
                "R@1_drop": best_r1 - final_r1,
                "R@5_drop": best_r5 - final_r5,
                "MRR_drop": best_mrr - final_mrr,
            }
        )
    if final_rows:
        final_values = list(final_rows.values())
        out.append(
            {
                "eval_task": "AVERAGE_FINAL",
                "best_previous_R@1": "",
                "best_previous_R@5": "",
                "best_previous_MRR": "",
                "final_R@1": sum(float(row.get("Recall@1", 0.0)) for row in final_values) / len(final_values),
                "final_R@5": sum(float(row.get("Recall@5", 0.0)) for row in final_values) / len(final_values),
                "final_MRR": sum(float(row.get("MRR", 0.0)) for row in final_values) / len(final_values),
                "R@1_drop": "",
                "R@5_drop": "",
                "MRR_drop": "",
            }
        )
    return out


def _load_mapping_for_args(args: argparse.Namespace) -> Dict[str, Any]:
    split_path = args.split_path or default_split_path(args.seed, args.mini_subset)
    mapping_path = args.mapping_path or default_mapping_path(split_path, args.seed)
    _, mapping = load_split_and_mapping(split_path, mapping_path, args.seed)
    return mapping


def _run_eval_all(args: argparse.Namespace) -> Dict[str, Any]:
    eval_all_start = time.perf_counter()
    device = resolve_device(args.device)
    mapping = _load_mapping_for_args(args)
    checkpoint_dir = args.checkpoint_dir

    current_task_global_eval: List[Dict[str, Any]] = []
    all_seen_global_eval_by_checkpoint: List[Dict[str, Any]] = []
    current_task_local_eval: List[Dict[str, Any]] = []
    indexing_accuracy_by_checkpoint: List[Dict[str, Any]] = []
    classifier_norm_by_checkpoint: List[Dict[str, Any]] = []
    topk_task_distribution_rows: List[Dict[str, Any]] = []

    for checkpoint_stage in STAGES:
        ckpt_path = os.path.join(checkpoint_dir, f"{checkpoint_stage}.pt")
        if not os.path.exists(ckpt_path):
            print(f"[eval_all] missing {ckpt_path}; skipping {checkpoint_stage}")
            continue

        set_seed(args.seed)
        model, ckpt_config, ckpt_payload = load_checkpoint_model(
            ckpt_path,
            device=device,
            encoder_backend_override=args.encoder_backend if args.encoder_backend_override else None,
            toolhcl_query_proj_ckpt_override=args.toolhcl_query_proj_ckpt,
            encoder_max_length_override=args.encoder_max_length,
        )
        checkpoint_stage = check_stage(str(ckpt_config.get("stage", checkpoint_stage)))
        print(f"[eval_all] loaded {ckpt_path} stage={checkpoint_stage}")
        classifier_norm_by_checkpoint.extend(
            _flatten_classifier_norm(checkpoint_stage, ckpt_payload.get("classifier_norm", {}))
        )
        topk_task_distribution_rows.extend(
            _flatten_topk(checkpoint_stage, ckpt_payload.get("topk_task_distribution", {}))
        )

        for eval_task in STAGES[: stage_index(checkpoint_stage) + 1]:
            start = time.perf_counter()
            if args.embedding_cache_dir:
                retrieval_samples = build_eval_retrieval_samples(
                    eval_task=eval_task,
                    mapping=mapping,
                    data_root=args.data_root,
                    max_eval_samples_per_tool=args.max_eval_samples_per_tool,
                    seed=args.seed,
                    filter_train_overlap=args.filter_eval_train_overlap,
                )
                retrieval_embeddings = _load_or_build_eval_embeddings(
                    model=model,
                    samples=retrieval_samples,
                    cache_path=_eval_cache_path(args, "retrieval", eval_task),
                    batch_size=args.batch_size,
                    device=device,
                    name=f"retrieval/{eval_task}",
                )
                retrieval_candidates = candidate_ids_for_mode(
                    mode="global",
                    checkpoint_stage=checkpoint_stage,
                    eval_task=eval_task,
                    mapping=mapping,
                )
                metrics = _evaluate_embeddings(
                    model=model,
                    samples=retrieval_samples,
                    embeddings=retrieval_embeddings,
                    candidate_ids=retrieval_candidates,
                    batch_size=args.batch_size,
                    device=device,
                )
                metrics["num_eval_samples"] = len(retrieval_samples)
                metrics["num_candidates"] = len(retrieval_candidates)
                metrics["eval_type"] = "retrieval"
            else:
                metrics = run_retrieval_evaluation(
                    model=model,
                    checkpoint_stage=checkpoint_stage,
                    eval_task=eval_task,
                    mode="global",
                    mapping=mapping,
                    data_root=args.data_root,
                    max_eval_samples_per_tool=args.max_eval_samples_per_tool,
                    seed=args.seed,
                    batch_size=args.batch_size,
                    device=device,
                    filter_train_overlap=args.filter_eval_train_overlap,
                )
            metrics["eval_seconds"] = time.perf_counter() - start
            row = _metric_row(checkpoint_stage, eval_task, metrics)
            all_seen_global_eval_by_checkpoint.append(row)
            if eval_task == checkpoint_stage:
                current_task_global_eval.append(row)

            start = time.perf_counter()
            if args.embedding_cache_dir:
                indexing_samples = build_indexing_samples(stage=eval_task, mapping=mapping, data_root=args.data_root)
                indexing_embeddings = _load_or_build_eval_embeddings(
                    model=model,
                    samples=indexing_samples,
                    cache_path=_eval_cache_path(args, "indexing", eval_task),
                    batch_size=args.batch_size,
                    device=device,
                    name=f"indexing/{eval_task}",
                )
                indexing_candidates = candidate_ids_for_mode(
                    mode="global",
                    checkpoint_stage=checkpoint_stage,
                    eval_task=eval_task,
                    mapping=mapping,
                )
                indexing = _evaluate_embeddings(
                    model=model,
                    samples=indexing_samples,
                    embeddings=indexing_embeddings,
                    candidate_ids=indexing_candidates,
                    batch_size=args.batch_size,
                    device=device,
                )
                indexing["indexing_accuracy"] = float(indexing.get("recall@1", 0.0))
                indexing["num_eval_samples"] = len(indexing_samples)
                indexing["num_candidates"] = len(indexing_candidates)
            else:
                indexing = run_indexing_evaluation(
                    model=model,
                    checkpoint_stage=checkpoint_stage,
                    eval_task=eval_task,
                    mode="global",
                    mapping=mapping,
                    data_root=args.data_root,
                    batch_size=args.batch_size,
                    device=device,
                )
            indexing["eval_seconds"] = time.perf_counter() - start
            indexing_accuracy_by_checkpoint.append(
                {
                    "checkpoint_stage": checkpoint_stage,
                    "eval_task": eval_task,
                    "indexing_accuracy": float(indexing.get("indexing_accuracy", 0.0)),
                    "valid_samples": int(indexing.get("valid_samples", 0)),
                    "candidates": int(indexing.get("num_candidates", 0)),
                    "eval_seconds": float(indexing.get("eval_seconds", 0.0)),
                }
            )

        start = time.perf_counter()
        if args.embedding_cache_dir:
            local_samples = build_eval_retrieval_samples(
                eval_task=checkpoint_stage,
                mapping=mapping,
                data_root=args.data_root,
                max_eval_samples_per_tool=args.max_eval_samples_per_tool,
                seed=args.seed,
                filter_train_overlap=args.filter_eval_train_overlap,
            )
            local_embeddings = _load_or_build_eval_embeddings(
                model=model,
                samples=local_samples,
                cache_path=_eval_cache_path(args, "retrieval", checkpoint_stage),
                batch_size=args.batch_size,
                device=device,
                name=f"retrieval/{checkpoint_stage}",
            )
            local_candidates = candidate_ids_for_mode(
                mode="local",
                checkpoint_stage=checkpoint_stage,
                eval_task=checkpoint_stage,
                mapping=mapping,
            )
            local_metrics = _evaluate_embeddings(
                model=model,
                samples=local_samples,
                embeddings=local_embeddings,
                candidate_ids=local_candidates,
                batch_size=args.batch_size,
                device=device,
            )
            local_metrics["num_eval_samples"] = len(local_samples)
            local_metrics["num_candidates"] = len(local_candidates)
            local_metrics["eval_type"] = "retrieval"
        else:
            local_metrics = run_retrieval_evaluation(
                model=model,
                checkpoint_stage=checkpoint_stage,
                eval_task=checkpoint_stage,
                mode="local",
                mapping=mapping,
                data_root=args.data_root,
                max_eval_samples_per_tool=args.max_eval_samples_per_tool,
                seed=args.seed,
                batch_size=args.batch_size,
                device=device,
                filter_train_overlap=args.filter_eval_train_overlap,
            )
        local_metrics["eval_seconds"] = time.perf_counter() - start
        current_task_local_eval.append(_metric_row(checkpoint_stage, checkpoint_stage, local_metrics))

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    final_stage = STAGES[-1]
    final_stage_global_eval = [
        {key: value for key, value in row.items() if key != "checkpoint_stage"}
        for row in all_seen_global_eval_by_checkpoint
        if row.get("checkpoint_stage") == final_stage
    ]
    forgetting_metrics = _build_forgetting_rows(all_seen_global_eval_by_checkpoint)

    eval_matrix = _eval_matrix_rows(all_seen_global_eval_by_checkpoint)
    output = {
        "current_task_global_eval": current_task_global_eval,
        "all_seen_global_eval_by_checkpoint": all_seen_global_eval_by_checkpoint,
        f"final_{final_stage}_global_eval": final_stage_global_eval,
        "current_task_local_eval": current_task_local_eval,
        "indexing_accuracy_by_checkpoint": indexing_accuracy_by_checkpoint,
        "classifier_norm_by_checkpoint": classifier_norm_by_checkpoint,
        "topk_task_distribution": topk_task_distribution_rows,
        "forgetting_metrics": forgetting_metrics,
        "eval_matrix": eval_matrix,
        "eval_all_seconds": time.perf_counter() - eval_all_start,
    }

    metric_columns = [
        "checkpoint_stage",
        "eval_task",
        "candidates",
        "Recall@1",
        "Recall@3",
        "Recall@5",
        "NDCG@1",
        "NDCG@3",
        "NDCG@5",
        "MRR",
    ]
    _print_table("current_task_global_eval", current_task_global_eval, metric_columns)
    _print_table("all_seen_global_eval_by_checkpoint", all_seen_global_eval_by_checkpoint, metric_columns)
    _print_table(
        f"final_{final_stage}_global_eval",
        final_stage_global_eval,
        [col for col in metric_columns if col != "checkpoint_stage"],
    )
    _print_table("current_task_local_eval", current_task_local_eval, metric_columns)
    _print_table(
        "indexing_accuracy_by_checkpoint",
        indexing_accuracy_by_checkpoint,
        ["checkpoint_stage", "eval_task", "candidates", "indexing_accuracy"],
    )
    _print_table(
        "forgetting_metrics",
        forgetting_metrics,
        ["eval_task", "best_previous_R@1", "best_previous_R@5", "best_previous_MRR", "final_R@1", "final_R@5", "final_MRR", "R@1_drop", "R@5_drop", "MRR_drop"],
    )
    _print_table(
        "topk_task_distribution",
        topk_task_distribution_rows,
        ["checkpoint_stage", "task", "count", "percent", "k", "num_samples", "num_candidates"],
    )
    _print_eval_matrix(eval_matrix)

    if args.output_path:
        ensure_parent(args.output_path)
        save_json(output, args.output_path)
        print(f"[eval_all] saved {args.output_path}")
        output_dir = os.path.dirname(args.output_path) or "."
        csv_path = os.path.join(output_dir, "eval_matrix.csv")
        matrix_json_path = os.path.join(output_dir, "eval_matrix.json")
        _write_eval_matrix_csv(csv_path, eval_matrix)
        _write_rows_csv(
            os.path.join(output_dir, "current_task_global_eval.csv"),
            current_task_global_eval,
            _metric_csv_fields(),
        )
        _write_rows_csv(
            os.path.join(output_dir, "all_seen_global_eval_by_checkpoint.csv"),
            all_seen_global_eval_by_checkpoint,
            _metric_csv_fields(),
        )
        _write_rows_csv(
            os.path.join(output_dir, f"final_{final_stage}_global_eval.csv"),
            final_stage_global_eval,
            [field for field in _metric_csv_fields() if field != "checkpoint_stage"],
        )
        _write_rows_csv(
            os.path.join(output_dir, "local_eval.csv"),
            current_task_local_eval,
            _metric_csv_fields(),
        )
        _write_rows_csv(
            os.path.join(output_dir, "indexing_accuracy.csv"),
            indexing_accuracy_by_checkpoint,
            ["checkpoint_stage", "eval_task", "candidates", "valid_samples", "indexing_accuracy", "eval_seconds"],
        )
        _write_rows_csv(
            os.path.join(output_dir, "classifier_norm.csv"),
            classifier_norm_by_checkpoint,
            [
                "checkpoint_stage",
                "group",
                "num_tools",
                "weight_norm_mean",
                "weight_norm_max",
                "bias_mean",
                "bias_max",
                "bias_abs_max",
            ],
        )
        _write_rows_csv(
            os.path.join(output_dir, "topk_task_distribution.csv"),
            topk_task_distribution_rows,
            ["checkpoint_stage", "task", "count", "percent", "k", "num_samples", "num_candidates"],
        )
        _write_rows_csv(
            os.path.join(output_dir, "forgetting_metrics.csv"),
            forgetting_metrics,
            [
                "eval_task",
                "best_previous_R@1",
                "best_previous_R@5",
                "best_previous_MRR",
                "final_R@1",
                "final_R@5",
                "final_MRR",
                "R@1_drop",
                "R@5_drop",
                "MRR_drop",
            ],
        )
        if os.path.abspath(matrix_json_path) != os.path.abspath(args.output_path):
            save_json(output, matrix_json_path)
        print(f"[eval_all] saved {csv_path}")
        print(f"[eval_all] saved {matrix_json_path}")
    return output


def main() -> None:
    args = normalize_args(parse_args())
    if args.eval_all_checkpoints:
        _run_eval_all(args)
        return

    if not args.ckpt:
        raise ValueError("--ckpt is required unless --eval_all_checkpoints is set.")
    if not args.eval_task:
        raise ValueError("--eval_task is required unless --eval_all_checkpoints is set.")
    args.eval_task = check_stage(args.eval_task)

    set_seed(args.seed)
    device = resolve_device(args.device)
    model, ckpt_config, _ = load_checkpoint_model(
        args.ckpt,
        device=device,
        encoder_backend_override=args.encoder_backend if args.encoder_backend_override else None,
        toolhcl_query_proj_ckpt_override=args.toolhcl_query_proj_ckpt,
        encoder_max_length_override=args.encoder_max_length,
    )
    checkpoint_stage = check_stage(args.checkpoint_stage or str(ckpt_config.get("stage", "base")))
    split_path = args.split_path or str(ckpt_config.get("split_path") or default_split_path(args.seed, args.mini_subset))
    mapping_path = args.mapping_path or str(ckpt_config.get("mapping_path") or default_mapping_path(split_path, args.seed))
    _, mapping = load_split_and_mapping(split_path, mapping_path, args.seed)

    if args.eval_type == "indexing":
        metrics = run_indexing_evaluation(
            model=model,
            checkpoint_stage=checkpoint_stage,
            eval_task=args.eval_task,
            mode=args.mode,
            mapping=mapping,
            data_root=args.data_root,
            batch_size=args.batch_size,
            device=device,
        )
    else:
        metrics = run_retrieval_evaluation(
            model=model,
            checkpoint_stage=checkpoint_stage,
            eval_task=args.eval_task,
            mode=args.mode,
            mapping=mapping,
            data_root=args.data_root,
            max_eval_samples_per_tool=args.max_eval_samples_per_tool,
            seed=args.seed,
            batch_size=args.batch_size,
            device=device,
            filter_train_overlap=args.filter_eval_train_overlap,
        )

    print(
        f"[eval] type={args.eval_type} ckpt_stage={checkpoint_stage} eval_task={args.eval_task} "
        f"mode={args.mode} candidates={metrics['num_candidates']} samples={metrics['num_eval_samples']}"
    )
    print(format_metrics(metrics))
    if args.eval_type == "indexing":
        print(f"indexing_accuracy={metrics.get('indexing_accuracy', 0.0):.2f}")


if __name__ == "__main__":
    main()
