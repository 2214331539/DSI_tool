import argparse
import os
import random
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
) -> Dict[str, float]:
    samples = build_eval_retrieval_samples(
        eval_task=eval_task,
        mapping=mapping,
        data_root=data_root,
        max_eval_samples_per_tool=max_eval_samples_per_tool,
        seed=seed,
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
        choices=["auto", "sentence_transformer", "hashing", "toolhcl", "toolhcl_st", "toolhcl_llm"],
        help="Optional checkpoint-load override.",
    )
    parser.add_argument(
        "--toolhcl_query_proj_ckpt",
        default=None,
        help="Optional ToolHCL checkpoint containing query_proj_state_dict.",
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


def _load_mapping_for_args(args: argparse.Namespace) -> Dict[str, Any]:
    split_path = args.split_path or default_split_path(args.seed, args.mini_subset)
    mapping_path = args.mapping_path or default_mapping_path(split_path, args.seed)
    _, mapping = load_split_and_mapping(split_path, mapping_path, args.seed)
    return mapping


def _run_eval_all(args: argparse.Namespace) -> Dict[str, Any]:
    device = resolve_device(args.device)
    mapping = _load_mapping_for_args(args)
    checkpoint_dir = args.checkpoint_dir

    current_task_global_eval: List[Dict[str, Any]] = []
    all_seen_global_eval_by_checkpoint: List[Dict[str, Any]] = []
    current_task_local_eval: List[Dict[str, Any]] = []
    indexing_accuracy_by_checkpoint: List[Dict[str, Any]] = []

    for checkpoint_stage in STAGES:
        ckpt_path = os.path.join(checkpoint_dir, f"{checkpoint_stage}.pt")
        if not os.path.exists(ckpt_path):
            print(f"[eval_all] missing {ckpt_path}; skipping {checkpoint_stage}")
            continue

        set_seed(args.seed)
        model, ckpt_config, _ = load_checkpoint_model(
            ckpt_path,
            device=device,
            encoder_backend_override=args.encoder_backend if args.encoder_backend_override else None,
            toolhcl_query_proj_ckpt_override=args.toolhcl_query_proj_ckpt,
        )
        checkpoint_stage = check_stage(str(ckpt_config.get("stage", checkpoint_stage)))
        print(f"[eval_all] loaded {ckpt_path} stage={checkpoint_stage}")

        for eval_task in STAGES[: stage_index(checkpoint_stage) + 1]:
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
            )
            row = _metric_row(checkpoint_stage, eval_task, metrics)
            all_seen_global_eval_by_checkpoint.append(row)
            if eval_task == checkpoint_stage:
                current_task_global_eval.append(row)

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
            indexing_accuracy_by_checkpoint.append(
                {
                    "checkpoint_stage": checkpoint_stage,
                    "eval_task": eval_task,
                    "indexing_accuracy": float(indexing.get("indexing_accuracy", 0.0)),
                    "valid_samples": int(indexing.get("valid_samples", 0)),
                    "candidates": int(indexing.get("num_candidates", 0)),
                }
            )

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
        )
        current_task_local_eval.append(_metric_row(checkpoint_stage, checkpoint_stage, local_metrics))

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    final_task3_global_eval = [
        {key: value for key, value in row.items() if key != "checkpoint_stage"}
        for row in all_seen_global_eval_by_checkpoint
        if row.get("checkpoint_stage") == "task3"
    ]

    output = {
        "current_task_global_eval": current_task_global_eval,
        "all_seen_global_eval_by_checkpoint": all_seen_global_eval_by_checkpoint,
        "final_task3_global_eval": final_task3_global_eval,
        "current_task_local_eval": current_task_local_eval,
        "indexing_accuracy_by_checkpoint": indexing_accuracy_by_checkpoint,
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
        "final_task3_global_eval",
        final_task3_global_eval,
        [col for col in metric_columns if col != "checkpoint_stage"],
    )
    _print_table("current_task_local_eval", current_task_local_eval, metric_columns)
    _print_table(
        "indexing_accuracy_by_checkpoint",
        indexing_accuracy_by_checkpoint,
        ["checkpoint_stage", "eval_task", "candidates", "indexing_accuracy"],
    )

    if args.output_path:
        ensure_parent(args.output_path)
        save_json(output, args.output_path)
        print(f"[eval_all] saved {args.output_path}")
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
