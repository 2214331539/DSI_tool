from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from .checkpoint import read_metadata, resolve_checkpoint
from .common import STAGES, ensure_dir, load_json, resolve_device, save_json, seen_stages, set_seed, stage_index, visible_tool_ids
from .data import build_indexing_samples, build_retrieval_samples, load_or_build_exact_mapping
from .evaluator import evaluate_indexing, evaluate_retrieval, indexing_scopes
from .metrics import METRIC_NAMES, continual_metrics
from .model import DSIPlusToolT5ER


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DSI++-Tool-T5-ER checkpoints")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--data_root", default="../data")
    parser.add_argument("--split_path", default=None)
    parser.add_argument("--mapping_path", default=None)
    parser.add_argument("--checkpoint_stage", choices=STAGES)
    parser.add_argument("--eval_task", choices=STAGES)
    parser.add_argument("--mode", choices=("global", "local"), default="global")
    parser.add_argument("--eval_all_checkpoints", action="store_true")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--retrieval_max_length", type=int, default=128)
    parser.add_argument("--indexing_max_length", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _print_retrieval(rows: Sequence[dict[str, Any]]) -> None:
    fields = ("checkpoint", "eval_task", "R@1", "R@3", "R@5", "NDCG@1", "NDCG@3", "NDCG@5", "MRR")
    widths = {field: len(field) for field in fields}
    formatted = []
    for row in rows:
        current = {}
        for field in fields:
            value = row[field]
            current[field] = f"{value:.2f}" if isinstance(value, float) else str(value)
            widths[field] = max(widths[field], len(current[field]))
        formatted.append(current)
    header = " | ".join(field.ljust(widths[field]) for field in fields)
    print(header)
    print("-+-".join("-" * widths[field] for field in fields))
    for row in formatted:
        print(" | ".join(row[field].ljust(widths[field]) for field in fields))


def _load_model(path: Path, device: torch.device):
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = DSIPlusToolT5ER.from_stage_checkpoint(
        resolve_checkpoint(path), torch_dtype=dtype, gradient_checkpointing=False
    ).to(device)
    return model


def _retrieval_row(stage: str, eval_task: str, metrics: dict[str, Any], mode: str) -> dict[str, Any]:
    return {
        "checkpoint": f"{stage}.pt",
        "checkpoint_stage": stage,
        "eval_task": eval_task,
        "mode": mode,
        "num_samples": int(metrics["num_samples"]),
        "num_candidates": int(metrics["num_candidates"]),
        **{name: float(metrics[name]) for name in METRIC_NAMES},
        "eval_seconds": float(metrics["eval_seconds"]),
    }


def _single(args, mapping, device) -> dict[str, Any]:
    if not args.checkpoint_stage or not args.eval_task:
        raise ValueError("Single evaluation requires --checkpoint_stage and --eval_task")
    checkpoint = Path(args.run_dir) / "checkpoints" / f"{args.checkpoint_stage}.pt"
    model = _load_model(checkpoint, device)
    rows, _ = build_retrieval_samples(args.eval_task, "eval", mapping=mapping, data_root=args.data_root)
    candidates = (
        visible_tool_ids(args.checkpoint_stage, mapping)
        if args.mode == "global"
        else [int(x) for x in mapping["task_to_tool_ids"][args.eval_task]]
    )
    metrics = evaluate_retrieval(
        model,
        rows,
        candidates,
        batch_size=args.batch_size,
        max_length=args.retrieval_max_length,
        device=device,
    )
    result = _retrieval_row(args.checkpoint_stage, args.eval_task, metrics, args.mode)
    _print_retrieval([result])
    return result


def _all(args, mapping, device) -> dict[str, Any]:
    started = time.perf_counter()
    run_dir = Path(args.run_dir)
    retrieval_rows: list[dict[str, Any]] = []
    local_rows: list[dict[str, Any]] = []
    indexing_rows: list[dict[str, Any]] = []
    topk_rows: list[dict[str, Any]] = []
    metadata_rows: dict[str, list[dict[str, Any]]] = {
        stage: build_indexing_samples(stage, mapping=mapping, data_root=args.data_root)
        for stage in STAGES
    }
    eval_cache = {
        task: build_retrieval_samples(task, "eval", mapping=mapping, data_root=args.data_root)[0]
        for task in STAGES
    }

    for checkpoint_stage in STAGES:
        checkpoint = run_dir / "checkpoints" / f"{checkpoint_stage}.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing required checkpoint {checkpoint}")
        metadata = read_metadata(resolve_checkpoint(checkpoint))
        if metadata["stage"] != checkpoint_stage:
            raise ValueError(f"Checkpoint stage mismatch: {checkpoint} says {metadata['stage']}")
        model = _load_model(checkpoint, device)
        global_candidates = visible_tool_ids(checkpoint_stage, mapping)
        for eval_task in seen_stages(checkpoint_stage):
            metrics = evaluate_retrieval(
                model,
                eval_cache[eval_task],
                global_candidates,
                batch_size=args.batch_size,
                max_length=args.retrieval_max_length,
                device=device,
                collect_topk_distribution=eval_task == checkpoint_stage,
                mapping=mapping,
            )
            retrieval_rows.append(_retrieval_row(checkpoint_stage, eval_task, metrics, "global"))
            if eval_task == checkpoint_stage and "topk_task_distribution" in metrics:
                distribution = metrics["topk_task_distribution"]
                for task, count in distribution["counts"].items():
                    topk_rows.append(
                        {
                            "checkpoint_stage": checkpoint_stage,
                            "eval_task": eval_task,
                            "predicted_task": task,
                            "count": int(count),
                            "percent": float(distribution["percent"][task]),
                        }
                    )
        local_candidates = [int(x) for x in mapping["task_to_tool_ids"][checkpoint_stage]]
        local_metrics = evaluate_retrieval(
            model,
            eval_cache[checkpoint_stage],
            local_candidates,
            batch_size=args.batch_size,
            max_length=args.retrieval_max_length,
            device=device,
        )
        local_rows.append(_retrieval_row(checkpoint_stage, checkpoint_stage, local_metrics, "local"))

        for scope, rows in indexing_scopes(checkpoint_stage, mapping, metadata_rows).items():
            if rows:
                metrics = evaluate_indexing(
                    model,
                    rows,
                    global_candidates,
                    batch_size=args.batch_size,
                    max_length=args.indexing_max_length,
                    device=device,
                )
            else:
                metrics = {"num_samples": 0, "num_candidates": len(global_candidates), "Acc@1": 0.0, "Hit@3": 0.0, "Hit@5": 0.0, "eval_seconds": 0.0}
            indexing_rows.append(
                {
                    "checkpoint": f"{checkpoint_stage}.pt",
                    "checkpoint_stage": checkpoint_stage,
                    "indexing_scope": scope,
                    **metrics,
                }
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    continual = continual_metrics(retrieval_rows)
    current_rows = [row for row in retrieval_rows if row["checkpoint_stage"] == row["eval_task"]]
    final_rows = [row for row in retrieval_rows if row["checkpoint_stage"] == "task3"]
    seen_aggregates = []
    for checkpoint_stage in STAGES:
        rows = [row for row in retrieval_rows if row["checkpoint_stage"] == checkpoint_stage]
        total = sum(int(row["num_samples"]) for row in rows)
        seen_aggregates.append(
            {
                "checkpoint_stage": checkpoint_stage,
                "num_samples": total,
                "num_candidates": rows[0]["num_candidates"],
                **{
                    metric: sum(float(row[metric]) * int(row["num_samples"]) for row in rows) / max(total, 1)
                    for metric in METRIC_NAMES
                },
            }
        )

    metrics_dir = ensure_dir(run_dir / "metrics")
    retrieval_fields = (
        "checkpoint", "checkpoint_stage", "eval_task", "mode", "num_samples", "num_candidates",
        *METRIC_NAMES, "eval_seconds",
    )
    _write_csv(metrics_dir / "retrieval_eval_matrix.csv", retrieval_rows, retrieval_fields)
    _write_csv(metrics_dir / "global_eval.csv", seen_aggregates, ("checkpoint_stage", "num_samples", "num_candidates", *METRIC_NAMES))
    _write_csv(metrics_dir / "current_task_global_eval.csv", current_rows, retrieval_fields)
    _write_csv(metrics_dir / "final_task3_global_eval.csv", final_rows, retrieval_fields)
    _write_csv(metrics_dir / "current_task_local_eval.csv", local_rows, retrieval_fields)
    _write_csv(
        metrics_dir / "indexing_eval.csv",
        indexing_rows,
        ("checkpoint", "checkpoint_stage", "indexing_scope", "num_samples", "num_candidates", "Acc@1", "Hit@3", "Hit@5", "eval_seconds"),
    )
    _write_csv(metrics_dir / "topk_task_distribution.csv", topk_rows, ("checkpoint_stage", "eval_task", "predicted_task", "count", "percent"))
    save_json(continual, metrics_dir / "continual_metrics.json")
    payload = {
        "baseline": "DSI++-Tool-T5-ER",
        "retrieval_eval_matrix": retrieval_rows,
        "current_task_global_eval": current_rows,
        "final_task3_global_eval": final_rows,
        "current_task_local_eval": local_rows,
        "indexing_eval": indexing_rows,
        "global_seen_aggregate": seen_aggregates,
        "topk_task_distribution": topk_rows,
        "continual_metrics": continual,
        "evaluation_seconds": time.perf_counter() - started,
    }
    save_json(payload, metrics_dir / "metrics.json")
    save_json({"total_evaluation_seconds": payload["evaluation_seconds"]}, metrics_dir / "evaluation_time.json")
    training_time_csv = metrics_dir / "training_time.csv"
    if training_time_csv.exists():
        with training_time_csv.open("r", encoding="utf-8", newline="") as handle:
            time_rows = list(csv.DictReader(handle))
        save_json(
            {
                "epochs": time_rows,
                "total_pure_training_seconds": sum(float(row["seconds"]) for row in time_rows),
                "total_optimizer_steps": sum(int(row["batches"]) for row in time_rows),
            },
            metrics_dir / "training_time.json",
        )
    _write_summary(metrics_dir / "summary.md", payload)
    print("\nretrieval_eval_matrix")
    _print_retrieval(retrieval_rows)
    return payload


def _write_summary(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# DSI++-Tool-T5-ER Evaluation Summary",
        "",
        "This is a supervised Tool Retrieval adaptation of DSI++. It uses real-query episodic replay and does not implement generative memory.",
        "",
        "## Retrieval Global Visible-Tools Matrix",
        "",
        "| checkpoint | eval task | candidates | R@1 | R@3 | R@5 | NDCG@1 | NDCG@3 | NDCG@5 | MRR |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["retrieval_eval_matrix"]:
        lines.append(
            f"| {row['checkpoint']} | {row['eval_task']} | {row['num_candidates']} | "
            + " | ".join(f"{float(row[name]):.2f}" for name in METRIC_NAMES)
            + " |"
        )
    lines.extend([
        "",
        "## Indexing",
        "",
        "| checkpoint | scope | Acc@1 | Hit@3 | Hit@5 |",
        "|---|---|---:|---:|---:|",
    ])
    for row in payload["indexing_eval"]:
        lines.append(f"| {row['checkpoint']} | {row['indexing_scope']} | {row['Acc@1']:.2f} | {row['Hit@3']:.2f} | {row['Hit@5']:.2f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    run_dir = Path(args.run_dir).resolve()
    args.split_path = args.split_path or str(run_dir / "config" / "toolhcl_full_seed42.json")
    args.mapping_path = args.mapping_path or str(run_dir / "config" / "tool_mapping_seed42.json")
    _, mapping = load_or_build_exact_mapping(
        data_root=args.data_root,
        split_path=args.split_path,
        mapping_path=args.mapping_path,
        seed=args.seed,
    )
    device = resolve_device(args.device)
    if args.eval_all_checkpoints:
        _all(args, mapping, device)
    else:
        result = _single(args, mapping, device)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
