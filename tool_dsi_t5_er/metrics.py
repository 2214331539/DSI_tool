from __future__ import annotations

from typing import Any, Sequence

import torch


METRIC_NAMES = ("R@1", "R@3", "R@5", "NDCG@1", "NDCG@3", "NDCG@5", "MRR")


def ranking_sums(logits: torch.Tensor, target_local: torch.Tensor) -> dict[str, float]:
    target_scores = logits.gather(1, target_local[:, None])
    ranks = (logits > target_scores).sum(dim=1) + 1
    ranks_float = ranks.float()
    out: dict[str, float] = {"num_samples": float(logits.shape[0])}
    for k in (1, 3, 5):
        hit = ranks <= k
        out[f"R@{k}"] = float(hit.float().sum().item())
        gains = torch.where(hit, 1.0 / torch.log2(ranks_float + 1.0), torch.zeros_like(ranks_float))
        out[f"NDCG@{k}"] = float(gains.sum().item())
    out["MRR"] = float((1.0 / ranks_float).sum().item())
    return out


def merge_sums(items: Sequence[dict[str, float]], *, percent: bool = True) -> dict[str, float | int]:
    count = int(sum(item.get("num_samples", 0.0) for item in items))
    factor = 100.0 if percent else 1.0
    out: dict[str, float | int] = {"num_samples": count}
    for name in METRIC_NAMES:
        out[name] = factor * sum(item.get(name, 0.0) for item in items) / max(count, 1)
    return out


def indexing_sums(logits: torch.Tensor, target_local: torch.Tensor) -> dict[str, float]:
    topk = logits.topk(k=min(5, logits.shape[1]), dim=1).indices
    return {
        "num_samples": float(logits.shape[0]),
        "Acc@1": float((topk[:, :1] == target_local[:, None]).any(dim=1).float().sum().item()),
        "Hit@3": float((topk[:, :3] == target_local[:, None]).any(dim=1).float().sum().item()),
        "Hit@5": float((topk[:, :5] == target_local[:, None]).any(dim=1).float().sum().item()),
    }


def merge_indexing_sums(items: Sequence[dict[str, float]]) -> dict[str, float | int]:
    count = int(sum(item.get("num_samples", 0.0) for item in items))
    return {
        "num_samples": count,
        **{
            name: 100.0 * sum(item.get(name, 0.0) for item in items) / max(count, 1)
            for name in ("Acc@1", "Hit@3", "Hit@5")
        },
    }


def continual_metrics(eval_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_key = {(row["checkpoint_stage"], row["eval_task"]): row for row in eval_rows}
    stages = ("base", "task1", "task2", "task3")
    stage_averages = {}
    for checkpoint_index, checkpoint in enumerate(stages):
        rows = [by_key[(checkpoint, task)] for task in stages[: checkpoint_index + 1] if (checkpoint, task) in by_key]
        if rows:
            stage_averages[checkpoint] = {
                metric: sum(float(row[metric]) for row in rows) / len(rows)
                for metric in METRIC_NAMES
            }
    forgetting = {}
    old_new = {}
    forward_learning = {}
    for checkpoint_index, checkpoint in enumerate(stages):
        current = by_key.get((checkpoint, checkpoint))
        old = [
            by_key[(checkpoint, task)]
            for task in stages[:checkpoint_index]
            if (checkpoint, task) in by_key
        ]
        if current:
            forward_learning[checkpoint] = {metric: float(current[metric]) for metric in METRIC_NAMES}
            old_new[checkpoint] = {
                "new_task_MRR": float(current["MRR"]),
                "old_task_average_MRR": (
                    sum(float(row["MRR"]) for row in old) / len(old) if old else None
                ),
            }
    for task_index, task in enumerate(stages[:-1]):
        values = [
            float(by_key[(checkpoint, task)]["MRR"])
            for checkpoint in stages[task_index:]
            if (checkpoint, task) in by_key
        ]
        if values:
            forgetting[task] = {
                "best_MRR": max(values),
                "final_MRR": values[-1],
                "forgetting_MRR": max(values) - values[-1],
            }
    final_rows = [row for row in eval_rows if row["checkpoint_stage"] == "task3"]
    return {
        "average_performance_by_checkpoint": stage_averages,
        "average_incremental_performance_MRR": (
            sum(values["MRR"] for values in stage_averages.values()) / max(len(stage_averages), 1)
        ),
        "forgetting": forgetting,
        "old_new_performance": old_new,
        "forward_learning_performance": forward_learning,
        "average_final_MRR": (
            sum(float(row["MRR"]) for row in final_rows) / max(len(final_rows), 1)
        ),
    }
