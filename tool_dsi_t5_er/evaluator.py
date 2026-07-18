from __future__ import annotations

import time
from collections import Counter
from typing import Any, Sequence

import torch

from .common import STAGES, current_tool_ids, stage_index, visible_tool_ids
from .metrics import indexing_sums, merge_indexing_sums, merge_sums, ranking_sums


def _batches(rows: Sequence[dict[str, Any]], batch_size: int):
    for start in range(0, len(rows), batch_size):
        yield rows[start : start + batch_size]


def _target_local(target_ids: Sequence[int], candidates: Sequence[int], device: torch.device) -> torch.Tensor:
    max_id = max(candidates) if candidates else -1
    lookup = torch.full((max_id + 1,), -1, dtype=torch.long, device=device)
    candidate_tensor = torch.tensor(candidates, dtype=torch.long, device=device)
    lookup[candidate_tensor] = torch.arange(len(candidates), dtype=torch.long, device=device)
    target = torch.tensor(target_ids, dtype=torch.long, device=device)
    if bool((target > max_id).any()) or bool((lookup[target] < 0).any()):
        raise ValueError("Evaluation target is outside candidate tools")
    return lookup[target]


@torch.inference_mode()
def evaluate_retrieval(
    model,
    rows: Sequence[dict[str, Any]],
    candidate_tool_ids: Sequence[int],
    *,
    batch_size: int,
    max_length: int,
    device: torch.device,
    collect_topk_distribution: bool = False,
    mapping: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model.eval()
    started = time.perf_counter()
    sums = []
    task_counts: Counter[str] = Counter()
    tool_to_task = {}
    if collect_topk_distribution and mapping is not None:
        for task in STAGES:
            for tool_id in mapping["task_to_tool_ids"][task]:
                tool_to_task[int(tool_id)] = task
    candidates = list(int(x) for x in candidate_tool_ids)
    candidate_tensor = torch.tensor(candidates, dtype=torch.long, device=device)
    for batch in _batches(rows, batch_size):
        vocabulary_logits = model.first_step_logits(
            [row["input_text"] for row in batch], max_length=max_length, device=device
        )
        logits = model.visible_logits(vocabulary_logits, candidates)
        targets = _target_local([int(row["target_tool_id"]) for row in batch], candidates, device)
        sums.append(ranking_sums(logits.float(), targets))
        if tool_to_task:
            top = logits.topk(k=min(5, len(candidates)), dim=1).indices
            predicted_global = candidate_tensor[top].detach().cpu().tolist()
            for predicted in predicted_global:
                task_counts.update(tool_to_task[int(tool_id)] for tool_id in predicted)
    metrics = merge_sums(sums)
    metrics.update(
        {
            "num_candidates": len(candidates),
            "eval_seconds": time.perf_counter() - started,
        }
    )
    if tool_to_task:
        total = sum(task_counts.values())
        metrics["topk_task_distribution"] = {
            "counts": dict(task_counts),
            "percent": {task: 100.0 * count / max(total, 1) for task, count in task_counts.items()},
        }
    return metrics


@torch.inference_mode()
def evaluate_indexing(
    model,
    rows: Sequence[dict[str, Any]],
    candidate_tool_ids: Sequence[int],
    *,
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    started = time.perf_counter()
    sums = []
    candidates = [int(x) for x in candidate_tool_ids]
    for batch in _batches(rows, batch_size):
        vocabulary_logits = model.first_step_logits(
            [row["input_text"] for row in batch], max_length=max_length, device=device
        )
        logits = model.visible_logits(vocabulary_logits, candidates)
        targets = _target_local([int(row["target_tool_id"]) for row in batch], candidates, device)
        sums.append(indexing_sums(logits.float(), targets))
    metrics = merge_indexing_sums(sums)
    metrics.update({"num_candidates": len(candidates), "eval_seconds": time.perf_counter() - started})
    return metrics


@torch.inference_mode()
def verify_constrained_generation(
    model,
    row: dict[str, Any],
    candidate_tool_ids: Sequence[int],
    *,
    max_length: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    candidates = [int(x) for x in candidate_tool_ids]
    vocabulary = model.first_step_logits([row["input_text"]], max_length=max_length, device=device)
    direct_global_id = candidates[int(model.visible_logits(vocabulary, candidates).argmax(dim=1).item())]
    allowed_token_ids = [model.atomic_token_ids[tool_id] for tool_id in candidates]
    encoded = model.encode_inputs([row["input_text"]], max_length=max_length, device=device)

    def allowed(_batch_id: int, _prefix_ids: torch.Tensor) -> list[int]:
        return allowed_token_ids

    generated = model.t5.generate(
        **encoded,
        max_new_tokens=1,
        do_sample=False,
        num_beams=1,
        prefix_allowed_tokens_fn=allowed,
    )
    generated_token_id = int(generated[0, -1].item())
    reverse = {token_id: tool_id for tool_id, token_id in enumerate(model.atomic_token_ids)}
    generated_global_id = reverse.get(generated_token_id)
    return {
        "direct_top1_global_tool_id": direct_global_id,
        "generated_top1_global_tool_id": generated_global_id,
        "generated_atomic_token_id": generated_token_id,
        "match": bool(direct_global_id == generated_global_id),
    }


def indexing_scopes(stage: str, mapping: dict[str, Any], rows_by_stage: dict[str, list[dict[str, Any]]]):
    current = list(rows_by_stage[stage])
    old = [row for task in STAGES[: stage_index(stage)] for row in rows_by_stage[task]]
    return {
        "current_new": current,
        "old": old,
        "all_visible": old + current,
    }
