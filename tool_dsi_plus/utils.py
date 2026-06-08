import os
from typing import Any, Dict, List

from tool_l2p.utils import (
    STAGES,
    append_metrics,
    check_stage,
    current_task_tool_ids,
    default_mapping_path,
    ensure_dir,
    ensure_parent,
    load_json,
    previous_visible_tool_ids,
    print_json,
    resolve_device,
    save_json,
    set_seed,
    stage_index,
    visible_tool_ids,
)


METRIC_KEYS = ["recall@1", "recall@3", "recall@5", "ndcg@1", "ndcg@3", "ndcg@5", "mrr"]


def default_split_path(seed: int, mini_subset: bool) -> str:
    if mini_subset:
        return f"tool_l2p_runs/splits/mini_seed{seed}.json"
    return f"tool_l2p_runs_full/splits/full_seed{seed}.json"


def variant_slug(*, use_indexing_task: bool, optimizer: str, replay: bool) -> str:
    if not use_indexing_task and optimizer == "adamw" and not replay:
        return "tool_dsi_plus_seq"
    if not use_indexing_task and optimizer == "sam" and not replay:
        return "tool_dsi_plus_sam"
    if use_indexing_task and optimizer == "sam" and not replay:
        return "tool_dsi_plus_sam_no_replay"
    if use_indexing_task and optimizer == "sam" and replay:
        return "tool_dsi_plus"
    return f"tool_dsi_plus_{optimizer}"


def variant_name(*, use_indexing_task: bool, optimizer: str, replay: bool) -> str:
    if not use_indexing_task and optimizer == "adamw" and not replay:
        return "DSI-Tool-Seq"
    if not use_indexing_task and optimizer == "sam" and not replay:
        return "DSI-Tool-SAM"
    if use_indexing_task and optimizer == "sam" and not replay:
        return "DSI++-Tool-SAM"
    if use_indexing_task and optimizer == "sam" and replay:
        return "DSI++-Tool-SAM-Replay"
    return f"DSI++-Tool-{optimizer.upper()}"


def default_output_dir(*, use_indexing_task: bool, optimizer: str, replay: bool) -> str:
    return f"checkpoints/{variant_slug(use_indexing_task=use_indexing_task, optimizer=optimizer, replay=replay)}"


def default_metrics_path(*, use_indexing_task: bool, optimizer: str, replay: bool) -> str:
    return f"{variant_slug(use_indexing_task=use_indexing_task, optimizer=optimizer, replay=replay)}_runs/metrics.json"


def mean_metrics(items: List[Dict[str, Any]]) -> Dict[str, float]:
    usable = [item for item in items if isinstance(item, dict) and "error" not in item]
    if not usable:
        return {key: 0.0 for key in METRIC_KEYS} | {"num_tasks": 0}
    return {
        key: sum(float(item.get(key, 0.0)) for item in usable) / len(usable)
        for key in METRIC_KEYS
    } | {"num_tasks": len(usable)}


def build_continual_summary(
    metrics_path: str,
    stage: str,
    eval_results: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    stage = check_stage(stage)
    current_key = f"{stage}_global"
    current = eval_results.get(current_key, {})
    seen_global = [
        value
        for key, value in eval_results.items()
        if key.endswith("_global") and isinstance(value, dict) and "error" not in value
    ]
    old_global = [
        value
        for key, value in eval_results.items()
        if key.endswith("_global") and key != current_key and isinstance(value, dict) and "error" not in value
    ]

    history = load_json(metrics_path) if os.path.exists(metrics_path) else {}
    forgetting_items: List[Dict[str, float]] = []
    forgetting_by_task: Dict[str, Dict[str, float]] = {}
    for old_stage in STAGES[: stage_index(stage)]:
        current_old = eval_results.get(f"{old_stage}_global")
        learned_payload = history.get(old_stage, {}) if isinstance(history, dict) else {}
        learned = learned_payload.get("eval", {}).get(f"{old_stage}_global") if isinstance(learned_payload, dict) else None
        if not isinstance(current_old, dict) or not isinstance(learned, dict):
            continue
        diffs = {
            key: float(learned.get(key, 0.0)) - float(current_old.get(key, 0.0))
            for key in METRIC_KEYS
        }
        forgetting_items.append(diffs)
        forgetting_by_task[old_stage] = diffs

    return {
        "current_task_global": current,
        "seen_task_global_average": mean_metrics(seen_global),
        "old_task_global_average": mean_metrics(old_global),
        "forgetting_by_task": forgetting_by_task,
        "average_forgetting": mean_metrics(forgetting_items),
    }

