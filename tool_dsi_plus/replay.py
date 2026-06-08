import random
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

from .data import build_indexing_samples, build_retrieval_samples, sample_rows
from .utils import STAGES, check_stage, stage_index


def _mark_replay(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for row in rows:
        item = dict(row)
        item["is_replay"] = True
        item["source_task_id"] = item.get("task_id")
        out.append(item)
    return out


def _split_cap(total: int, retrieval_ratio: float, indexing_ratio: float) -> Tuple[int, int]:
    if total <= 0:
        return 0, 0
    denom = max(float(retrieval_ratio) + float(indexing_ratio), 1e-12)
    n_retrieval = int(round(total * float(retrieval_ratio) / denom))
    n_retrieval = max(0, min(total, n_retrieval))
    return n_retrieval, total - n_retrieval


def build_replay_pool(
    *,
    stage: str,
    mapping: Dict[str, Any],
    data_root: str,
    max_train_samples_per_tool: int,
    seed: int,
    use_indexing_task: bool,
    max_replay_samples_per_task: int,
    replay_retrieval_ratio: float,
    replay_indexing_ratio: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    stage = check_stage(stage)
    if stage == "base":
        return [], {"enabled": False, "num_samples": 0, "by_task": {}}

    rows: List[Dict[str, Any]] = []
    by_task: Dict[str, Any] = {}
    for old_stage in STAGES[: stage_index(stage)]:
        retrieval = build_retrieval_samples(
            stage=old_stage,
            split="train",
            mapping=mapping,
            data_root=data_root,
            max_samples_per_tool=max_train_samples_per_tool,
            seed=seed + stage_index(old_stage) * 7001,
        )
        indexing = (
            build_indexing_samples(stage=old_stage, mapping=mapping, data_root=data_root)
            if use_indexing_task
            else []
        )

        if max_replay_samples_per_task > 0:
            n_ret, n_idx = _split_cap(max_replay_samples_per_task, replay_retrieval_ratio, replay_indexing_ratio)
            sampled_ret = sample_rows(retrieval, n_ret, seed + stage_index(old_stage) * 7919)
            sampled_idx = sample_rows(indexing, n_idx, seed + stage_index(old_stage) * 8317)
            remaining = max_replay_samples_per_task - len(sampled_ret) - len(sampled_idx)
            if remaining > 0 and len(sampled_ret) < len(retrieval):
                sampled_ret.extend(sample_rows(retrieval, remaining, seed + stage_index(old_stage) * 9199))
            elif remaining > 0 and len(sampled_idx) < len(indexing):
                sampled_idx.extend(sample_rows(indexing, remaining, seed + stage_index(old_stage) * 9391))
        else:
            sampled_ret = retrieval
            sampled_idx = indexing

        task_rows = _mark_replay(sampled_ret + sampled_idx)
        rows.extend(task_rows)
        by_task[old_stage] = {
            "retrieval_available": len(retrieval),
            "indexing_available": len(indexing),
            "retrieval_kept": len(sampled_ret),
            "indexing_kept": len(sampled_idx),
            "total_kept": len(task_rows),
        }

    return rows, {
        "enabled": True,
        "num_samples": len(rows),
        "by_task": by_task,
    }


def mix_current_and_replay(
    *,
    current_samples: List[Dict[str, Any]],
    replay_pool: List[Dict[str, Any]],
    replay_ratio: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    current = [dict(x, is_replay=False) for x in current_samples]
    if not replay_pool or replay_ratio <= 0:
        mixed = current
        random.Random(seed).shuffle(mixed)
        return mixed, {
            "current_samples": len(current),
            "replay_pool_samples": len(replay_pool),
            "sampled_replay_samples": 0,
            "effective_replay_ratio": 0.0,
            "sample_type_counts": dict(Counter(x.get("sample_type", "unknown") for x in mixed)),
            "task_counts": dict(Counter(x.get("task_id", "unknown") for x in mixed)),
        }

    replay_ratio = min(max(float(replay_ratio), 0.0), 0.95)
    n_replay = int(round(len(current) * replay_ratio / max(1.0 - replay_ratio, 1e-12)))
    sampled_replay = sample_rows(replay_pool, n_replay, seed, replace=True)
    for item in sampled_replay:
        item["is_replay"] = True

    mixed = current + sampled_replay
    random.Random(seed).shuffle(mixed)
    counts_by_origin = Counter("replay" if x.get("is_replay") else "current" for x in mixed)
    return mixed, {
        "current_samples": len(current),
        "replay_pool_samples": len(replay_pool),
        "sampled_replay_samples": len(sampled_replay),
        "effective_replay_ratio": len(sampled_replay) / max(len(mixed), 1),
        "origin_counts": dict(counts_by_origin),
        "sample_type_counts": dict(Counter(x.get("sample_type", "unknown") for x in mixed)),
        "task_counts": dict(Counter(x.get("task_id", "unknown") for x in mixed)),
    }

