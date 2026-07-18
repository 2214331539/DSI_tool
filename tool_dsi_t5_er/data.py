from __future__ import annotations

import random
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from torch.utils.data import Dataset

from tool_dsi_plus.toolhcl_mapping import build_toolhcl_mapping
from tool_l2p.data import load_raw_samples

from .atomic import atomic_token
from .common import (
    STAGES,
    current_tool_ids,
    load_json,
    old_stages,
    save_json,
    stable_int,
    stage_index,
    visible_tool_ids,
)


def load_or_build_exact_mapping(
    *,
    data_root: str,
    split_path: str,
    mapping_path: str,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    split_file = Path(split_path)
    mapping_file = Path(mapping_path)
    if split_file.exists() and mapping_file.exists():
        split = load_json(split_file)
        mapping = load_json(mapping_file)
    elif split_file.exists() != mapping_file.exists():
        raise FileNotFoundError("Exact ToolHCL split and mapping must either both exist or both be absent")
    else:
        split, mapping = build_toolhcl_mapping(data_root=data_root, seed=seed)
        save_json(split, split_file)
        save_json(mapping, mapping_file)

    mapping["id_to_tool"] = {int(key): value for key, value in mapping["id_to_tool"].items()}
    mapping["tool_to_id"] = {str(key): int(value) for key, value in mapping["tool_to_id"].items()}
    mapping["stage_tool_to_id"] = {
        stage: {str(key): int(value) for key, value in values.items()}
        for stage, values in mapping["stage_tool_to_id"].items()
    }
    mapping["task_to_tool_ids"] = {
        stage: [int(value) for value in mapping["task_to_tool_ids"][stage]]
        for stage in STAGES
    }
    counts = {stage: len(mapping["task_to_tool_ids"][stage]) for stage in STAGES}
    if int(mapping["num_total_tools"]) != 13035 or counts != {
        "base": 11112,
        "task1": 640,
        "task2": 640,
        "task3": 643,
    }:
        raise AssertionError(f"Unexpected ToolHCL mapping: num={mapping['num_total_tools']} counts={counts}")
    if sorted(mapping["id_to_tool"]) != list(range(13035)):
        raise AssertionError("ToolHCL global IDs are not exactly 0..13034")
    return split, mapping


def build_retrieval_samples(
    stage: str,
    split: str,
    *,
    mapping: dict[str, Any],
    data_root: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    raw_rows = load_raw_samples(stage, split, data_root=data_root)
    stage_map = mapping["stage_tool_to_id"][stage]
    valid_ids = set(current_tool_ids(stage, mapping))
    rows: list[dict[str, Any]] = []
    skipped = 0
    for source_index, raw in enumerate(raw_rows):
        global_id = stage_map.get(str(raw["target_tool_key"]))
        if global_id is None or int(global_id) not in valid_ids:
            skipped += 1
            continue
        query = str(raw["query_text"]).strip()
        rows.append(
            {
                "input_text": f"retrieve tool: {query}",
                "raw_text": query,
                "target_tool_id": int(global_id),
                "target_atomic_token": atomic_token(int(global_id)),
                "target_tool_name": mapping["id_to_tool"][int(global_id)],
                "task_id": stage,
                "source_task_id": stage,
                "source_split": split,
                "source_index": source_index,
                "sample_type": "retrieval",
                "is_replay": False,
            }
        )
    return rows, {"raw": len(raw_rows), "mapped": len(rows), "unmapped_skipped": skipped}


def split_training_validation(
    rows: Sequence[dict[str, Any]],
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split deterministic per-tool content groups without reading test data.

    Raw ToolHCL files contain repeated query/target rows. Keeping every identical
    content group on one side prevents a held-out validation query from also being
    optimized as a duplicate training row.
    """
    if validation_fraction <= 0:
        return [dict(row) for row in rows], []
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["target_tool_id"])].append(dict(row))
    train: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []
    for tool_id in sorted(grouped):
        items = sorted(grouped[tool_id], key=lambda row: (str(row["input_text"]), int(row["source_index"])))
        content_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in items:
            content_groups[str(item["input_text"]).strip()].append(item)
        keys = sorted(content_groups)
        if len(keys) < 2:
            train.extend(items)
            continue
        n_val = max(1, int(round(len(keys) * validation_fraction)))
        n_val = min(n_val, len(keys) - 1)
        rng = random.Random(seed + tool_id * 104729)
        selected = set(rng.sample(keys, n_val))
        for key in keys:
            (validation if key in selected else train).extend(content_groups[key])
    train_keys = {(str(row["input_text"]).strip(), int(row["target_tool_id"])) for row in train}
    validation_keys = {
        (str(row["input_text"]).strip(), int(row["target_tool_id"])) for row in validation
    }
    overlap = train_keys & validation_keys
    if overlap:
        raise AssertionError(f"Train/validation content leakage after grouped split: {len(overlap)} keys")
    return train, validation


def build_indexing_samples(
    stage: str,
    *,
    mapping: dict[str, Any],
    data_root: str,
) -> list[dict[str, Any]]:
    metadata = load_tool_texts_by_id(stage, data_root=data_root)
    rows: list[dict[str, Any]] = []
    missing = []
    for global_id in current_tool_ids(stage, mapping):
        text = metadata.get(global_id)
        if not text:
            missing.append(global_id)
            text = f"Tool Name: {mapping['id_to_tool'][global_id]}\nDescription:\nSchema:"
        rows.append(
            {
                "input_text": f"index tool:\n{text}",
                "raw_text": text,
                "target_tool_id": global_id,
                "target_atomic_token": atomic_token(global_id),
                "target_tool_name": mapping["id_to_tool"][global_id],
                "task_id": stage,
                "source_task_id": stage,
                "source_split": "metadata",
                "source_index": global_id,
                "sample_type": "indexing",
                "is_replay": False,
            }
        )
    if missing:
        print(f"[data] {stage}: metadata fallback for {len(missing)} tools; first={missing[:10]}")
    return rows


def _metadata_path(stage: str, data_root: str) -> Path:
    root = Path(data_root)
    candidates = (
        [root / "train" / "raw" / "train_tools_with_id.json"]
        if stage == "base"
        else [
            root / stage / "clusters" / f"{stage}_tools_with_id.json",
            root / stage / "raw" / f"{stage}_tools_with_id.json",
        ]
    )
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing metadata for {stage}: {candidates}")


def _parse_task_metadata_text(text: str) -> dict[str, str]:
    text = str(text).strip()
    tool_match = re.search(r"Tool:\s*(.*?)\.(?:\s*Description:|\s*API:)", text)
    api_match = re.search(r"API:\s*(.*?)\.(?:\s*API Description:|$)", text)
    tool_name = tool_match.group(1).strip().rstrip(".") if tool_match else ""
    api_name = api_match.group(1).strip() if api_match else ""
    description = ""
    description_start = text.find("Description:")
    if description_start >= 0 and api_match:
        description = text[description_start + len("Description:") : api_match.start()].strip(" .\n\t")
    api_description = ""
    api_description_start = text.find("API Description:")
    if api_description_start >= 0:
        api_description = text[api_description_start + len("API Description:") :].strip()
    return {
        "tool_name": tool_name,
        "api_name": api_name,
        "description": description,
        "api_description": api_description,
    }


def _stable_json(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def load_tool_texts_by_id(stage: str, *, data_root: str) -> dict[int, str]:
    """Construct metadata text without duplicating the whole record as schema."""
    path = _metadata_path(stage, data_root)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    items = payload.items() if isinstance(payload, dict) else enumerate(payload)
    output: dict[int, str] = {}
    for raw_id, record in items:
        if not isinstance(record, dict):
            continue
        tool_id = int(record.get("tool_id", record.get("id", raw_id)))
        parsed = _parse_task_metadata_text(record.get("text", ""))
        tool_name = str(record.get("tool_name") or record.get("name") or parsed["tool_name"] or tool_id)
        api_name = str(record.get("api_name") or record.get("api") or parsed["api_name"] or "")
        description = str(
            record.get("tool_description")
            or record.get("description")
            or record.get("raw_intent")
            or parsed["description"]
            or tool_name
        )
        api_description = str(record.get("api_description") or parsed["api_description"] or "")
        schema = _stable_json(
            record.get("tool_schema")
            or record.get("schema")
            or record.get("parameters")
            or record.get("api_schema")
        )
        category = str(
            record.get("l1_domain")
            or record.get("l2_domain")
            or record.get("category")
            or record.get("l1")
            or record.get("l2")
            or ""
        )
        output[tool_id] = "\n".join(
            [
                f"Tool Name: {tool_name}",
                f"API Name: {api_name}",
                f"Description: {description}",
                f"API Description: {api_description}",
                f"Schema: {schema}",
                f"Category: {category}",
            ]
        )
    print(f"[tools] {stage}: loaded {len(output)} id-preserving metadata rows from {path}")
    return output


def build_replay_samples(
    stage: str,
    *,
    training_retrieval_by_stage: dict[str, Sequence[dict[str, Any]]],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    replay: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    by_task: dict[str, Any] = {}
    for old_stage in old_stages(stage):
        grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in training_retrieval_by_stage[old_stage]:
            grouped[int(row["target_tool_id"])].append(dict(row))
        task_rows = []
        for tool_id in sorted(grouped):
            choices = sorted(grouped[tool_id], key=lambda row: (str(row["input_text"]), int(row["source_index"])))
            rng = random.Random(seed + stage_index(old_stage) * 1_000_003 + tool_id * 104729)
            selected = dict(choices[rng.randrange(len(choices))])
            selected["is_replay"] = True
            selected["source_task_id"] = old_stage
            task_rows.append(selected)
            manifest_rows.append(
                {
                    "input_text": selected["input_text"],
                    "target_tool_id": tool_id,
                    "target_atomic_token": selected["target_atomic_token"],
                    "sample_type": "retrieval",
                    "is_replay": True,
                    "source_task_id": old_stage,
                    "source_split": "train",
                    "source_index": selected["source_index"],
                }
            )
        replay.extend(task_rows)
        by_task[old_stage] = {
            "available_queries": sum(len(values) for values in grouped.values()),
            "tools_with_real_query": len(grouped),
            "replay_queries": len(task_rows),
        }
    return replay, {"stage": stage, "num_replay": len(replay), "by_task": by_task, "rows": manifest_rows}


class PooledSamplesDataset(Dataset):
    POOL_ORDER = ("index_current", "index_old", "retrieval_current", "retrieval_replay")

    def __init__(self, pools: dict[str, Sequence[dict[str, Any]]]):
        self.pools = {name: [dict(row) for row in pools.get(name, [])] for name in self.POOL_ORDER}
        self.offsets: dict[str, int] = {}
        self.samples: list[dict[str, Any]] = []
        for name in self.POOL_ORDER:
            self.offsets[name] = len(self.samples)
            for row in self.pools[name]:
                item = dict(row)
                item["sampling_pool"] = name
                self.samples.append(item)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.samples[index]

    def global_indices(self, pool: str) -> list[int]:
        start = self.offsets[pool]
        return list(range(start, start + len(self.pools[pool])))

    def summary(self) -> dict[str, int]:
        return {name: len(self.pools[name]) for name in self.POOL_ORDER}


def collate_raw_samples(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "input_text": [str(row["input_text"]) for row in batch],
        "target_tool_id": [int(row["target_tool_id"]) for row in batch],
        "sample_type": [str(row["sample_type"]) for row in batch],
        "is_replay": [bool(row.get("is_replay", False)) for row in batch],
        "sampling_pool": [str(row.get("sampling_pool", "eval")) for row in batch],
        "source_task_id": [str(row.get("source_task_id", row.get("task_id"))) for row in batch],
        "source_index": [int(row.get("source_index", -1)) for row in batch],
    }


def build_stage_pools(
    stage: str,
    *,
    mapping: dict[str, Any],
    data_root: str,
    validation_fraction: float,
    seed: int,
) -> tuple[PooledSamplesDataset, dict[str, list[dict[str, Any]]], dict[str, Any]]:
    retrieval_train_by_stage: dict[str, list[dict[str, Any]]] = {}
    retrieval_validation_by_stage: dict[str, list[dict[str, Any]]] = {}
    raw_summaries: dict[str, Any] = {}
    for task in STAGES[: stage_index(stage) + 1]:
        all_rows, summary = build_retrieval_samples(task, "train", mapping=mapping, data_root=data_root)
        train_rows, validation_rows = split_training_validation(
            all_rows,
            validation_fraction=validation_fraction,
            seed=seed + stage_index(task) * 7001,
        )
        retrieval_train_by_stage[task] = train_rows
        retrieval_validation_by_stage[task] = validation_rows
        train_keys = {(row["input_text"], int(row["target_tool_id"])) for row in train_rows}
        validation_keys = {(row["input_text"], int(row["target_tool_id"])) for row in validation_rows}
        raw_summaries[task] = {
            **summary,
            "train": len(train_rows),
            "validation": len(validation_rows),
            "train_validation_content_overlap": len(train_keys & validation_keys),
            "validation_grouping": "exact_input_text_and_target_tool_id",
        }

    indexing_by_stage = {
        task: build_indexing_samples(task, mapping=mapping, data_root=data_root)
        for task in STAGES[: stage_index(stage) + 1]
    }
    replay, replay_manifest = build_replay_samples(
        stage,
        training_retrieval_by_stage=retrieval_train_by_stage,
        seed=seed,
    )
    pools = {
        "index_current": indexing_by_stage[stage],
        "index_old": [row for task in old_stages(stage) for row in indexing_by_stage[task]],
        "retrieval_current": retrieval_train_by_stage[stage],
        "retrieval_replay": replay,
    }
    dataset = PooledSamplesDataset(pools)
    diagnostics = {
        "stage": stage,
        "current_task_tool_ids": current_tool_ids(stage, mapping),
        "visible_tool_ids": visible_tool_ids(stage, mapping),
        "pool_counts": dataset.summary(),
        "retrieval_mapping": raw_summaries,
        "validation_counts": {task: len(rows) for task, rows in retrieval_validation_by_stage.items()},
        "replay": {key: value for key, value in replay_manifest.items() if key != "rows"},
    }
    extras = {
        "retrieval_train_by_stage": retrieval_train_by_stage,
        "retrieval_validation_by_stage": retrieval_validation_by_stage,
        "indexing_by_stage": indexing_by_stage,
        "replay_manifest": replay_manifest,
    }
    return dataset, extras, diagnostics


def dataset_integrity_report(dataset: PooledSamplesDataset) -> dict[str, Any]:
    return {
        "pool_counts": dataset.summary(),
        "sample_types": dict(Counter(row["sample_type"] for row in dataset.samples)),
        "replay_flags": dict(Counter(str(bool(row["is_replay"])) for row in dataset.samples)),
        "unique_target_tools": len({int(row["target_tool_id"]) for row in dataset.samples}),
        "test_sources_present": any(row.get("source_split") == "eval" for row in dataset.samples),
        "content_fingerprint": stable_int("\n".join(str(row["input_text"]) for row in dataset.samples)),
    }
