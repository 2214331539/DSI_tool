import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from .data_common import (
    create_or_load_sampled_split,
    load_raw_samples,
    load_split_and_mapping,
    load_stage_tool_keys,
    materialize_samples,
)
from .data_common import _tool_name_from_tool_record as tool_name_from_record
from .data_common import canonical_tool_name

from .utils import STAGES, check_stage, current_task_tool_ids, stage_index


TEXT_FIELD_RE = re.compile(r"(Tool|Description|API|API Description):", re.IGNORECASE)


class DSIPlusDataset(Dataset):
    def __init__(self, samples: List[Dict[str, Any]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


def collate_dsi_plus_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "input_text": [item["input_text"] for item in batch],
        "target_tool_id": torch.tensor([int(item["target_tool_id"]) for item in batch], dtype=torch.long),
        "task_id": [item.get("task_id") for item in batch],
        "sample_type": [item.get("sample_type", "retrieval") for item in batch],
        "is_replay": torch.tensor([bool(item.get("is_replay", False)) for item in batch], dtype=torch.bool),
        "target_tool_name": [item.get("target_tool_name") for item in batch],
    }


def load_or_create_split(
    *,
    split_path: str,
    mapping_path: Optional[str],
    seed: int,
    data_root: str,
    max_base_tools: int,
    max_incremental_tools: int,
    full_data: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    if os.path.exists(split_path):
        split, mapping = load_split_and_mapping(split_path, mapping_path, seed)
        effective_mapping_path = mapping_path or _default_mapping_for_existing_split(split_path, split, seed)
        return split, mapping, effective_mapping_path

    raw_by_stage = {
        stage: load_raw_samples(stage, "train", data_root=data_root)
        for stage in STAGES
    }
    if full_data:
        for stage in STAGES:
            observed = {str(sample["target_tool_key"]) for sample in raw_by_stage.get(stage, [])}
            tool_keys = load_stage_tool_keys(stage, data_root=data_root)
            missing = [key for key in tool_keys if key not in observed]
            raw_by_stage[stage].extend(
                {
                    "query_text": "",
                    "target_tool_name": key,
                    "target_tool_key": key,
                    "source_target_id": None,
                    "task_id": stage,
                    "_tool_only": True,
                }
                for key in missing
            )
            print(
                f"[tools] {stage}: dictionary_tools={len(tool_keys)} "
                f"observed_in_train={len(observed)} added_tool_only={len(missing)}"
            )

    return create_or_load_sampled_split(
        train_samples_by_stage=raw_by_stage,
        split_path=split_path,
        mapping_path=mapping_path,
        seed=seed,
        max_base_tools=max_base_tools,
        max_incremental_tools=max_incremental_tools,
    )


def _default_mapping_for_existing_split(split_path: str, split: Dict[str, Any], seed: int) -> str:
    from .core_utils import default_mapping_path

    return default_mapping_path(split_path, int(split.get("seed", seed)))


def build_retrieval_samples(
    *,
    stage: str,
    split: str,
    mapping: Dict[str, Any],
    data_root: str,
    max_samples_per_tool: int,
    seed: int,
) -> List[Dict[str, Any]]:
    raw = load_raw_samples(stage, split, data_root=data_root)
    task_ids = current_task_tool_ids(stage, mapping["task_to_tool_ids"])
    stage_mapping = mapping.get("stage_tool_to_id", {}).get(stage, mapping["tool_to_id"])
    rows = materialize_samples(
        raw,
        stage_mapping,
        sampled_tool_ids=task_ids,
        max_samples_per_tool=max_samples_per_tool,
        seed=seed + stage_index(stage) * 4099 + (0 if split == "train" else 50000),
    )
    return [
        {
            "input_text": item["query_text"],
            "target_tool_id": int(item["target_tool_id"]),
            "target_tool_name": item.get("target_tool_name"),
            "task_id": item.get("task_id", stage),
            "sample_type": "retrieval",
            "is_replay": False,
        }
        for item in rows
    ]


def build_eval_retrieval_samples(
    *,
    eval_task: str,
    mapping: Dict[str, Any],
    data_root: str,
    max_eval_samples_per_tool: int,
    seed: int,
    filter_train_overlap: bool = False,
) -> List[Dict[str, Any]]:
    samples = build_retrieval_samples(
        stage=eval_task,
        split="eval",
        mapping=mapping,
        data_root=data_root,
        max_samples_per_tool=max_eval_samples_per_tool,
        seed=seed + 50000 + stage_index(eval_task) * 1291,
    )
    if not filter_train_overlap:
        return samples
    train_queries = {
        str(item.get("query_text", ""))
        for item in load_raw_samples(eval_task, "train", data_root=data_root)
    }
    filtered = [item for item in samples if str(item.get("input_text", "")) not in train_queries]
    print(
        f"[eval_filter] {eval_task}: removed_train_overlap={len(samples) - len(filtered)} "
        f"remaining={len(filtered)}"
    )
    return filtered


def _candidate_tool_paths(stage: str, data_root: str) -> List[Path]:
    root = Path(data_root)
    stage = check_stage(stage)
    if stage == "base":
        return [
            root / "train" / "raw" / "train_tools_with_id.json",
            root / "base" / "raw" / "train_tools_with_id.json",
        ]
    return [
        root / stage / "clusters" / f"{stage}_tools_with_id.json",
        root / stage / "raw" / f"{stage}_tools_with_id.json",
        root / stage / "clusters" / f"toolret_{stage}_tools_with_id.json",
        root / stage / "raw" / f"toolret_{stage}_tools_with_id.json",
    ]


def _as_record_list_with_key(data: Any) -> List[Tuple[Optional[str], Dict[str, Any]]]:
    if isinstance(data, list):
        return [(None, x) for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        rows = []
        for key, value in data.items():
            if isinstance(value, dict):
                item = dict(value)
                item.setdefault("tool_id", key)
                rows.append((str(key), item))
        return rows
    return []


def _stable_json(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except TypeError:
        return str(value)


def _extract_text_segment(text: str, start: str, end_markers: Iterable[str]) -> str:
    lower = text.lower()
    start_token = start.lower()
    pos = lower.find(start_token)
    if pos < 0:
        return ""
    begin = pos + len(start)
    ends = []
    for marker in end_markers:
        marker_pos = lower.find(marker.lower(), begin)
        if marker_pos >= 0:
            ends.append(marker_pos)
    end = min(ends) if ends else len(text)
    return text[begin:end].strip(" .\n\t")


def _parse_raw_tool_text(text: str) -> Dict[str, str]:
    text = str(text).strip()
    tool_match = re.search(r"Tool:\s*(.*?)\.(?:\s*Description:|\s*API:)", text)
    api_match = re.search(r"API:\s*(.*?)\.(?:\s*API Description:|$)", text)
    tool_name = tool_match.group(1).strip().rstrip(".") if tool_match else ""
    api_name = api_match.group(1).strip() if api_match else ""
    description_start = text.find("Description:")
    if description_start >= 0 and api_match:
        description = text[description_start + len("Description:") : api_match.start()].strip(" .\n\t")
    else:
        description = _extract_text_segment(text, "Description:", [". API:", "\nAPI:"])
    api_description = _extract_text_segment(text, "API Description:", [])
    return {
        "tool_name": tool_name,
        "description": description,
        "api_name": api_name,
        "api_description": api_description,
        "raw_text": text,
    }


def _tool_text_from_record(record: Dict[str, Any], fallback_identifier: str) -> str:
    raw_text = record.get("text")
    parsed = _parse_raw_tool_text(raw_text) if isinstance(raw_text, str) else {}
    tool_name = (
        record.get("tool_name")
        or record.get("name")
        or parsed.get("tool_name")
        or fallback_identifier
    )
    api_name = record.get("api_name") or record.get("api") or parsed.get("api_name") or ""
    description = (
        record.get("tool_description")
        or record.get("description")
        or record.get("api_description")
        or parsed.get("description")
        or parsed.get("api_description")
        or raw_text
        or tool_name
    )
    schema = (
        record.get("tool_schema")
        or record.get("schema")
        or record.get("parameters")
        or record.get("api_schema")
        or raw_text
        or record
    )
    category = record.get("l1_domain") or record.get("l2_domain") or record.get("category") or record.get("l1") or record.get("l2") or ""
    api_desc = record.get("api_description") or parsed.get("api_description") or ""
    parts = [
        f"Tool Name: {tool_name}",
        f"API Name: {api_name}",
        f"Description: {description}",
        f"API Description: {api_desc}",
        f"Schema: {_stable_json(schema)}",
    ]
    if category:
        parts.append(f"Category: {category}")
    return "\n".join(parts)


def load_tool_texts_by_key(stage: str, data_root: str = "data") -> Dict[str, str]:
    stage = check_stage(stage)
    for path in _candidate_tool_paths(stage, data_root):
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        out: Dict[str, str] = {}
        for raw_key, record in _as_record_list_with_key(data):
            tool_key = tool_name_from_record(record)
            if not tool_key:
                name = record.get("tool_name") or record.get("name")
                api = record.get("api_name") or record.get("api")
                if name is not None:
                    tool_key = canonical_tool_name(str(name), str(api) if api is not None else None)
            if not tool_key:
                continue
            out[str(tool_key)] = _tool_text_from_record(record, str(tool_key or raw_key or "unknown_tool"))
        if out:
            print(f"[tools] {stage}: loaded {len(out)} tool_text entries from {path}")
            return out
    print(f"[tools] {stage}: no tool metadata file found; indexing text will use id_to_tool fallback")
    return {}


def load_tool_texts_by_id(stage: str, data_root: str = "data") -> Dict[int, str]:
    """Load tool metadata without collapsing duplicate ToolHCL name/API pairs."""
    stage = check_stage(stage)
    for path in _candidate_tool_paths(stage, data_root):
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        out: Dict[int, str] = {}
        for raw_key, record in _as_record_list_with_key(data):
            raw_id = record.get("tool_id", record.get("id", raw_key))
            try:
                tool_id = int(raw_id)
            except (TypeError, ValueError):
                continue
            fallback = tool_name_from_record(record) or str(raw_key or tool_id)
            out[tool_id] = _tool_text_from_record(record, str(fallback))
        if out:
            print(f"[tools] {stage}: loaded {len(out)} id-preserving tool_text entries from {path}")
            return out
    return {}


def build_indexing_samples(
    *,
    stage: str,
    mapping: Dict[str, Any],
    data_root: str,
) -> List[Dict[str, Any]]:
    stage = check_stage(stage)
    id_to_tool = {int(k): str(v) for k, v in mapping["id_to_tool"].items()}
    task_ids = current_task_tool_ids(stage, mapping["task_to_tool_ids"])
    tool_texts = load_tool_texts_by_key(stage, data_root=data_root)
    tool_texts_by_id = load_tool_texts_by_id(stage, data_root=data_root)
    samples: List[Dict[str, Any]] = []
    missing = 0
    for tool_id in task_ids:
        tool_id = int(tool_id)
        tool_key = id_to_tool.get(tool_id, f"id:{tool_id}")
        text = tool_texts_by_id.get(tool_id) or tool_texts.get(tool_key)
        if not text:
            missing += 1
            text = "\n".join(
                [
                    f"Tool Name: {tool_key}",
                    "Description: ",
                    f"Schema: {tool_key}",
                ]
            )
        samples.append(
            {
                "input_text": text,
                "target_tool_id": tool_id,
                "target_tool_name": tool_key,
                "task_id": stage,
                "sample_type": "indexing",
                "is_replay": False,
            }
        )
    if missing:
        print(f"[tools] {stage}: indexing fallback used for {missing}/{len(task_ids)} sampled tools")
    return samples


def sample_rows(
    rows: List[Dict[str, Any]],
    n: int,
    seed: int,
    *,
    replace: bool = False,
) -> List[Dict[str, Any]]:
    if n <= 0 or not rows:
        return []
    rng = random.Random(seed)
    if replace and len(rows) < n:
        return [dict(rng.choice(rows)) for _ in range(n)]
    if len(rows) <= n:
        return [dict(x) for x in rows]
    idxs = sorted(rng.sample(range(len(rows)), n))
    return [dict(rows[i]) for i in idxs]
