from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch


STAGES = ("base", "task1", "task2", "task3")


def stage_index(stage: str) -> int:
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {STAGES}")
    return STAGES.index(stage)


def seen_stages(stage: str) -> tuple[str, ...]:
    return STAGES[: stage_index(stage) + 1]


def old_stages(stage: str) -> tuple[str, ...]:
    return STAGES[: stage_index(stage)]


def visible_tool_ids(stage: str, mapping: dict[str, Any]) -> list[int]:
    ids: list[int] = []
    for task in seen_stages(stage):
        ids.extend(int(x) for x in mapping["task_to_tool_ids"][task])
    ids = sorted(ids)
    expected = list(range(len(ids)))
    if ids != expected:
        raise ValueError(f"Visible ToolHCL IDs for {stage} are not contiguous from zero")
    return ids


def current_tool_ids(stage: str, mapping: dict[str, Any]) -> list[int]:
    return [int(x) for x in mapping["task_to_tool_ids"][stage]]


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_json(data: Any, path: str | os.PathLike[str]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def load_json(path: str | os.PathLike[str]) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def stable_int(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def sha256_texts(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def percentile(sorted_values: Sequence[int], quantile: float) -> float:
    if not sorted_values:
        return 0.0
    position = (len(sorted_values) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return float(sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction)
