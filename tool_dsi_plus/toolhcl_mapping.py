"""Build a ToolHCL-compatible full tool-id manifest for fair baselines."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

from .data_common import canonical_tool_name, load_raw_samples
from .core_utils import save_json

from .utils import STAGES


TARGET_PATTERN = re.compile(r"^<<(.+?)&&(.+?)>>$")


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]", "", str(value)).lower()


def _parse_text_record(text: str) -> Tuple[str, str]:
    # Match ToolHCL's parser exactly. In particular, do not use DOTALL here:
    # descriptions can contain "API:" and would otherwise be mistaken for the
    # record's final API-name field.
    tool_match = re.search(r"Tool:\s*(.*?)\.(?:\s*Description:|\s*API:)", text)
    api_match = re.search(r"API:\s*(.*?)\.(?:\s*API Description:|$)", text)
    return (
        tool_match.group(1).strip().rstrip(".") if tool_match else "",
        api_match.group(1).strip() if api_match else "",
    )


def _metadata_path(stage: str, data_root: str) -> Path:
    root = Path(data_root)
    candidates = (
        [
            root / "train" / "raw" / "train_tools_with_id.json",
            root / "base" / "raw" / "train_tools_with_id.json",
            root / "base" / "raw" / "base_tools_with_id.json",
        ]
        if stage == "base"
        else [
            root / stage / "clusters" / f"{stage}_tools_with_id.json",
            root / stage / "raw" / f"{stage}_tools_with_id.json",
            root / stage / "clusters" / f"toolret_{stage}_tools_with_id.json",
            root / stage / "raw" / f"toolret_{stage}_tools_with_id.json",
        ]
    )
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"No ToolHCL metadata found for {stage}: {candidates}")


def _alias_metadata_paths(stage: str, data_root: str) -> Iterable[Path]:
    root = Path(data_root)
    if stage == "base":
        for path in (
            root / "train" / "raw" / "train_tools_with_id.json",
            root / "base" / "raw" / "train_tools_with_id.json",
            root / "base" / "raw" / "base_tools_with_id.json",
        ):
            if path.exists():
                yield path
        return
    for source in ("clusters", "raw"):
        for filename in (f"{stage}_tools_with_id.json", f"toolret_{stage}_tools_with_id.json"):
            path = root / stage / source / filename
            if path.exists():
                yield path


def _add_aliases_from_path(path: Path, normalized_to_id: Dict[str, int]) -> None:
    """Reproduce config.load_data_mappings' last-write-wins aliases."""
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, list):
        for record in payload:
            if not isinstance(record, dict):
                continue
            tool_name = str(record.get("tool_name") or "")
            api_name = str(record.get("api_name") or "")
            tool_id = record.get("tool_id", record.get("id"))
            if tool_id is not None:
                normalized_to_id[normalize_name(f"{api_name}for{tool_name}")] = int(tool_id)
        return
    if not isinstance(payload, dict):
        return
    for raw_id, record in payload.items():
        text = record.get("text") if isinstance(record, dict) else record if isinstance(record, str) else None
        if not text:
            continue
        tool_name, api_name = _parse_text_record(str(text))
        if tool_name and api_name:
            normalized_to_id[normalize_name(f"{api_name}for{tool_name}")] = int(raw_id)


def _metadata_rows(stage: str, data_root: str) -> Iterable[Tuple[int, str, str]]:
    path = _metadata_path(stage, data_root)
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    items = payload.items() if isinstance(payload, dict) else enumerate(payload)
    for raw_id, record in items:
        if not isinstance(record, dict):
            continue
        tool_id = int(record.get("tool_id", record.get("id", raw_id)))
        tool_name = str(record.get("tool_name") or record.get("name") or "").strip()
        api_name = str(record.get("api_name") or record.get("api") or "").strip()
        if not tool_name or not api_name:
            parsed_tool, parsed_api = _parse_text_record(str(record.get("text", "")))
            tool_name = tool_name or parsed_tool
            api_name = api_name or parsed_api
        if not tool_name or not api_name:
            raise ValueError(f"Cannot parse ToolHCL metadata id={tool_id} from {path}")
        yield tool_id, tool_name, api_name


def _normalized_target_key(canonical: str) -> Optional[str]:
    match = TARGET_PATTERN.match(str(canonical))
    if not match:
        return None
    tool_name, api_name = match.group(1).strip(), match.group(2).strip()
    return normalize_name(f"{api_name}for{tool_name}")


def build_toolhcl_mapping(*, data_root: str, seed: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    task_to_tool_ids: Dict[str, list[int]] = {stage: [] for stage in STAGES}
    id_to_tool: Dict[int, str] = {}
    tool_to_id: Dict[str, int] = {}
    stage_tool_to_id: Dict[str, Dict[str, int]] = {stage: {} for stage in STAGES}

    for stage in STAGES:
        for tool_id, tool_name, api_name in _metadata_rows(stage, data_root):
            canonical = canonical_tool_name(tool_name, api_name)
            task_to_tool_ids[stage].append(tool_id)
            id_to_tool[tool_id] = canonical
            # ToolHCL uses last-write-wins for duplicate normalized name/API pairs.
            tool_to_id[canonical] = tool_id

    all_ids = sorted(id_to_tool)
    if all_ids != list(range(max(all_ids) + 1)):
        raise ValueError("ToolHCL tool ids are not contiguous from zero.")

    unmatched: Dict[str, int] = {}
    for stage in STAGES:
        # Resolve aliases within the source task. A single global text lookup is
        # ambiguous when two stages contain the same normalized tool/API name;
        # stage-qualified lookups preserve ToolHCL's immutable numeric ids.
        normalized_to_id: Dict[str, int] = {}
        for path in _alias_metadata_paths(stage, data_root):
            _add_aliases_from_path(path, normalized_to_id)
        stage_aliases = {
            id_to_tool[int(tool_id)]: int(tool_id)
            for tool_id in task_to_tool_ids[stage]
        }
        misses = 0
        for sample in load_raw_samples(stage, "train", data_root=data_root, verbose=False):
            canonical = str(sample["target_tool_key"])
            normalized = _normalized_target_key(canonical)
            target_id = normalized_to_id.get(normalized) if normalized is not None else None
            if target_id is None:
                misses += 1
                continue
            stage_aliases[canonical] = target_id
        for sample in load_raw_samples(stage, "eval", data_root=data_root, verbose=False):
            canonical = str(sample["target_tool_key"])
            normalized = _normalized_target_key(canonical)
            target_id = normalized_to_id.get(normalized) if normalized is not None else None
            if target_id is None:
                misses += 1
                continue
            stage_aliases[canonical] = target_id
        stage_tool_to_id[stage] = stage_aliases
        tool_to_id.update(stage_aliases)
        unmatched[stage] = misses

    split = {
        "seed": seed,
        "source": "toolhcl_exact_tool_ids",
        **{stage: sorted(task_to_tool_ids[stage]) for stage in STAGES},
        "params": {
            "full_data": True,
            "canonical_aliases": "toolhcl_normalized_last_write_wins",
            "unmatched_raw_labels_skipped_like_toolhcl": unmatched,
        },
    }
    mapping = {
        "seed": seed,
        "source": "toolhcl_exact_tool_ids",
        "num_total_tools": max(all_ids) + 1,
        "tool_to_id": tool_to_id,
        "stage_tool_to_id": stage_tool_to_id,
        "id_to_tool": {str(k): v for k, v in sorted(id_to_tool.items())},
        "task_to_tool_ids": {stage: sorted(ids) for stage, ids in task_to_tool_ids.items()},
    }
    return split, mapping


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", default="../data")
    parser.add_argument("--split_path", required=True)
    parser.add_argument("--mapping_path", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not args.force and (os.path.exists(args.split_path) or os.path.exists(args.mapping_path)):
        raise FileExistsError("Refusing to overwrite an existing split or mapping without --force.")
    split, mapping = build_toolhcl_mapping(data_root=args.data_root, seed=args.seed)
    save_json(split, args.split_path)
    save_json(mapping, args.mapping_path)
    print(f"saved split={args.split_path}")
    print(f"saved mapping={args.mapping_path}")
    print(f"num_total_tools={mapping['num_total_tools']}")
    print("task_counts=", {stage: len(mapping["task_to_tool_ids"][stage]) for stage in STAGES})
    print(f"tool_aliases={len(mapping['tool_to_id'])}")


if __name__ == "__main__":
    main()
