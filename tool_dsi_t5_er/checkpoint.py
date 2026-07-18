from __future__ import annotations

import os
import shutil
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from .common import ensure_dir, load_json, save_json


REQUIRED_CHECKPOINT_ARTIFACTS = (
    "split.json",
    "tool_mapping.json",
    "data_manifest.json",
    "replay_manifest.json",
    "data_integrity.json",
    "gradient_diagnostics.json",
    "training_history.json",
    "atomic/global_tool_id_to_atomic_token.json",
    "atomic/atomic_token_id_to_global_tool_id.json",
    "atomic/stage_visible_atomic_token_ids.json",
)


def _artifact_path(root: Path, name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".json":
        raise ValueError(f"Unsafe checkpoint artifact name: {name!r}")
    return root / "artifacts" / relative


def _write_artifacts(root: Path, artifacts: dict[str, Any]) -> None:
    for name, payload in artifacts.items():
        save_json(payload, _artifact_path(root, name))


def save_snapshot(
    path: str | Path,
    model,
    *,
    metadata: dict[str, Any],
    optimizer=None,
    artifacts: dict[str, Any] | None = None,
) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    temporary = path.parent / f".{path.name}.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    ensure_dir(temporary / "model")
    ensure_dir(temporary / "tokenizer")
    model.t5.save_pretrained(temporary / "model", safe_serialization=True)
    model.tokenizer.save_pretrained(temporary / "tokenizer")
    save_json(metadata, temporary / "metadata.json")
    if artifacts:
        _write_artifacts(temporary, artifacts)
    if optimizer is not None:
        torch.save(optimizer.state_dict(), temporary / "optimizer.pt")
    if path.exists() or path.is_symlink():
        if path.is_symlink() or path.is_file():
            path.unlink()
        else:
            shutil.rmtree(path)
    os.replace(temporary, path)
    return path


def write_checkpoint_artifacts(path: str | Path, artifacts: dict[str, Any]) -> Path:
    """Atomically add reproducibility JSON files to an existing stage snapshot."""
    checkpoint = resolve_checkpoint(path)
    _write_artifacts(checkpoint, artifacts)
    return checkpoint


def verify_checkpoint_artifacts(path: str | Path) -> dict[str, Any]:
    """Prove that a checkpoint carries the stage data/mapping state needed to audit it."""
    checkpoint = resolve_checkpoint(path)
    missing = [name for name in REQUIRED_CHECKPOINT_ARTIFACTS if not _artifact_path(checkpoint, name).is_file()]
    if missing:
        raise FileNotFoundError(f"Checkpoint is missing required artifacts: {missing}")

    metadata = read_metadata(checkpoint)
    mapping = load_json(_artifact_path(checkpoint, "tool_mapping.json"))
    data_manifest = load_json(_artifact_path(checkpoint, "data_manifest.json"))
    replay_manifest = load_json(_artifact_path(checkpoint, "replay_manifest.json"))
    integrity = load_json(_artifact_path(checkpoint, "data_integrity.json"))
    gradients = load_json(_artifact_path(checkpoint, "gradient_diagnostics.json"))
    history = load_json(_artifact_path(checkpoint, "training_history.json"))
    global_to_atomic = load_json(_artifact_path(checkpoint, "atomic/global_tool_id_to_atomic_token.json"))
    atomic_to_global = load_json(_artifact_path(checkpoint, "atomic/atomic_token_id_to_global_tool_id.json"))
    visible_atomic = load_json(_artifact_path(checkpoint, "atomic/stage_visible_atomic_token_ids.json"))

    stages = ("base", "task1", "task2", "task3")
    stage = str(metadata["stage"])
    if stage not in stages:
        raise AssertionError(f"Invalid checkpoint stage: {stage}")
    num_tools = int(metadata["num_tools"])
    if bool(metadata.get("config", {}).get("save_optimizer_state")) and not (checkpoint / "optimizer.pt").is_file():
        raise FileNotFoundError("Checkpoint config requires optimizer state, but optimizer.pt is missing")
    if int(mapping["num_total_tools"]) != num_tools:
        raise AssertionError("Checkpoint mapping and model disagree on num_tools")
    expected_visible = sorted(
        int(tool_id)
        for task in stages[: stages.index(stage) + 1]
        for tool_id in mapping["task_to_tool_ids"][task]
    )
    if expected_visible != list(range(len(expected_visible))):
        raise AssertionError("Checkpoint visible global IDs are not contiguous from zero")
    if [int(x) for x in metadata["visible_tool_ids"]] != expected_visible:
        raise AssertionError("metadata.json visible_tool_ids disagree with tool mapping")
    if [int(x) for x in data_manifest["visible_tool_ids"]] != expected_visible:
        raise AssertionError("data manifest visible_tool_ids disagree with tool mapping")
    if str(replay_manifest["stage"]) != stage:
        raise AssertionError("Replay manifest stage does not match checkpoint stage")
    if bool(integrity.get("test_sources_present")):
        raise AssertionError("Checkpoint data integrity report indicates test leakage")
    if not history or int(history[-1]["epoch"]) < int(metadata["epoch"]):
        raise AssertionError("Checkpoint training history does not cover its saved epoch")
    if len(global_to_atomic) != num_tools or len(atomic_to_global) != num_tools:
        raise AssertionError("Checkpoint atomic-token manifests are incomplete")
    if len(visible_atomic[stage]) != len(expected_visible):
        raise AssertionError("Checkpoint visible atomic-token manifest has the wrong size")

    required_gradients = (
        "encoder_first",
        "encoder_last",
        "decoder_first",
        "decoder_last",
        "decoder_ffn",
        "shared_embedding",
        "current_atomic_rows",
    )
    if not all(bool(gradients.get(name, {}).get("nonzero")) for name in required_gradients):
        raise AssertionError("Checkpoint does not contain a passing full-Transformer gradient diagnostic")
    if bool(gradients.get("future_atomic_rows", {}).get("nonzero", False)):
        raise AssertionError("Checkpoint diagnostic reports a gradient on future atomic rows")

    return {
        "checkpoint": str(checkpoint),
        "stage": stage,
        "required_artifacts": len(REQUIRED_CHECKPOINT_ARTIFACTS),
        "num_tools": num_tools,
        "num_visible_tools": len(expected_visible),
        "replay_rows": int(replay_manifest.get("num_replay", 0)),
        "verified": True,
    }


def read_metadata(path: str | Path) -> dict[str, Any]:
    return load_json(Path(path).resolve() / "metadata.json")


def update_alias(alias: str | Path, target: str | Path) -> None:
    alias = Path(alias)
    target = Path(target).resolve()
    ensure_dir(alias.parent)
    temporary = alias.parent / f".{alias.name}.tmp-link"
    if temporary.exists() or temporary.is_symlink():
        temporary.unlink()
    temporary.symlink_to(os.path.relpath(target, alias.parent), target_is_directory=True)
    if alias.exists() or alias.is_symlink():
        if alias.is_symlink() or alias.is_file():
            alias.unlink()
        else:
            shutil.rmtree(alias)
    os.replace(temporary, alias)


def resolve_checkpoint(path: str | Path) -> Path:
    path = Path(path)
    if path.is_symlink():
        path = path.resolve()
    if not (path / "model").exists() or not (path / "tokenizer").exists():
        raise FileNotFoundError(f"Not a DSI++-Tool-T5-ER checkpoint: {path}")
    return path


@torch.no_grad()
def verify_loaded_model_matches_snapshot(model, path: str | Path) -> dict[str, Any]:
    """Compare every serialized tensor with the just-loaded T5 parameter exactly."""
    path = resolve_checkpoint(path)
    files = sorted((path / "model").glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors model files under {path / 'model'}")
    serialized: dict[str, tuple[Any, str]] = {}
    with ExitStack() as stack:
        for file in files:
            handle = stack.enter_context(safe_open(file, framework="pt", device="cpu"))
            for key in handle.keys():
                serialized[key] = (handle, key)
        state = model.t5.state_dict()
        checked = 0
        mismatched = []
        missing = []
        for name, (handle, key) in serialized.items():
            if name not in state:
                missing.append(name)
                continue
            expected = handle.get_tensor(key)
            actual = state[name].detach().cpu()
            if expected.dtype != actual.dtype or expected.shape != actual.shape or not torch.equal(expected, actual):
                mismatched.append(name)
            checked += 1
    if missing or mismatched:
        raise AssertionError(
            f"Stage inheritance mismatch: missing={missing[:5]} mismatched={mismatched[:5]}"
        )
    return {
        "serialized_tensors_checked": checked,
        "missing_tensors": len(missing),
        "mismatched_tensors": len(mismatched),
        "exact_match": True,
    }
