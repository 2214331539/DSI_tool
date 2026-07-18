from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch

from .common import STAGES, ensure_dir, save_json, visible_tool_ids


def atomic_token(global_tool_id: int) -> str:
    return f"<tool_{int(global_tool_id):05d}>"


def register_atomic_tokens(tokenizer, num_tools: int) -> tuple[list[str], list[int]]:
    tokens = [atomic_token(tool_id) for tool_id in range(int(num_tools))]
    added = tokenizer.add_special_tokens({"additional_special_tokens": tokens})
    token_ids = tokenizer.convert_tokens_to_ids(tokens)
    if len(set(int(x) for x in token_ids)) != num_tools:
        raise AssertionError("Atomic tool tokens do not map one-to-one to tokenizer IDs")
    for token, token_id in zip(tokens, token_ids):
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if encoded != [int(token_id)]:
            raise AssertionError(f"Atomic token {token} encoded as {encoded}, expected [{token_id}]")
    if added not in (0, num_tools):
        raise AssertionError(f"Tokenizer added {added} tokens, expected zero or {num_tools}")
    return tokens, [int(x) for x in token_ids]


def write_atomic_manifests(
    output_dir: str | Path,
    mapping: dict[str, Any],
    tokens: Sequence[str],
    token_ids: Sequence[int],
) -> None:
    output = ensure_dir(output_dir)
    save_json(
        {str(tool_id): tokens[tool_id] for tool_id in range(len(tokens))},
        output / "global_tool_id_to_atomic_token.json",
    )
    save_json(
        {str(token_ids[tool_id]): tool_id for tool_id in range(len(tokens))},
        output / "atomic_token_id_to_global_tool_id.json",
    )
    save_json(
        {
            stage: [token_ids[tool_id] for tool_id in visible_tool_ids(stage, mapping)]
            for stage in STAGES
        },
        output / "stage_visible_atomic_token_ids.json",
    )


def assert_tied_embeddings(model) -> None:
    if model.get_input_embeddings().weight.data_ptr() != model.get_output_embeddings().weight.data_ptr():
        raise AssertionError("T5 shared input embedding and LM head are not tied")


@torch.no_grad()
def atomic_rows(model, token_ids: Sequence[int]) -> torch.Tensor:
    if not token_ids:
        width = int(model.get_input_embeddings().weight.shape[1])
        return torch.empty((0, width), dtype=model.get_input_embeddings().weight.dtype)
    index = torch.tensor(list(token_ids), dtype=torch.long, device=model.get_input_embeddings().weight.device)
    return model.get_input_embeddings().weight.index_select(0, index).detach().cpu().clone()


@torch.no_grad()
def compare_atomic_rows(model, token_ids: Sequence[int], reference: torch.Tensor) -> dict[str, float | int | bool]:
    current = atomic_rows(model, token_ids).float()
    reference = reference.float()
    if current.shape != reference.shape:
        raise AssertionError(f"Atomic row shape changed: {tuple(reference.shape)} -> {tuple(current.shape)}")
    difference = (current - reference).abs()
    max_abs = float(difference.max()) if difference.numel() else 0.0
    return {
        "num_rows": len(token_ids),
        "max_abs_difference": max_abs,
        "unchanged_exactly": bool(max_abs == 0.0),
    }
