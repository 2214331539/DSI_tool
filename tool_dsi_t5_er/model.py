from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, T5ForConditionalGeneration

from .atomic import assert_tied_embeddings, register_atomic_tokens


class DSIPlusToolT5ER(nn.Module):
    """Full trainable T5 encoder-decoder with one atomic token per ToolHCL ID."""

    def __init__(self, t5: T5ForConditionalGeneration, tokenizer, atomic_token_ids: Sequence[int]):
        super().__init__()
        self.t5 = t5
        self.tokenizer = tokenizer
        self.atomic_token_ids = tuple(int(x) for x in atomic_token_ids)
        self.num_tools = len(self.atomic_token_ids)
        self.t5.config.use_cache = False
        assert_tied_embeddings(self.t5)

    @classmethod
    def from_pretrained_base(
        cls,
        model_path: str,
        num_tools: int,
        *,
        torch_dtype: torch.dtype,
        gradient_checkpointing: bool,
    ) -> "DSIPlusToolT5ER":
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
        t5 = T5ForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch_dtype)
        _, atomic_ids = register_atomic_tokens(tokenizer, num_tools)
        resize_kwargs: dict[str, Any] = {}
        if "mean_resizing" in inspect.signature(t5.resize_token_embeddings).parameters:
            resize_kwargs["mean_resizing"] = False
        t5.resize_token_embeddings(len(tokenizer), **resize_kwargs)
        t5.tie_weights()
        if gradient_checkpointing:
            t5.gradient_checkpointing_enable()
        t5.config.use_cache = False
        model = cls(t5, tokenizer, atomic_ids)
        model.assert_fully_trainable()
        return model

    @classmethod
    def from_stage_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        *,
        torch_dtype: torch.dtype,
        gradient_checkpointing: bool,
    ) -> "DSIPlusToolT5ER":
        checkpoint_dir = Path(checkpoint_dir)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir / "tokenizer", use_fast=True)
        t5 = T5ForConditionalGeneration.from_pretrained(checkpoint_dir / "model", torch_dtype=torch_dtype)
        with (checkpoint_dir / "metadata.json").open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        num_tools = int(metadata.get("num_tools", 13035))
        atomic_tokens = [f"<tool_{tool_id:05d}>" for tool_id in range(num_tools)]
        atomic_ids = [int(x) for x in tokenizer.convert_tokens_to_ids(atomic_tokens)]
        if len(set(atomic_ids)) != num_tools or int(tokenizer.unk_token_id) in atomic_ids:
            raise AssertionError("Checkpoint tokenizer does not contain the complete atomic tool vocabulary")
        if gradient_checkpointing:
            t5.gradient_checkpointing_enable()
        t5.config.use_cache = False
        model = cls(t5, tokenizer, atomic_ids)
        model.assert_fully_trainable()
        return model

    def assert_fully_trainable(self) -> None:
        frozen = [name for name, parameter in self.t5.named_parameters() if not parameter.requires_grad]
        if frozen:
            raise AssertionError(f"Full T5 must be trainable; frozen parameters include {frozen[:5]}")
        total = sum(parameter.numel() for parameter in self.t5.parameters())
        trainable = sum(parameter.numel() for parameter in self.t5.parameters() if parameter.requires_grad)
        if trainable != total or trainable < 200_000_000:
            raise AssertionError(f"Expected a complete trainable T5-Base, got {trainable:,}/{total:,} parameters")

    def parameter_report(self) -> dict[str, int]:
        named = list(self.t5.named_parameters())
        total = sum(parameter.numel() for _, parameter in named)
        trainable = sum(parameter.numel() for _, parameter in named if parameter.requires_grad)
        encoder = sum(parameter.numel() for name, parameter in named if name.startswith("encoder."))
        decoder = sum(parameter.numel() for name, parameter in named if name.startswith("decoder."))
        shared = int(self.t5.shared.weight.numel())
        atomic = self.num_tools * int(self.t5.config.d_model)
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "frozen_parameters": total - trainable,
            "encoder_named_parameters": encoder,
            "decoder_named_parameters": decoder,
            "encoder_trainable_parameters": encoder,
            "decoder_trainable_parameters": decoder,
            "shared_embedding_parameters": shared,
            "atomic_tool_token_parameters": atomic,
        }

    def encode_inputs(
        self,
        texts: Sequence[str],
        *,
        max_length: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=int(max_length),
            return_tensors="pt",
        )
        return {key: value.to(device, non_blocking=True) for key, value in encoded.items()}

    def first_step_logits(
        self,
        texts: Sequence[str],
        *,
        max_length: int,
        device: torch.device,
    ) -> torch.Tensor:
        encoded = self.encode_inputs(texts, max_length=max_length, device=device)
        return self.first_step_logits_from_encoded(encoded, device=device)

    def first_step_logits_from_encoded(
        self,
        encoded: dict[str, torch.Tensor],
        *,
        device: torch.device,
    ) -> torch.Tensor:
        encoded = {key: value.to(device, non_blocking=True) for key, value in encoded.items()}
        batch_size = int(encoded["input_ids"].shape[0])
        decoder_input_ids = torch.full(
            (batch_size, 1),
            int(self.t5.config.decoder_start_token_id),
            dtype=torch.long,
            device=device,
        )
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            outputs = self.t5(
                **encoded,
                decoder_input_ids=decoder_input_ids,
                use_cache=False,
                return_dict=True,
            )
        return outputs.logits[:, 0, :]

    def visible_logits(
        self,
        vocabulary_logits: torch.Tensor,
        visible_global_tool_ids: Sequence[int],
    ) -> torch.Tensor:
        token_ids = torch.tensor(
            [self.atomic_token_ids[int(tool_id)] for tool_id in visible_global_tool_ids],
            dtype=torch.long,
            device=vocabulary_logits.device,
        )
        return vocabulary_logits.index_select(1, token_ids)

    def atomic_loss(
        self,
        texts: Sequence[str],
        target_tool_ids: torch.Tensor,
        visible_global_tool_ids: Sequence[int],
        *,
        max_length: int,
        device: torch.device,
        reduction: str = "mean",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vocabulary_logits = self.first_step_logits(texts, max_length=max_length, device=device)
        return self.atomic_loss_from_vocabulary_logits(
            vocabulary_logits,
            target_tool_ids,
            visible_global_tool_ids,
            device=device,
            reduction=reduction,
        )

    def atomic_loss_from_encoded(
        self,
        encoded: dict[str, torch.Tensor],
        target_tool_ids: torch.Tensor,
        visible_global_tool_ids: Sequence[int],
        *,
        device: torch.device,
        reduction: str = "mean",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vocabulary_logits = self.first_step_logits_from_encoded(encoded, device=device)
        return self.atomic_loss_from_vocabulary_logits(
            vocabulary_logits,
            target_tool_ids,
            visible_global_tool_ids,
            device=device,
            reduction=reduction,
        )

    def atomic_loss_from_vocabulary_logits(
        self,
        vocabulary_logits: torch.Tensor,
        target_tool_ids: torch.Tensor,
        visible_global_tool_ids: Sequence[int],
        *,
        device: torch.device,
        reduction: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.visible_logits(vocabulary_logits, visible_global_tool_ids)
        lookup = torch.full((self.num_tools,), -1, dtype=torch.long, device=device)
        visible = torch.tensor(visible_global_tool_ids, dtype=torch.long, device=device)
        lookup[visible] = torch.arange(len(visible_global_tool_ids), dtype=torch.long, device=device)
        targets = lookup[target_tool_ids.to(device)]
        if bool((targets < 0).any()):
            raise ValueError("A training target is outside the stage-visible tool set")
        return F.cross_entropy(logits.float(), targets, reduction=reduction), logits
