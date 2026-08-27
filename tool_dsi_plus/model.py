from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import build_text_encoder


class DSIPlusToolModel(nn.Module):
    """Classification-style DSI++-Tool model.

    The same frozen encoder maps either query text or tool text to an embedding,
    and a parameterized classifier stores tool ids as output rows.
    """

    def __init__(
        self,
        encoder: nn.Module,
        hidden_dim: int,
        num_tools: int,
        normalize_embeddings: bool = False,
    ):
        super().__init__()
        self.encoder = encoder
        self.hidden_dim = int(hidden_dim)
        self.num_tools = int(num_tools)
        self.normalize_embeddings = bool(normalize_embeddings)
        self.classifier = nn.Linear(self.hidden_dim, self.num_tools)

        for param in self.encoder.parameters():
            param.requires_grad = False

    def classify_embeddings(self, embedding: torch.Tensor) -> torch.Tensor:
        if self.normalize_embeddings:
            embedding = F.layer_norm(embedding, (self.hidden_dim,))
        return self.classifier(embedding)

    def forward(self, input_text: List[str]) -> Dict[str, torch.Tensor]:
        device = self.classifier.weight.device
        self.encoder.eval()
        with torch.no_grad():
            embedding = self.encoder(input_text, device=device)
        embedding = embedding.to(device=device, dtype=self.classifier.weight.dtype)
        logits = self.classify_embeddings(embedding)
        return {
            "logits": logits,
            "embedding": embedding,
            "query_embedding": embedding,
        }

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self


def build_model(
    *,
    encoder_backend: str,
    encoder_model: str,
    hidden_dim: int,
    num_tools: int,
    device: torch.device,
    llm_pooling: str = "embedding_only",
    toolhcl_query_proj_ckpt: Optional[str] = None,
    encoder_max_length: int = 512,
    normalize_embeddings: bool = False,
) -> DSIPlusToolModel:
    encoder = build_text_encoder(
        encoder_backend,
        encoder_model,
        hidden_dim,
        device,
        llm_pooling=llm_pooling,
        toolhcl_query_proj_ckpt=toolhcl_query_proj_ckpt,
        encoder_max_length=encoder_max_length,
    )
    actual_dim = int(getattr(encoder, "hidden_dim", hidden_dim))
    model = DSIPlusToolModel(
        encoder=encoder,
        hidden_dim=actual_dim,
        num_tools=num_tools,
        normalize_embeddings=normalize_embeddings,
    )
    return model.to(device)


def visible_cross_entropy_parts(
    logits: torch.Tensor,
    target_tool_ids: torch.Tensor,
    visible_ids: Iterable[int],
    num_tools: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = logits.device
    visible_tensor = torch.tensor([int(x) for x in visible_ids], dtype=torch.long, device=device)
    if visible_tensor.numel() == 0:
        raise ValueError("visible_ids is empty.")

    target_tool_ids = target_tool_ids.to(device)
    local_lookup = torch.full((int(num_tools),), -1, dtype=torch.long, device=device)
    local_lookup[visible_tensor] = torch.arange(visible_tensor.numel(), dtype=torch.long, device=device)
    target_local = local_lookup[target_tool_ids]
    visible_logits = logits.index_select(1, visible_tensor)
    losses = F.cross_entropy(visible_logits, target_local, reduction="none")
    return losses, visible_logits, target_local


def _mean_masked(losses: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_float = mask.to(dtype=losses.dtype)
    return (losses * mask_float).sum() / mask_float.sum().clamp(min=1.0)


def dsi_plus_loss(
    outputs: Dict[str, torch.Tensor],
    target_tool_ids: torch.Tensor,
    visible_ids: Iterable[int],
    num_tools: int,
    *,
    sample_types: Optional[List[str]] = None,
    is_replay: Optional[torch.Tensor] = None,
    alpha_retrieval: float = 1.0,
    alpha_indexing: float = 1.0,
    alpha_replay: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor | float]]:
    losses, _, _ = visible_cross_entropy_parts(outputs["logits"], target_tool_ids, visible_ids, num_tools)
    device = losses.device
    weights = torch.ones_like(losses)

    if sample_types is not None:
        type_weights = [
            float(alpha_indexing) if str(sample_type) == "indexing" else float(alpha_retrieval)
            for sample_type in sample_types
        ]
        weights = torch.tensor(type_weights, dtype=losses.dtype, device=device)

    replay_mask = is_replay.to(device).bool() if is_replay is not None else torch.zeros_like(losses, dtype=torch.bool)
    weights = weights * torch.where(
        replay_mask,
        torch.as_tensor(float(alpha_replay), dtype=weights.dtype, device=device),
        torch.ones((), dtype=weights.dtype, device=device),
    )

    loss = torch.sum(weights * losses) / torch.clamp(weights.sum(), min=1e-12)

    if sample_types is None:
        retrieval_mask = torch.ones_like(losses, dtype=torch.bool)
        indexing_mask = torch.zeros_like(losses, dtype=torch.bool)
    else:
        retrieval_mask = torch.tensor([str(x) == "retrieval" for x in sample_types], dtype=torch.bool, device=device)
        indexing_mask = torch.tensor([str(x) == "indexing" for x in sample_types], dtype=torch.bool, device=device)
    current_mask = ~replay_mask

    return loss, {
        "loss": loss.detach(),
        "loss_ce": losses.mean().detach(),
        "loss_retrieval": _mean_masked(losses, retrieval_mask).detach(),
        "loss_indexing": _mean_masked(losses, indexing_mask).detach(),
        "loss_replay": _mean_masked(losses, replay_mask).detach(),
        "loss_current": _mean_masked(losses, current_mask).detach(),
        "candidate_count_mean": float(len([int(x) for x in visible_ids])),
    }


def checkpoint_config(
    model: DSIPlusToolModel,
    *,
    stage: str,
    encoder_backend: str,
    encoder_model: str,
    llm_pooling: str,
    split_path: str,
    mapping_path: str,
    optimizer: str,
    use_indexing_task: bool,
    replay: bool,
    toolhcl_query_proj_ckpt: Optional[str] = None,
    encoder_max_length: int = 512,
) -> Dict[str, object]:
    actual_backend = getattr(model.encoder, "backend", encoder_backend)
    actual_model = getattr(model.encoder, "model_name", encoder_model)
    return {
        "baseline": "dsi_plus_tool",
        "stage": stage,
        "encoder_backend": actual_backend,
        "encoder_model": actual_model,
        "llm_pooling": llm_pooling,
        "hidden_dim": model.hidden_dim,
        "num_tools": model.num_tools,
        "split_path": split_path,
        "mapping_path": mapping_path,
        "optimizer": optimizer,
        "use_indexing_task": bool(use_indexing_task),
        "replay": bool(replay),
        "toolhcl_query_proj_ckpt": toolhcl_query_proj_ckpt,
        "encoder_hidden_dim": model.hidden_dim,
        "encoder_max_length": int(encoder_max_length),
        "normalize_embeddings": bool(model.normalize_embeddings),
    }


def save_checkpoint(
    path: str,
    model: DSIPlusToolModel,
    config: Dict[str, object],
    extra: Optional[Dict[str, object]] = None,
) -> None:
    trainable_state = {
        key: value
        for key, value in model.state_dict().items()
        if not key.startswith("encoder.")
    }
    payload = {
        "model_state": trainable_state,
        "config": config,
    }
    encoder_state: Dict[str, Dict[str, torch.Tensor]] = {}
    if hasattr(model.encoder, "ln"):
        encoder_state["ln"] = {
            key: value.detach().cpu()
            for key, value in model.encoder.ln.state_dict().items()
        }
    if hasattr(model.encoder, "query_proj"):
        encoder_state["query_proj"] = {
            key: value.detach().cpu()
            for key, value in model.encoder.query_proj.state_dict().items()
        }
    if encoder_state:
        payload["frozen_encoder_state"] = encoder_state
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint_model(
    path: str,
    device: torch.device,
    encoder_backend_override: Optional[str] = None,
    toolhcl_query_proj_ckpt_override: Optional[str] = None,
    encoder_max_length_override: Optional[int] = None,
) -> Tuple[DSIPlusToolModel, Dict[str, object], Dict[str, object]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    config = dict(ckpt.get("config", {}))
    if not config:
        raise ValueError(f"Checkpoint {path} does not contain a config.")

    backend = encoder_backend_override or str(config.get("encoder_backend", "auto"))
    toolhcl_query_proj_ckpt = toolhcl_query_proj_ckpt_override or config.get("toolhcl_query_proj_ckpt")
    encoder_max_length = int(encoder_max_length_override or config.get("encoder_max_length", 512))
    model = build_model(
        encoder_backend=backend,
        encoder_model=str(config.get("encoder_model", "auto")),
        hidden_dim=int(config["hidden_dim"]),
        num_tools=int(config["num_tools"]),
        device=device,
        llm_pooling=str(config.get("llm_pooling", "embedding_only")),
        toolhcl_query_proj_ckpt=str(toolhcl_query_proj_ckpt) if toolhcl_query_proj_ckpt else None,
        encoder_max_length=encoder_max_length,
        normalize_embeddings=bool(config.get("normalize_embeddings", False)),
    )
    frozen_encoder_state = ckpt.get("frozen_encoder_state", {})
    if isinstance(frozen_encoder_state, dict):
        if "ln" in frozen_encoder_state and hasattr(model.encoder, "ln"):
            model.encoder.ln.load_state_dict(frozen_encoder_state["ln"], strict=True)
        if "query_proj" in frozen_encoder_state and hasattr(model.encoder, "query_proj"):
            model.encoder.query_proj.load_state_dict(frozen_encoder_state["query_proj"], strict=True)
    incompatible = model.load_state_dict(ckpt["model_state"], strict=False)
    non_encoder_missing = [key for key in incompatible.missing_keys if not key.startswith("encoder.")]
    if non_encoder_missing or incompatible.unexpected_keys:
        raise ValueError(
            f"Checkpoint state mismatch for {path}: missing={non_encoder_missing} "
            f"unexpected={incompatible.unexpected_keys}"
        )
    model.to(device)
    return model, config, ckpt
