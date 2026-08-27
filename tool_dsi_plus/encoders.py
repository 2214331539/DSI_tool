import os
import json
import sys
import hashlib
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


def _path_fingerprint(path: str) -> str:
    try:
        resolved = Path(path).expanduser().resolve()
        stat = resolved.stat()
        value = f"{resolved}|{stat.st_size}|{stat.st_mtime_ns}"
    except OSError:
        value = str(path)
    return hashlib.sha256(value.encode("utf-8", errors="ignore")).hexdigest()[:16]


def encoder_cache_signature(encoder: nn.Module) -> str:
    """Identify every frozen encoder input that can change cached embeddings."""
    query_proj_source = str(getattr(encoder, "query_proj_source", "none"))
    payload = {
        "backend": str(getattr(encoder, "backend", type(encoder).__name__)),
        "model_name": str(getattr(encoder, "model_name", "unknown")),
        "embedding_source": str(getattr(encoder, "embedding_source", "unknown")),
        "query_proj_source": query_proj_source,
        "query_proj_fingerprint": _path_fingerprint(query_proj_source),
        "max_length": int(getattr(encoder, "max_length", 0)),
        "hidden_dim": int(getattr(encoder, "hidden_dim", 0)),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

def _load_toolhcl_config_attr(attr: str) -> Optional[str]:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ToolHCHL"))
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        import config  # type: ignore

        value = getattr(config, attr, None)
        return str(value) if value is not None else None
    except Exception:
        return None


def resolve_toolhcl_llama_path(model_name: str) -> str:
    if model_name and model_name != "auto":
        return model_name
    configured = _load_toolhcl_config_attr("LLAMA_PATH")
    if configured:
        return configured
    return "ToolHCHL/models_hf/Meta-Llama-3-8B"


class ToolHCLQueryEncoder(nn.Module):
    """Frozen ToolHCL query representation.

    This mirrors `ToolHCHL/models/llm_caller.py::BaseLLMCallerImpl` in
    embedding-only mode:

    token embeddings -> LayerNorm -> attention-mask mean pooling -> query_proj

    The output dimension is ToolHCL's router dimension, 384 by default.
    """

    def __init__(
        self,
        model_name_or_path: str,
        device: torch.device,
        router_dim: int = 384,
        query_proj_ckpt: Optional[str] = None,
        max_length: int = 512,
    ):
        super().__init__()
        from safetensors import safe_open
        from transformers import AutoConfig, AutoTokenizer

        self.model_name = model_name_or_path
        self.router_dim = int(router_dim)
        self.max_length = int(max_length)
        dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
        hidden_dim = int(config.hidden_size)
        index_path = os.path.join(model_name_or_path, "model.safetensors.index.json")
        if os.path.isfile(index_path):
            with open(index_path, "r", encoding="utf-8") as handle:
                weight_map = json.load(handle).get("weight_map", {})
            embedding_key = next(
                (key for key in ("model.embed_tokens.weight", "transformer.wte.weight") if key in weight_map),
                None,
            )
            if embedding_key is None:
                raise KeyError(f"Input embedding weight is missing from {index_path}")
            tensor_path = os.path.join(model_name_or_path, weight_map[embedding_key])
        else:
            tensor_path = os.path.join(model_name_or_path, "model.safetensors")
            embedding_key = "model.embed_tokens.weight"
        if not os.path.isfile(tensor_path):
            raise FileNotFoundError(f"Cannot find ToolHCL embedding checkpoint shard: {tensor_path}")
        with safe_open(tensor_path, framework="pt", device="cpu") as handle:
            if embedding_key not in handle.keys():
                raise KeyError(f"{embedding_key} is missing from {tensor_path}")
            embedding_weight = handle.get_tensor(embedding_key).to(device=device, dtype=dtype)
        self.token_embedding = nn.Embedding.from_pretrained(embedding_weight, freeze=True)
        self.embedding_source = f"{tensor_path}:{embedding_key}"
        print(
            f"[encoder] loaded ToolHCL input embeddings only shape={tuple(embedding_weight.shape)} "
            f"source={self.embedding_source}"
        )

        self.ln = nn.LayerNorm(hidden_dim, dtype=dtype).to(device)
        self.query_proj = nn.Sequential(
            nn.Linear(hidden_dim, 1024, dtype=dtype),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(1024, self.router_dim, dtype=dtype),
        ).to(device)
        self.hidden_dim = self.router_dim
        self.backend = "toolhcl"
        self.query_proj_source = "initialized"

        if query_proj_ckpt:
            self.load_query_proj_checkpoint(query_proj_ckpt)

        self.eval()
        for param in self.parameters():
            param.requires_grad = False

    def load_query_proj_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt.get("query_proj_state_dict", ckpt)
        if not isinstance(state, dict):
            raise ValueError(f"Cannot load query_proj_state_dict from {path}")
        self.query_proj.load_state_dict(state, strict=True)
        self.query_proj_source = path
        print(f"[encoder] loaded ToolHCL query_proj from {path}")

    @torch.no_grad()
    def forward(self, texts: list[str], device: Optional[torch.device] = None) -> torch.Tensor:
        device = device or self.token_embedding.weight.device
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        ).to(device)
        embeddings = self.token_embedding(inputs.input_ids)
        embeddings = self.ln(embeddings)
        mask = inputs.attention_mask.unsqueeze(-1).expand(embeddings.size()).to(embeddings.dtype)
        pooled = (embeddings * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        q = self.query_proj(pooled.to(next(self.query_proj.parameters()).dtype))
        return q.float()


def build_text_encoder(
    backend: str,
    model_name: str,
    hidden_dim: int,
    device: torch.device,
    *,
    llm_pooling: str = "embedding_only",
    toolhcl_query_proj_ckpt: Optional[str] = None,
    encoder_max_length: int = 512,
) -> nn.Module:
    backend = backend.lower()
    if backend == "toolhcl_llm":
        backend = "toolhcl"
    if backend != "toolhcl":
        raise ValueError(
            "This reproducible V9 release supports only --encoder_backend toolhcl. "
            "The published ToolRet protocol uses the ToolHCL representation exclusively."
        )

    if backend == "toolhcl":
        model_path = resolve_toolhcl_llama_path(model_name)
        encoder = ToolHCLQueryEncoder(
            model_name_or_path=model_path,
            device=device,
            router_dim=384,
            query_proj_ckpt=toolhcl_query_proj_ckpt,
            max_length=encoder_max_length,
        )
        if encoder.query_proj_source == "initialized":
            print(
                "[encoder] ToolHCL query_proj checkpoint not provided; "
                "using ToolHCL query_proj architecture with frozen initialized weights."
            )
        return encoder

    raise AssertionError("unreachable")
