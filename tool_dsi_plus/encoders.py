import os
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from tool_l2p.model import HashingTextEncoder, SentenceTransformerTextEncoder, resolve_toolhcl_embedder_path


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
    ):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name_or_path
        self.router_dim = int(router_dim)
        dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.llm = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
            trust_remote_code=True,
        ).to(device)
        self.llm.eval()
        for param in self.llm.parameters():
            param.requires_grad = False

        hidden_dim = int(self.llm.config.hidden_size)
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
        device = device or next(self.llm.parameters()).device
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(device)
        embeddings = self.llm.model.embed_tokens(inputs.input_ids)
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
) -> nn.Module:
    backend = backend.lower()
    if backend == "toolhcl_llm":
        backend = "toolhcl"
    if backend not in {"toolhcl", "toolhcl_st", "sentence_transformer", "hashing", "auto"}:
        raise ValueError("encoder_backend must be one of toolhcl, toolhcl_st, sentence_transformer, hashing, auto")

    if backend == "toolhcl":
        model_path = resolve_toolhcl_llama_path(model_name)
        encoder = ToolHCLQueryEncoder(
            model_name_or_path=model_path,
            device=device,
            router_dim=384,
            query_proj_ckpt=toolhcl_query_proj_ckpt,
        )
        if encoder.query_proj_source == "initialized":
            print(
                "[encoder] ToolHCL query_proj checkpoint not provided; "
                "using ToolHCL query_proj architecture with frozen initialized weights."
            )
        return encoder

    if backend == "toolhcl_st":
        return SentenceTransformerTextEncoder(resolve_toolhcl_embedder_path(model_name), device=device)

    if backend == "sentence_transformer":
        return SentenceTransformerTextEncoder(model_name, device=device)

    if backend == "auto":
        try:
            return SentenceTransformerTextEncoder(model_name, device=device)
        except Exception as exc:
            print(f"[encoder] SentenceTransformer unavailable ({exc}); using hashing debug encoder.")
            return HashingTextEncoder(hidden_dim=hidden_dim)

    print("[encoder] hashing backend is debug-only and must not be used for formal results.")
    return HashingTextEncoder(hidden_dim=hidden_dim)

