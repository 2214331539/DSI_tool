from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from .common import save_json
from .data import load_or_build_exact_mapping
from .model import DSIPlusToolT5ER


FORBIDDEN_MODULES = (
    "tool_dsi_plus.model",
    "tool_dsi_plus.encoders",
    "tool_dsi_plus.train",
    "tool_l2p.model",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify that DSI++-Tool-T5-ER does not load the old feature classifier")
    parser.add_argument("--model_path", default="models/t5-base")
    parser.add_argument("--data_root", default="../data")
    parser.add_argument("--split_path", required=True)
    parser.add_argument("--mapping_path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _, mapping = load_or_build_exact_mapping(
        data_root=args.data_root,
        split_path=args.split_path,
        mapping_path=args.mapping_path,
        seed=args.seed,
    )
    model = DSIPlusToolT5ER.from_pretrained_base(
        args.model_path,
        int(mapping["num_total_tools"]),
        torch_dtype=torch.float32,
        gradient_checkpointing=False,
    )
    top_level_children = [name for name, _ in model.named_children()]
    forbidden_attributes = {
        name: hasattr(model, name)
        for name in ("classifier", "query_proj", "embedding_cache", "encoder_backend")
    }
    forbidden_loaded = [name for name in FORBIDDEN_MODULES if name in sys.modules]
    report = {
        "baseline": "DSI++-Tool-T5-ER",
        "top_level_torch_modules": top_level_children,
        "forbidden_attributes": forbidden_attributes,
        "forbidden_modules_loaded": forbidden_loaded,
        "allowed_reuse": [
            "tool_dsi_plus.toolhcl_mapping (immutable ToolHCL ID mapping only)",
            "tool_l2p.data (raw JSON parsing only)",
        ],
        "num_tools": model.num_tools,
        "parameter_report": model.parameter_report(),
        "passed": (
            top_level_children == ["t5"]
            and not any(forbidden_attributes.values())
            and not forbidden_loaded
            and model.parameter_report()["frozen_parameters"] == 0
        ),
    }
    if not report["passed"]:
        raise AssertionError(f"Old feature-classifier structure leaked into T5-ER: {report}")
    save_json(report, Path(args.output))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
