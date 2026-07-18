from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from huggingface_hub import snapshot_download


REPO_ID = "google-t5/t5-base"
REVISION = "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1"
MODEL_SHA256 = "a90903540cc02cbeb7ff9f823f1a80eb778c7e22426a0e620b01c77a5ec8f5b4"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the pinned official T5-Base checkpoint")
    parser.add_argument("--output_dir", default="models/t5-base")
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    snapshot_download(
        repo_id=REPO_ID,
        revision=REVISION,
        local_dir=output,
        allow_patterns=(
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "spiece.model",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ),
    )
    actual = sha256(output / "model.safetensors")
    if actual != MODEL_SHA256:
        raise RuntimeError(f"T5-Base checksum mismatch: expected {MODEL_SHA256}, got {actual}")
    print(f"downloaded {REPO_ID}@{REVISION} to {output}")
    print(f"model.safetensors sha256={actual}")


if __name__ == "__main__":
    main()
