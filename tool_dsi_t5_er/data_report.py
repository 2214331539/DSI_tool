from __future__ import annotations

import argparse
import statistics
from pathlib import Path
from typing import Any, Sequence

from transformers import AutoTokenizer

from .common import STAGES, percentile, save_json
from .data import build_indexing_samples, build_retrieval_samples, load_or_build_exact_mapping


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit DSI++-Tool-T5-ER data and T5 token lengths")
    parser.add_argument("--model_path", default="models/t5-base")
    parser.add_argument("--data_root", default="../data")
    parser.add_argument("--split_path", required=True)
    parser.add_argument("--mapping_path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--retrieval_max_length", type=int, default=128)
    parser.add_argument("--indexing_max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def length_report(tokenizer, texts: Sequence[str], maximum: int, batch_size: int) -> dict[str, Any]:
    lengths: list[int] = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            list(texts[start : start + batch_size]),
            add_special_tokens=True,
            truncation=False,
            return_length=True,
        )
        lengths.extend(int(value) for value in encoded["length"])
    ordered = sorted(lengths)
    truncated = sum(value > maximum for value in ordered)
    return {
        "num_samples": len(ordered),
        "min": min(ordered) if ordered else 0,
        "mean": statistics.fmean(ordered) if ordered else 0.0,
        "p50": percentile(ordered, 0.50),
        "p90": percentile(ordered, 0.90),
        "p95": percentile(ordered, 0.95),
        "p99": percentile(ordered, 0.99),
        "max": max(ordered) if ordered else 0,
        "configured_max_length": maximum,
        "truncated_samples": truncated,
        "truncation_ratio": truncated / max(len(ordered), 1),
    }


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    _, mapping = load_or_build_exact_mapping(
        data_root=args.data_root,
        split_path=args.split_path,
        mapping_path=args.mapping_path,
        seed=args.seed,
    )
    report: dict[str, Any] = {}
    for stage in STAGES:
        train, train_summary = build_retrieval_samples(stage, "train", mapping=mapping, data_root=args.data_root)
        test, test_summary = build_retrieval_samples(stage, "eval", mapping=mapping, data_root=args.data_root)
        indexing = build_indexing_samples(stage, mapping=mapping, data_root=args.data_root)
        report[stage] = {
            "retrieval_train_mapping": train_summary,
            "retrieval_eval_mapping": test_summary,
            "retrieval_train_tokens": length_report(
                tokenizer, [row["input_text"] for row in train], args.retrieval_max_length, args.batch_size
            ),
            "retrieval_eval_tokens": length_report(
                tokenizer, [row["input_text"] for row in test], args.retrieval_max_length, args.batch_size
            ),
            "indexing_tokens": length_report(
                tokenizer, [row["input_text"] for row in indexing], args.indexing_max_length, args.batch_size
            ),
        }
        print(stage, report[stage], flush=True)
    save_json(report, args.output)


if __name__ == "__main__":
    main()
