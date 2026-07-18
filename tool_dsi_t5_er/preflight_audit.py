from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from .atomic import register_atomic_tokens
from .checkpoint import read_metadata, resolve_checkpoint
from .common import STAGES, load_json, save_json, stage_index
from .data import build_replay_samples, build_retrieval_samples, split_training_validation


EXPECTED_COUNTS = {"base": 11112, "task1": 640, "task2": 640, "task3": 643}


def _gradient_passed(report: dict[str, Any]) -> bool:
    required = (
        "encoder_first",
        "encoder_last",
        "decoder_first",
        "decoder_last",
        "decoder_ffn",
        "shared_embedding",
        "current_atomic_rows",
    )
    return all(bool(report.get(key, {}).get("nonzero")) for key in required) and not bool(
        report.get("future_atomic_rows", {}).get("nonzero", False)
    )


def build_audit(
    *,
    model_path: Path,
    mapping_path: Path,
    overfit_report_path: Path,
    benchmark_run: Path,
    task1_smoke_checkpoint: Path,
    structure_report_path: Path,
    data_root: Path,
) -> dict[str, Any]:
    mapping = load_json(mapping_path)
    mapping["id_to_tool"] = {int(key): value for key, value in mapping["id_to_tool"].items()}
    mapping["tool_to_id"] = {str(key): int(value) for key, value in mapping["tool_to_id"].items()}
    mapping["stage_tool_to_id"] = {
        stage: {str(key): int(value) for key, value in values.items()}
        for stage, values in mapping["stage_tool_to_id"].items()
    }
    mapping["task_to_tool_ids"] = {
        stage: [int(value) for value in mapping["task_to_tool_ids"][stage]] for stage in STAGES
    }
    num_tools = int(mapping["num_total_tools"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    tokens, token_ids = register_atomic_tokens(tokenizer, num_tools)
    atomic = {
        "count": len(tokens),
        "unique_token_ids": len(set(token_ids)),
        "all_encode_to_one_token": all(
            tokenizer.encode(token, add_special_tokens=False) == [token_id]
            for token, token_id in zip(tokens, token_ids)
        ),
    }
    atomic["passed"] = (
        atomic["count"] == 13035
        and atomic["unique_token_ids"] == 13035
        and atomic["all_encode_to_one_token"]
    )

    task_to_ids = {
        stage: [int(value) for value in mapping["task_to_tool_ids"][stage]] for stage in STAGES
    }
    all_ids = sorted(tool_id for values in task_to_ids.values() for tool_id in values)
    global_ids = {
        "num_total_tools": num_tools,
        "stage_counts": {stage: len(task_to_ids[stage]) for stage in STAGES},
        "contiguous_zero_to_13034": all_ids == list(range(13035)),
    }
    global_ids["passed"] = (
        num_tools == 13035
        and global_ids["stage_counts"] == EXPECTED_COUNTS
        and global_ids["contiguous_zero_to_13034"]
    )

    visible_details = {}
    seen: list[int] = []
    visible_passed = True
    for stage in STAGES:
        seen.extend(task_to_ids[stage])
        visible = sorted(seen)
        future = set(range(len(visible), num_tools))
        selected_atomic = {token_ids[tool_id] for tool_id in visible}
        future_atomic = {token_ids[tool_id] for tool_id in future}
        overlap = len(selected_atomic & future_atomic)
        correct = visible == list(range(len(visible))) and overlap == 0
        visible_passed = visible_passed and correct
        visible_details[stage] = {
            "visible_tools": len(visible),
            "future_tools": len(future),
            "visible_future_atomic_overlap": overlap,
            "passed": correct,
        }

    overfit = load_json(overfit_report_path)
    overfit_check = {
        "optimizer": overfit.get("overfit_optimizer"),
        "loss_decreased": bool(overfit.get("loss_decreased")),
        "retrieval_R@1": float(overfit["final_retrieval"]["R@1"]),
        "indexing_Acc@1": float(overfit["final_indexing"]["Acc@1"]),
        "num_samples": int(overfit["final_retrieval"]["num_samples"])
        + int(overfit["final_indexing"]["num_samples"]),
    }
    overfit_check["passed"] = (
        overfit_check["optimizer"] == "SAM(Adafactor)"
        and overfit_check["loss_decreased"]
        and overfit_check["retrieval_R@1"] >= 90.0
        and overfit_check["indexing_Acc@1"] >= 90.0
        and overfit_check["num_samples"] == 128
    )

    benchmark_history = load_json(benchmark_run / "metrics" / "base_history.json")
    benchmark_gradient = load_json(benchmark_run / "metrics" / "base_gradient_test.json")
    benchmark_future = load_json(benchmark_run / "metrics" / "base_future_rows.json")
    benchmark_integrity = load_json(benchmark_run / "manifests" / "base_integrity.json")
    benchmark = {
        "steps": sum(int(row["batches"]) for row in benchmark_history),
        "same_effective_batch": all(
            bool(row.get("sam_same_effective_batch_verified")) for row in benchmark_history
        ),
        "future_rows_unchanged": bool(benchmark_future.get("unchanged_exactly")),
    }
    benchmark["passed"] = (
        100 <= benchmark["steps"] <= 200
        and benchmark["same_effective_batch"]
        and benchmark["future_rows_unchanged"]
    )

    task1_checkpoint = resolve_checkpoint(task1_smoke_checkpoint)
    task1_metadata = read_metadata(task1_checkpoint)
    inheritance = task1_metadata.get("inheritance", {})
    task1_run = task1_checkpoint.parents[3]
    task1_integrity = load_json(task1_run / "manifests" / "task1_integrity.json")
    task1_replay = load_json(task1_run / "manifests" / "task1_replay_manifest.json")
    inheritance_check = {
        "source_stage": inheritance.get("source_stage"),
        "serialized_tensors_checked": int(inheritance.get("serialized_tensors_checked", 0)),
        "missing_tensors": int(inheritance.get("missing_tensors", -1)),
        "mismatched_tensors": int(inheritance.get("mismatched_tensors", -1)),
        "exact_match": bool(inheritance.get("exact_match")),
    }
    inheritance_check["passed"] = (
        inheritance_check["source_stage"] == "base"
        and inheritance_check["serialized_tensors_checked"] > 0
        and inheritance_check["missing_tensors"] == 0
        and inheritance_check["mismatched_tensors"] == 0
        and inheritance_check["exact_match"]
    )

    structure = load_json(structure_report_path)
    leakage = {
        "benchmark_test_sources_present": bool(benchmark_integrity.get("test_sources_present")),
        "task1_test_sources_present": bool(task1_integrity.get("test_sources_present")),
        "task1_replay_rows": int(task1_replay.get("num_replay", 0)),
        "official_split_note": (
            "Exact train/eval content duplicates are reported but retained because they are present in "
            "the shared ToolHCL raw split; no eval source is read for training or replay."
        ),
    }
    training_by_stage = {}
    content_by_stage = {}
    split_passed = True
    for stage in STAGES:
        all_train, _ = build_retrieval_samples(stage, "train", mapping=mapping, data_root=str(data_root))
        train, validation = split_training_validation(
            all_train,
            validation_fraction=0.02,
            seed=42 + stage_index(stage) * 7001,
        )
        evaluation, _ = build_retrieval_samples(stage, "eval", mapping=mapping, data_root=str(data_root))
        training_by_stage[stage] = train
        key = lambda row: (str(row["input_text"]).strip(), int(row["target_tool_id"]))
        train_keys = set(map(key, train))
        validation_keys = set(map(key, validation))
        eval_keys = set(map(key, evaluation))
        overlap = len(train_keys & validation_keys)
        split_passed = split_passed and overlap == 0
        content_by_stage[stage] = {
            "train_rows": len(train),
            "validation_rows": len(validation),
            "eval_rows": len(evaluation),
            "train_validation_content_overlap": overlap,
            "official_train_eval_content_overlap_retained": len(train_keys & eval_keys),
            "validation_eval_content_overlap_from_official_files": len(validation_keys & eval_keys),
        }
    replay_checks = {}
    replay_passed = True
    for stage in STAGES[1:]:
        replay, _ = build_replay_samples(
            stage,
            training_retrieval_by_stage=training_by_stage,
            seed=42,
        )
        non_train = sum(str(row.get("source_split")) != "train" for row in replay)
        replay_checks[stage] = {"rows": len(replay), "non_train_sources": non_train}
        replay_passed = replay_passed and bool(replay) and non_train == 0
    leakage["content_by_stage"] = content_by_stage
    leakage["replay_by_stage"] = replay_checks
    leakage["passed"] = (
        not leakage["benchmark_test_sources_present"]
        and not leakage["task1_test_sources_present"]
        and leakage["task1_replay_rows"] > 0
        and split_passed
        and replay_passed
    )

    checks = {
        "atomic_tokens": atomic,
        "global_ids": global_ids,
        "visible_mask": {"stages": visible_details, "passed": visible_passed},
        "full_transformer_gradients": {
            "details": benchmark_gradient,
            "passed": _gradient_passed(benchmark_gradient),
        },
        "overfit_128": overfit_check,
        "sam_same_batch_and_100_step_smoke": benchmark,
        "stage_inheritance": inheritance_check,
        "data_leakage_and_real_replay": leakage,
        "old_structure_disabled": {
            "details": structure,
            "passed": bool(structure.get("passed")),
        },
        "direct_vs_constrained_generation": {
            "details": overfit["constrained_generation"],
            "passed": bool(overfit["constrained_generation"].get("match")),
        },
    }
    return {
        "baseline": "DSI++-Tool-T5-ER",
        "checks": checks,
        "all_checks_passed": all(bool(check["passed"]) for check in checks.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate DSI++-Tool-T5-ER preflight correctness evidence")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--mapping_path", required=True)
    parser.add_argument("--overfit_report", required=True)
    parser.add_argument("--benchmark_run", required=True)
    parser.add_argument("--task1_smoke_checkpoint", required=True)
    parser.add_argument("--structure_report", required=True)
    parser.add_argument("--data_root", default="../data")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        output.unlink()
    payload = build_audit(
        model_path=Path(args.model_path),
        mapping_path=Path(args.mapping_path),
        overfit_report_path=Path(args.overfit_report),
        benchmark_run=Path(args.benchmark_run),
        task1_smoke_checkpoint=Path(args.task1_smoke_checkpoint),
        structure_report_path=Path(args.structure_report),
        data_root=Path(args.data_root),
    )
    if not payload["all_checks_passed"]:
        raise AssertionError(f"Preflight audit failed: {payload}")
    save_json(payload, output)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
