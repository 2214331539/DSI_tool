from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from .checkpoint import read_metadata, resolve_checkpoint, verify_checkpoint_artifacts
from .common import STAGES, load_json, save_json
from .metrics import METRIC_NAMES


VISIBLE_COUNTS = {"base": 11112, "task1": 11752, "task2": 12392, "task3": 13035}
CURRENT_COUNTS = {"base": 11112, "task1": 640, "task2": 640, "task3": 643}


def _csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _close(left: float, right: float, tolerance: float = 1e-6) -> bool:
    return abs(float(left) - float(right)) <= tolerance


def _check_rank_metrics(row: dict[str, Any], context: str) -> None:
    values = {name: float(row[name]) for name in METRIC_NAMES}
    if not all(math.isfinite(value) and 0.0 <= value <= 100.0 for value in values.values()):
        raise AssertionError(f"Non-finite or out-of-range retrieval metric in {context}: {values}")
    if not values["R@1"] <= values["R@3"] <= values["R@5"]:
        raise AssertionError(f"Recall is not monotonic in {context}: {values}")
    if not values["NDCG@1"] <= values["NDCG@3"] <= values["NDCG@5"]:
        raise AssertionError(f"NDCG is not monotonic in {context}: {values}")
    if not _close(values["R@1"], values["NDCG@1"]):
        raise AssertionError(f"Single-positive R@1 and NDCG@1 disagree in {context}")


def _expected_triangle() -> list[tuple[str, str]]:
    return [
        (checkpoint, task)
        for checkpoint_index, checkpoint in enumerate(STAGES)
        for task in STAGES[: checkpoint_index + 1]
    ]


def _verify_checkpoints(run: Path) -> dict[str, Any]:
    reports = {}
    for index, stage in enumerate(STAGES):
        checkpoint = run / "checkpoints" / f"{stage}.pt"
        resolved = resolve_checkpoint(checkpoint)
        report = verify_checkpoint_artifacts(resolved)
        metadata = read_metadata(resolved)
        if metadata["stage"] != stage:
            raise AssertionError(f"{checkpoint} contains stage={metadata['stage']}")
        if int(metadata["num_tools"]) != 13035:
            raise AssertionError(f"{stage} checkpoint does not contain all 13,035 atomic tools")
        if len(metadata["visible_tool_ids"]) != VISIBLE_COUNTS[stage]:
            raise AssertionError(f"{stage} checkpoint visible count is wrong")
        if len(metadata["current_task_tool_ids"]) != CURRENT_COUNTS[stage]:
            raise AssertionError(f"{stage} checkpoint current-tool count is wrong")
        inheritance = metadata.get("inheritance", {})
        if not bool(inheritance.get("verified")):
            raise AssertionError(f"{stage} checkpoint has no verified inheritance evidence")
        if stage != "base":
            expected_source = STAGES[index - 1]
            if inheritance.get("source_stage") != expected_source or not bool(inheritance.get("exact_match")):
                raise AssertionError(f"{stage} did not exactly inherit {expected_source}: {inheritance}")
        for relative in (
            "artifacts/future_rows.json",
            "artifacts/stage_summary.json",
            "model/config.json",
            "model/model.safetensors",
            "tokenizer/tokenizer.json",
        ):
            if not (resolved / relative).is_file():
                raise FileNotFoundError(resolved / relative)
        future = load_json(resolved / "artifacts" / "future_rows.json")
        last_future = future.get("last_model", future)
        if not bool(future.get("unchanged_exactly")) or not bool(last_future.get("unchanged_exactly")):
            raise AssertionError(f"{stage} future atomic rows changed: {future}")
        reports[stage] = report
    return reports


def _verify_training(run: Path) -> dict[str, Any]:
    rows = _csv(run / "metrics" / "training_time.csv")
    by_stage: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_stage[row["stage"]].append(row)
        if int(row["batches"]) <= 0 or float(row["seconds"]) <= 0:
            raise AssertionError(f"Invalid training-time row: {row}")
        if not math.isfinite(float(row["loss"])) or not math.isfinite(float(row["loss_second"])):
            raise AssertionError(f"Non-finite training loss: {row}")
    if set(by_stage) != set(STAGES):
        raise AssertionError(f"training_time.csv does not cover all stages: {sorted(by_stage)}")

    for stage in STAGES:
        history = load_json(run / "metrics" / f"{stage}_history.json")
        if len(history) != len(by_stage[stage]) or not history:
            raise AssertionError(f"{stage} history/time row count mismatch")
        if [int(row["epoch"]) for row in history] != list(range(1, len(history) + 1)):
            raise AssertionError(f"{stage} epochs are not contiguous from one")
        for record in history:
            actual = record["actual_sampling_counts"]
            if int(actual.get("index_current", 0)) <= 0 or int(actual.get("retrieval_current", 0)) <= 0:
                raise AssertionError(f"{stage} did not sample both indexing and retrieval")
            if stage != "base" and (
                int(actual.get("index_old", 0)) <= 0 or int(actual.get("retrieval_replay", 0)) <= 0
            ):
                raise AssertionError(f"{stage} did not sample old indexing and real-query replay")
            if not bool(record.get("sam_same_effective_batch_verified")):
                raise AssertionError(f"{stage} SAM batch identity check failed")
            validation = record["validation"]["retrieval"]
            aggregation = validation.get("aggregation")
            if stage != "base" and aggregation != "macro_average_across_seen_tasks":
                raise AssertionError(f"{stage} checkpoint selection is not seen-task macro retrieval")
            if stage == "base" and aggregation not in (None, "macro_average_across_seen_tasks"):
                raise AssertionError(f"Unexpected base retrieval aggregation: {aggregation}")

    time_json = load_json(run / "metrics" / "training_time.json")
    expected_seconds = sum(float(row["seconds"]) for row in rows)
    expected_steps = sum(int(row["batches"]) for row in rows)
    if not _close(float(time_json["total_pure_training_seconds"]), expected_seconds):
        raise AssertionError("training_time.json seconds disagree with training_time.csv")
    if int(time_json["total_optimizer_steps"]) != expected_steps:
        raise AssertionError("training_time.json steps disagree with training_time.csv")
    return {
        "epochs_by_stage": {stage: len(by_stage[stage]) for stage in STAGES},
        "total_optimizer_steps": expected_steps,
        "total_pure_training_seconds": expected_seconds,
    }


def _verify_retrieval(run: Path, metrics_payload: dict[str, Any]) -> dict[str, Any]:
    rows = _csv(run / "metrics" / "retrieval_eval_matrix.csv")
    actual_order = [(row["checkpoint_stage"], row["eval_task"]) for row in rows]
    if actual_order != _expected_triangle():
        raise AssertionError(f"Retrieval matrix is not the required triangle/order: {actual_order}")
    data_report = load_json(run / "metrics" / "preflight_data_report.json")
    for row in rows:
        checkpoint = row["checkpoint_stage"]
        task = row["eval_task"]
        context = f"{checkpoint}/{task}"
        if row["checkpoint"] != f"{checkpoint}.pt" or row["mode"] != "global":
            raise AssertionError(f"Wrong checkpoint/mode in {context}")
        if int(row["num_candidates"]) != VISIBLE_COUNTS[checkpoint]:
            raise AssertionError(f"Wrong candidate count in {context}")
        expected_samples = int(data_report[task]["retrieval_eval_mapping"]["mapped"])
        if int(row["num_samples"]) != expected_samples:
            raise AssertionError(f"Wrong eval sample count in {context}")
        if float(row["eval_seconds"]) <= 0:
            raise AssertionError(f"Missing evaluation timing in {context}")
        _check_rank_metrics(row, context)

    payload_rows = metrics_payload.get("retrieval_eval_matrix", [])
    if len(payload_rows) != len(rows):
        raise AssertionError("metrics.json retrieval matrix length disagrees with CSV")
    for csv_row, json_row in zip(rows, payload_rows):
        if (csv_row["checkpoint_stage"], csv_row["eval_task"]) != (
            json_row["checkpoint_stage"], json_row["eval_task"]
        ):
            raise AssertionError("metrics.json retrieval order disagrees with CSV")

    expected_sizes = {
        "current_task_global_eval.csv": 4,
        "final_task3_global_eval.csv": 4,
        "current_task_local_eval.csv": 4,
        "global_eval.csv": 4,
    }
    for name, size in expected_sizes.items():
        if len(_csv(run / "metrics" / name)) != size:
            raise AssertionError(f"{name} does not contain {size} rows")
    return {"rows": len(rows), "triangle": actual_order}


def _verify_indexing(run: Path) -> dict[str, Any]:
    rows = _csv(run / "metrics" / "indexing_eval.csv")
    expected = [(stage, scope) for stage in STAGES for scope in ("current_new", "old", "all_visible")]
    actual = [(row["checkpoint_stage"], row["indexing_scope"]) for row in rows]
    if actual != expected:
        raise AssertionError(f"Indexing matrix order/scopes are incomplete: {actual}")
    for stage, row in ((row["checkpoint_stage"], row) for row in rows):
        if int(row["num_candidates"]) != VISIBLE_COUNTS[stage]:
            raise AssertionError(f"Wrong indexing candidates for {stage}/{row['indexing_scope']}")
        values = [float(row[name]) for name in ("Acc@1", "Hit@3", "Hit@5")]
        if not all(math.isfinite(value) and 0 <= value <= 100 for value in values):
            raise AssertionError(f"Invalid indexing metrics: {row}")
        if not values[0] <= values[1] <= values[2]:
            raise AssertionError(f"Indexing hit rates are not monotonic: {row}")
    return {"rows": len(rows)}


def _verify_topk(run: Path) -> dict[str, Any]:
    rows = _csv(run / "metrics" / "topk_task_distribution.csv")
    by_stage: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_stage[row["checkpoint_stage"]].append(row)
    if set(by_stage) != set(STAGES):
        raise AssertionError("Top-K task distribution does not cover every checkpoint")
    for stage, group in by_stage.items():
        if not _close(sum(float(row["percent"]) for row in group), 100.0, tolerance=1e-4):
            raise AssertionError(f"Top-K distribution percentages do not sum to 100 for {stage}")
        if sum(int(row["count"]) for row in group) <= 0:
            raise AssertionError(f"Top-K distribution is empty for {stage}")
    return {"rows": len(rows)}


def verify_run(run_dir: str | Path) -> dict[str, Any]:
    run = Path(run_dir).resolve()
    required = (
        "config.json",
        "metrics/metrics.json",
        "metrics/continual_metrics.json",
        "metrics/training_time.json",
        "metrics/evaluation_time.json",
        "metrics/preflight_runtime_projection.json",
        "metrics/preflight_runtime_projection.md",
        "metrics/preflight_correctness_audit.json",
        "metrics/summary.md",
        "IMPLEMENTATION_REPORT.md",
        "DATA_REPORT.md",
        "TRAINING_REPORT.md",
        "EVALUATION_REPORT.md",
        "FINAL_SUMMARY.md",
    )
    missing = [name for name in required if not (run / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Formal run is missing required outputs: {missing}")
    metrics_payload = load_json(run / "metrics" / "metrics.json")
    if metrics_payload.get("baseline") != "DSI++-Tool-T5-ER":
        raise AssertionError("metrics.json baseline name is wrong")
    evaluation_time = load_json(run / "metrics" / "evaluation_time.json")
    if float(evaluation_time["total_evaluation_seconds"]) <= 0:
        raise AssertionError("Evaluation timing is missing or invalid")
    runtime_projection = load_json(run / "metrics" / "preflight_runtime_projection.json")
    if float(runtime_projection.get("basis", {}).get("seconds_per_sam_step", 0.0)) <= 0:
        raise AssertionError("Runtime projection has no measured SAM step time")
    if int(runtime_projection.get("checkpoint_measurement", {}).get("bytes", 0)) <= 0:
        raise AssertionError("Runtime projection has no measured checkpoint size")
    if set(runtime_projection.get("stage_projection", {})) != set(STAGES):
        raise AssertionError("Runtime projection does not cover all stages")
    preflight = load_json(run / "metrics" / "preflight_correctness_audit.json")
    if not bool(preflight.get("all_checks_passed")):
        raise AssertionError("Formal preflight correctness audit did not pass")

    report = {
        "run_dir": str(run),
        "checkpoints": _verify_checkpoints(run),
        "training": _verify_training(run),
        "retrieval": _verify_retrieval(run, metrics_payload),
        "indexing": _verify_indexing(run),
        "topk_task_distribution": _verify_topk(run),
        "continual_metrics_present": bool(load_json(run / "metrics" / "continual_metrics.json")),
        "evaluation_seconds": float(evaluation_time["total_evaluation_seconds"]),
        "runtime_projection": runtime_projection,
        "preflight_correctness": preflight,
        "verified": True,
    }
    save_json(report, run / "metrics" / "completion_audit.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify a completed DSI++-Tool-T5-ER full-data run")
    parser.add_argument("--run_dir", required=True)
    args = parser.parse_args()
    print(json.dumps(verify_run(args.run_dir), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
