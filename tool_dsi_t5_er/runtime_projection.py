from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .common import STAGES, save_json


DEFAULT_STEPS = {"base": 20253, "task1": 2094, "task2": 2221, "task3": 2056}
DEFAULT_MAX_EPOCHS = {"base": 5, "task1": 10, "task2": 10, "task3": 10}


def _tree_bytes(path: Path) -> tuple[int, dict[str, int]]:
    path = path.resolve()
    by_component: dict[str, int] = {}
    total = 0
    for file in path.rglob("*"):
        if not file.is_file():
            continue
        size = file.stat().st_size
        total += size
        component = file.relative_to(path).parts[0]
        by_component[component] = by_component.get(component, 0) + size
    return total, by_component


def _parse_assignments(values: list[str], defaults: dict[str, int]) -> dict[str, int]:
    output = dict(defaults)
    for value in values:
        stage, raw = value.split("=", 1)
        if stage not in STAGES or int(raw) <= 0:
            raise ValueError(f"Invalid stage assignment: {value}")
        output[stage] = int(raw)
    return output


def build_projection(
    *,
    benchmark_summary: Path,
    benchmark_training_csv: Path,
    checkpoint: Path,
    steps: dict[str, int],
    max_epochs: dict[str, int],
) -> dict[str, Any]:
    summary = json.loads(benchmark_summary.read_text(encoding="utf-8"))
    with benchmark_training_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    total_steps = sum(int(row["batches"]) for row in rows)
    pure_seconds = sum(float(row["seconds"]) for row in rows)
    if total_steps <= 0 or pure_seconds <= 0:
        raise ValueError("Benchmark training CSV contains no timed optimizer steps")
    seconds_per_step = pure_seconds / total_steps
    snapshot_bytes, components = _tree_bytes(checkpoint)
    stage_projection = {}
    for stage in STAGES:
        epoch_seconds = steps[stage] * seconds_per_step
        stage_projection[stage] = {
            "sam_steps_per_epoch": steps[stage],
            "configured_max_epochs": max_epochs[stage],
            "estimated_pure_training_seconds_per_epoch": epoch_seconds,
            "estimated_pure_training_hours_per_epoch": epoch_seconds / 3600.0,
            "estimated_max_pure_training_seconds": epoch_seconds * max_epochs[stage],
            "estimated_max_pure_training_hours": epoch_seconds * max_epochs[stage] / 3600.0,
        }
    return {
        "basis": {
            "benchmark_steps": total_steps,
            "pure_training_seconds": pure_seconds,
            "seconds_per_sam_step": seconds_per_step,
            "effective_samples_per_second": float(rows[-1]["samples_per_second"]),
            "peak_gpu_memory_gib": float(summary["peak_gpu_memory_gib"]),
        },
        "checkpoint_measurement": {
            "path": str(checkpoint.resolve()),
            "bytes": snapshot_bytes,
            "gib": snapshot_bytes / 2**30,
            "component_bytes": components,
            "optimizer_state_included": (checkpoint.resolve() / "optimizer.pt").is_file(),
            "note": "Measured benchmark snapshot; formal snapshots also carry optimizer state and JSON artifacts.",
        },
        "stage_projection": stage_projection,
        "estimated_max_total_pure_training_hours": sum(
            value["estimated_max_pure_training_hours"] for value in stage_projection.values()
        ),
        "exclusions": [
            "training-derived validation",
            "checkpoint serialization",
            "automatic per-stage test evaluation",
            "final all-checkpoint evaluation",
            "early stopping may reduce the configured maximum",
        ],
    }


def _markdown(payload: dict[str, Any]) -> str:
    basis = payload["basis"]
    checkpoint = payload["checkpoint_measurement"]
    lines = [
        "# DSI++-Tool-T5-ER Runtime Projection",
        "",
        f"Measured over {basis['benchmark_steps']} formal SAM steps: "
        f"{basis['seconds_per_sam_step']:.4f} s/step, "
        f"{basis['effective_samples_per_second']:.2f} effective samples/s, "
        f"{basis['peak_gpu_memory_gib']:.3f} GiB peak allocated GPU memory.",
        "",
        f"Measured benchmark snapshot: {checkpoint['bytes']:,} bytes ({checkpoint['gib']:.3f} GiB). "
        f"Optimizer included: {checkpoint['optimizer_state_included']}.",
        "",
        "| stage | SAM steps/epoch | max epochs | estimated h/epoch | estimated max h |",
        "|---|---:|---:|---:|---:|",
    ]
    for stage in STAGES:
        value = payload["stage_projection"][stage]
        lines.append(
            f"| {stage} | {value['sam_steps_per_epoch']:,} | {value['configured_max_epochs']} | "
            f"{value['estimated_pure_training_hours_per_epoch']:.2f} | "
            f"{value['estimated_max_pure_training_hours']:.2f} |"
        )
    lines.extend([
        "",
        f"Configured maximum pure-training projection: {payload['estimated_max_total_pure_training_hours']:.2f} hours.",
        "",
        "This is a benchmark projection, not completed-run timing. It excludes validation, serialization, stage test evaluation, and final evaluation; early stopping may reduce it.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Project full DSI++-Tool-T5-ER runtime from a formal benchmark")
    parser.add_argument("--benchmark_summary", required=True)
    parser.add_argument("--benchmark_training_csv", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_markdown", required=True)
    parser.add_argument("--steps", action="append", default=[])
    parser.add_argument("--max_epochs", action="append", default=[])
    args = parser.parse_args()
    payload = build_projection(
        benchmark_summary=Path(args.benchmark_summary),
        benchmark_training_csv=Path(args.benchmark_training_csv),
        checkpoint=Path(args.checkpoint),
        steps=_parse_assignments(args.steps, DEFAULT_STEPS),
        max_epochs=_parse_assignments(args.max_epochs, DEFAULT_MAX_EPOCHS),
    )
    save_json(payload, args.output_json)
    Path(args.output_markdown).write_text(_markdown(payload), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
