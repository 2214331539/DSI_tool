from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from .common import STAGES, load_json


def parse_args():
    parser = argparse.ArgumentParser(description="Write DSI++-Tool-T5-ER experiment reports")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--linear_reference_run", default=None)
    return parser.parse_args()


def _write(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _first_key(value: Any, key: str):
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for child in value.values():
            result = _first_key(child, key)
            if result is not None:
                return result
    elif isinstance(value, list):
        for child in value:
            result = _first_key(child, key)
            if result is not None:
                return result
    return None


def _linear_reference(explicit: str | None) -> Path | None:
    if explicit:
        candidate = Path(explicit).resolve()
        return candidate if (candidate / "metrics" / "eval_matrix.csv").exists() else None
    project_root = Path(__file__).resolve().parents[1]
    candidates = sorted(
        project_root.glob("runs/fair_dsi_plus_toolhcl_main_*/metrics/eval_matrix.csv"),
        key=lambda path: path.stat().st_mtime,
    )
    return candidates[-1].parents[1].resolve() if candidates else None


def main() -> None:
    args = parse_args()
    run = Path(args.run_dir).resolve()
    metrics = load_json(run / "metrics" / "metrics.json") if (run / "metrics" / "metrics.json").exists() else {}
    histories = {
        stage: load_json(run / "metrics" / f"{stage}_history.json")
        for stage in STAGES
        if (run / "metrics" / f"{stage}_history.json").exists()
    }
    manifests = {
        stage: load_json(run / "manifests" / f"{stage}_data_manifest.json")
        for stage in STAGES
        if (run / "manifests" / f"{stage}_data_manifest.json").exists()
    }
    token_report = (
        load_json(run / "metrics" / "preflight_data_report.json")
        if (run / "metrics" / "preflight_data_report.json").exists()
        else {}
    )
    stage_summaries = {
        stage: load_json(run / "metrics" / f"{stage}_summary.json")
        for stage in STAGES
        if (run / "metrics" / f"{stage}_summary.json").exists()
    }
    completion_audit = (
        load_json(run / "metrics" / "completion_audit.json")
        if (run / "metrics" / "completion_audit.json").exists()
        else {}
    )
    runtime_projection = (
        load_json(run / "metrics" / "preflight_runtime_projection.json")
        if (run / "metrics" / "preflight_runtime_projection.json").exists()
        else {}
    )
    preflight_correctness = (
        load_json(run / "metrics" / "preflight_correctness_audit.json")
        if (run / "metrics" / "preflight_correctness_audit.json").exists()
        else {}
    )
    base_args = (
        load_json(run / "config" / "base_args.json")
        if (run / "config" / "base_args.json").exists()
        else {}
    )
    runtime_transition = (
        load_json(run / "config" / "runtime_optimization_transition.json")
        if (run / "config" / "runtime_optimization_transition.json").exists()
        else {}
    )
    linear_run = _linear_reference(args.linear_reference_run)

    base_metadata_path = run / "checkpoints" / "base.pt" / "metadata.json"
    parameter_report = load_json(base_metadata_path).get("parameter_report", {}) if base_metadata_path.exists() else {}
    implementation_lines = [
        "# Implementation Report",
        "",
        "DSI++-Tool-T5-ER uses one complete trainable official T5-Base encoder-decoder as Transformer memory.",
        "Both `index tool:` metadata inputs and `retrieve tool:` query inputs generate one atomic `<tool_XXXXX>` token.",
        "The first decoder-step vocabulary logits are restricted to stage-visible atomic tokens before cross entropy and Top-K.",
        "SAM perturbs every trainable T5 parameter and performs both passes over the same effective super-batch.",
        "No ToolHCL query projection, LLaMA embedding cache, or linear tool classifier is used.",
        "The retained `tool_dsi_plus` path is reported separately as DSI++-Tool-Linear and is not imported by this model.",
    ]
    if parameter_report:
        implementation_lines.extend([
            "",
            "## Parameters",
            "",
            f"- Total/trainable/frozen: {int(parameter_report['total_parameters']):,} / "
            f"{int(parameter_report['trainable_parameters']):,} / {int(parameter_report['frozen_parameters']):,}",
            f"- Encoder named/trainable: {int(parameter_report['encoder_named_parameters']):,} / "
            f"{int(parameter_report['encoder_trainable_parameters']):,}",
            f"- Decoder named/trainable: {int(parameter_report['decoder_named_parameters']):,} / "
            f"{int(parameter_report['decoder_trainable_parameters']):,}",
            f"- Atomic tool-token parameters: {int(parameter_report['atomic_tool_token_parameters']):,}",
        ])
    _write(run / "IMPLEMENTATION_REPORT.md", implementation_lines)
    data_lines = ["# Data Report", ""]
    for stage, manifest in manifests.items():
        data_lines.extend([
            f"## {stage}",
            "",
            f"- Current tools: {len(manifest['current_task_tool_ids']):,}",
            f"- Visible tools: {len(manifest['visible_tool_ids']):,}",
            f"- Sampling pools: `{manifest['pool_counts']}`",
            f"- Validation rows: `{manifest['validation_counts']}`",
            f"- Replay: `{manifest['replay']}`",
            "",
        ])
        if stage in token_report:
            current_mapping = manifest["retrieval_mapping"].get(stage, {})
            data_lines.extend([
                f"- Current retrieval raw/mapped/train/validation: "
                f"{int(current_mapping.get('raw', 0)):,} / {int(current_mapping.get('mapped', 0)):,} / "
                f"{int(current_mapping.get('train', 0)):,} / {int(current_mapping.get('validation', 0)):,}",
                "",
                "| source | samples | min | mean | p50 | p90 | p95 | p99 | max | truncated | ratio |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for label, key in (
                ("retrieval train", "retrieval_train_tokens"),
                ("retrieval eval", "retrieval_eval_tokens"),
                ("indexing", "indexing_tokens"),
            ):
                values = token_report[stage][key]
                data_lines.append(
                    f"| {label} | {int(values['num_samples']):,} | {int(values['min'])} | "
                    f"{float(values['mean']):.2f} | {float(values['p50']):.2f} | {float(values['p90']):.2f} | "
                    f"{float(values['p95']):.2f} | {float(values['p99']):.2f} | {int(values['max'])} | "
                    f"{int(values['truncated_samples']):,} | {100.0 * float(values['truncation_ratio']):.3f}% |"
                )
            data_lines.append("")
    leakage = preflight_correctness.get("checks", {}).get("data_leakage_and_real_replay", {})
    if leakage:
        data_lines.extend([
            "## Content-Overlap Audit",
            "",
            "No eval-source row is loaded by training or replay. Exact duplicate query/target content already present across the official ToolHCL raw train/eval files is retained for protocol parity and disclosed below. The training-derived validation split groups duplicates so train/validation overlap is zero.",
            "",
            "| stage | train | validation | eval | train/validation overlap | official train/eval overlap retained | validation/eval overlap |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for stage in STAGES:
            value = leakage["content_by_stage"][stage]
            data_lines.append(
                f"| {stage} | {int(value['train_rows']):,} | {int(value['validation_rows']):,} | "
                f"{int(value['eval_rows']):,} | {int(value['train_validation_content_overlap'])} | "
                f"{int(value['official_train_eval_content_overlap_retained']):,} | "
                f"{int(value['validation_eval_content_overlap_from_official_files']):,} |"
            )
        data_lines.append("")
    _write(run / "DATA_REPORT.md", data_lines)

    train_lines = [
        "# Training Report",
        "",
        "Full-model `SAM(Adafactor)` uses "
        f"rho {float(base_args.get('rho', 0.15)):g}, fixed lr {float(base_args.get('lr', 1e-3)):g}, "
        "FP32 master parameters, bf16 compute, "
        f"effective batch {int(base_args.get('effective_batch_size', 32))}, and "
        f"micro-batch {int(base_args.get('micro_batch_size', 32))}.",
        "",
        "| stage | epochs | steps | training seconds |",
        "|---|---:|---:|---:|",
    ]
    if runtime_transition:
        train_lines[3:3] = [
            "",
            "## Runtime Optimization Transition",
            "",
            f"- Boundary: `{runtime_transition['boundary']}`",
            f"- Change: {runtime_transition['change']}",
            f"- Mathematical objective changed: {runtime_transition['mathematical_objective_changed']}",
            f"- Benchmark speedup: {float(runtime_transition['benchmark_step_time_reduction_percent']):.2f}%",
            f"- Benchmark peak GPU memory: {float(runtime_transition['benchmark_peak_gpu_memory_gib']):.3f} GiB",
            f"- Previous configuration: `{runtime_transition['previous_config_snapshot']}`",
        ]
    for stage, history in histories.items():
        train_lines.append(
            f"| {stage} | {len(history)} | {sum(int(row['batches']) for row in history)} | "
            f"{sum(float(row['seconds']) for row in history):.2f} |"
        )
    if runtime_projection:
        basis = runtime_projection["basis"]
        checkpoint = runtime_projection["checkpoint_measurement"]
        train_lines.extend([
            "",
            "## Preflight Benchmark",
            "",
            f"- Formal SAM speed: {float(basis['seconds_per_sam_step']):.4f} seconds/step",
            f"- Throughput: {float(basis['effective_samples_per_second']):.2f} effective samples/second",
            f"- Peak allocated GPU memory: {float(basis['peak_gpu_memory_gib']):.3f} GiB",
            f"- Benchmark snapshot: {int(checkpoint['bytes']):,} bytes ({float(checkpoint['gib']):.3f} GiB); "
            f"optimizer included={checkpoint['optimizer_state_included']}",
            f"- Configured maximum pure-training projection: "
            f"{float(runtime_projection['estimated_max_total_pure_training_hours']):.2f} hours",
            "- Projection excludes validation, serialization, stage test evaluation, and final evaluation; completed-run timings below are authoritative.",
        ])
    train_lines.extend([
        "",
        "Checkpoint selection uses `0.5 * validation retrieval MRR + 0.5 * validation indexing Acc@1`.",
        "Retrieval MRR is macro-averaged across all seen tasks from task1 onward so base size cannot swamp retention.",
        "Validation queries are deterministically held out from retrieval training data; test JSON is not used for selection.",
        "",
        "## Epoch History",
        "",
        "| stage | epoch | steps | loss | SAM second loss | retrieval MRR | indexing Acc@1 | combined | seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for stage, history in histories.items():
        for row in history:
            validation = row["validation"]
            train_lines.append(
                f"| {stage} | {int(row['epoch'])} | {int(row['batches'])} | {float(row['loss']):.6f} | "
                f"{float(row['loss_second']):.6f} | {float(validation['retrieval']['MRR']):.4f} | "
                f"{float(validation['indexing']['Acc@1']):.4f} | {float(validation['combined_score']):.4f} | "
                f"{float(row['seconds']):.2f} |"
            )
    _write(run / "TRAINING_REPORT.md", train_lines)

    evaluation_lines = ["# Evaluation Report", ""]
    if metrics:
        evaluation_lines.extend([
            "Retrieval uses checkpoint-stage global visible tools. Indexing is diagnostic only.",
            "See `metrics/retrieval_eval_matrix.csv`, `metrics/indexing_eval.csv`, and `metrics/continual_metrics.json`.",
            "",
            (run / "metrics" / "summary.md").read_text(encoding="utf-8") if (run / "metrics" / "summary.md").exists() else "",
        ])
    _write(run / "EVALUATION_REPORT.md", evaluation_lines)

    evidence_complete = bool(metrics) and set(histories) == set(STAGES) and set(stage_summaries) == set(STAGES)
    audit_verified = bool(completion_audit.get("verified"))
    recorded_anomalies = []
    for stage in STAGES:
        integrity_path = run / "manifests" / f"{stage}_integrity.json"
        future_path = run / "metrics" / f"{stage}_future_rows.json"
        if integrity_path.exists() and bool(load_json(integrity_path).get("test_sources_present")):
            recorded_anomalies.append(f"{stage}: test source entered training")
        if future_path.exists() and not bool(load_json(future_path).get("unchanged_exactly")):
            recorded_anomalies.append(f"{stage}: future atomic rows changed")
        if stage in stage_summaries and not bool(
            stage_summaries[stage].get("checkpoint_artifacts", {}).get("verified", stage == "base")
        ):
            recorded_anomalies.append(f"{stage}: checkpoint artifact verification missing or failed")

    final_lines = [
        "# Final Summary",
        "",
        "1. The parametric index is the complete T5-Base Transformer, not a frozen embedding plus classifier.",
        "2. Indexing and retrieval are unified as one-step atomic tool-ID generation with task prefixes.",
        "3. Real ToolHCL training queries provide episodic replay. This replaces, rather than implements, DSI++ generative memory.",
        "4. Retained DSI++ mechanisms are Transformer memory, indexing/retrieval multitask learning, atomic IDs, continual inheritance, and full-model SAM.",
        "5. The adaptation differs from the paper because incoming ToolHCL tools have supervised queries and because decoding is a constrained one-token vocabulary lookup.",
        "6. Correctness artifacts under `metrics/` and `manifests/` test mapping, masking, gradients, future rows, replay leakage, and inheritance.",
        "7. Every stage snapshot embeds its exact split, mapping, replay/data/integrity manifests, gradient diagnostic, history, and atomic-token manifests under `artifacts/`; save and inheritance verify them before use.",
        (
            "8. No code-path eval leakage, validation-duplicate leakage, future-mask, inheritance, or checkpoint-artifact anomaly was recorded; official raw train/eval duplicate content is retained for ToolHCL protocol parity and disclosed in DATA_REPORT.md."
            if evidence_complete and audit_verified and not recorded_anomalies
            else "8. Completion/anomaly status: " + (
                "; ".join(recorded_anomalies)
                if recorded_anomalies
                else "final completion audit has not passed"
            )
        ),
        (
            "9. With the supervised real-query ER distinction stated explicitly, this completed full-data run is suitable as the formal ToolHCL DSI++-style comparison."
            if evidence_complete and audit_verified and not recorded_anomalies
            else "9. Formal-comparison suitability remains pending until all four stages, evaluation outputs, and completion audit pass."
        ),
        "",
        "## DSI++-Tool-Linear Comparison",
        "",
    ]
    if linear_run is None:
        final_lines.append(
            "No compatible DSI++-Tool-Linear reference run was found. Parameter, speed, and result differences are intentionally left unreported rather than inferred."
        )
    else:
        linear_metrics = load_json(linear_run / "metrics" / "metrics.json")
        linear_time = _csv_rows(linear_run / "metrics" / "training_time.csv")
        linear_eval = _csv_rows(linear_run / "metrics" / "eval_matrix.csv")
        linear_trainable = _first_key(linear_metrics, "trainable_parameter_count")
        linear_frozen = _first_key(linear_metrics, "frozen_parameter_count")
        new_metadata_path = run / "checkpoints" / "base.pt" / "metadata.json"
        new_parameters = load_json(new_metadata_path)["parameter_report"] if new_metadata_path.exists() else {}
        new_steps = sum(int(row["batches"]) for history in histories.values() for row in history)
        new_seconds = sum(float(row["seconds"]) for history in histories.values() for row in history)
        linear_steps = sum(int(row["num_batches"]) * int(row["epochs_completed"]) for row in linear_time)
        linear_seconds = sum(float(row["training_seconds"]) for row in linear_time)
        final_lines.extend([
            f"Reference run: `{linear_run}`",
            "",
            "| property | DSI++-Tool-Linear | DSI++-Tool-T5-ER |",
            "|---|---:|---:|",
            f"| Trainable parameters | {int(linear_trainable):,} | {int(new_parameters.get('trainable_parameters', 0)):,} |",
            f"| Frozen parameters | {int(linear_frozen):,} | {int(new_parameters.get('frozen_parameters', 0)):,} |",
            f"| Pure training seconds | {linear_seconds:.2f} | {new_seconds:.2f} |",
            f"| Optimizer steps | {linear_steps:,} | {new_steps:,} |",
            f"| Seconds per optimizer step | {linear_seconds / max(linear_steps, 1):.4f} | {new_seconds / max(new_steps, 1):.4f} |",
            "",
            "The Linear reference caches a frozen 384-dimensional ToolHCL representation and trains only `Linear(384, 13035)`. "
            "The T5-ER run trains the complete encoder-decoder and therefore has a fundamentally different parameter and speed profile.",
        ])
        new_final = {
            row["eval_task"]: row
            for row in metrics.get("final_task3_global_eval", [])
        }
        old_final = {row["eval_task"]: row for row in linear_eval if row["checkpoint"] == "task3.pt"}
        if new_final and old_final:
            final_lines.extend([
                "",
                "### Final task3 checkpoint retrieval",
                "",
                "| eval task | Linear R@1 | T5-ER R@1 | Linear MRR | T5-ER MRR |",
                "|---|---:|---:|---:|---:|",
            ])
            for task in STAGES:
                if task in new_final and task in old_final:
                    final_lines.append(
                        f"| {task} | {float(old_final[task]['R@1']):.2f} | {float(new_final[task]['R@1']):.2f} | "
                        f"{float(old_final[task]['MRR']):.2f} | {float(new_final[task]['MRR']):.2f} |"
                    )
    final_lines.extend([
        "",
        "This comparison does not claim generative memory: T5-ER uses deterministic replay of real ToolHCL training queries.",
    ])
    _write(run / "FINAL_SUMMARY.md", final_lines)


if __name__ == "__main__":
    main()
