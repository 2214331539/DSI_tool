from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import DataLoader
from transformers.optimization import Adafactor

from .atomic import atomic_rows, compare_atomic_rows, write_atomic_manifests
from .checkpoint import (
    read_metadata,
    resolve_checkpoint,
    save_snapshot,
    update_alias,
    verify_checkpoint_artifacts,
    verify_loaded_model_matches_snapshot,
    write_checkpoint_artifacts,
)
from .common import (
    STAGES,
    current_tool_ids,
    ensure_dir,
    load_json,
    old_stages,
    resolve_device,
    save_json,
    seen_stages,
    set_seed,
    stage_index,
    visible_tool_ids,
)
from .data import (
    build_stage_pools,
    collate_raw_samples,
    dataset_integrity_report,
    load_or_build_exact_mapping,
)
from .evaluator import evaluate_indexing, evaluate_retrieval, indexing_scopes, verify_constrained_generation
from .metrics import METRIC_NAMES
from .model import DSIPlusToolT5ER
from .sam import SAM
from .sampler import TaskAwareBatchSampler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DSI++-Tool-T5-ER with full T5-Base and real-query replay")
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--previous_checkpoint", default=None)
    parser.add_argument("--model_path", default="models/t5-base")
    parser.add_argument("--data_root", default="../data")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split_path", default=None)
    parser.add_argument("--mapping_path", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")

    parser.add_argument("--optimizer", choices=("sam", "adafactor"), default="sam")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--rho", type=float, default=0.15)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--effective_batch_size", type=int, default=32)
    parser.add_argument("--micro_batch_size", type=int, default=2)
    parser.add_argument("--indexing_to_retrieval_ratio", type=float, default=2.0)
    parser.add_argument("--current_to_old_indexing_ratio", type=float, default=0.5)
    parser.add_argument("--current_to_replay_retrieval_ratio", type=float, default=0.5)
    parser.add_argument("--steps_per_epoch", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--max_epochs", type=int, default=0)
    parser.add_argument("--min_epochs", type=int, default=1)
    parser.add_argument("--early_stopping_patience", type=int, default=2)
    parser.add_argument("--early_stopping_min_delta", type=float, default=1e-4)
    parser.add_argument(
        "--convergence_patience",
        type=int,
        default=0,
        help="Stop when loss or retrieval Recall is stable for this many consecutive epochs; 0 disables it.",
    )
    parser.add_argument(
        "--loss_convergence_delta",
        type=float,
        default=0.0,
        help="Maximum absolute epoch-to-epoch loss change counted as stable.",
    )
    parser.add_argument(
        "--recall_convergence_delta",
        type=float,
        default=0.0,
        help="Maximum R@1/R@3/R@5 change in percentage points counted as stable.",
    )
    parser.add_argument("--validation_fraction", type=float, default=0.02)
    parser.add_argument("--retrieval_max_length", type=int, default=128)
    parser.add_argument("--indexing_max_length", type=int, default=512)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--validation_max_retrieval", type=int, default=0)
    parser.add_argument("--validation_max_indexing", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--save_optimizer_state", action="store_true")
    parser.add_argument("--no_gradient_checkpointing", action="store_true")
    parser.add_argument("--resume_last", action="store_true")
    parser.add_argument("--skip_stage_test_eval", action="store_true")
    return parser.parse_args()


def normalize_args(args: argparse.Namespace) -> argparse.Namespace:
    output = Path(args.output_dir).resolve()
    args.output_dir = str(output)
    args.split_path = args.split_path or str(output / "config" / "toolhcl_full_seed42.json")
    args.mapping_path = args.mapping_path or str(output / "config" / "tool_mapping_seed42.json")
    if args.max_epochs <= 0:
        args.max_epochs = 5 if args.stage == "base" else 10
    if args.micro_batch_size > args.effective_batch_size:
        raise ValueError("micro_batch_size cannot exceed effective_batch_size")
    if not 0 <= args.validation_fraction < 0.5:
        raise ValueError("validation_fraction must be in [0, 0.5)")
    if args.convergence_patience < 0:
        raise ValueError("convergence_patience must be non-negative")
    if args.loss_convergence_delta < 0 or args.recall_convergence_delta < 0:
        raise ValueError("convergence deltas must be non-negative")
    if args.stage != "base" and not args.previous_checkpoint:
        raise ValueError("Incremental stages require --previous_checkpoint")
    if args.stage == "base" and args.previous_checkpoint:
        raise ValueError("Base must initialize from official T5-Base, not a stage checkpoint")
    return args


def _select(rows: Sequence[dict[str, Any]], maximum: int, seed: int) -> list[dict[str, Any]]:
    rows = list(rows)
    if maximum <= 0 or len(rows) <= maximum:
        return rows
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(rows), generator=generator)[:maximum].sort().values.tolist()
    return [rows[index] for index in indices]


def _make_optimizer(args: argparse.Namespace, model: DSIPlusToolT5ER):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    kwargs = {
        "lr": args.lr,
        "relative_step": False,
        "scale_parameter": False,
        "warmup_init": False,
        "weight_decay": args.weight_decay,
    }
    if args.optimizer == "sam":
        return SAM(parameters, Adafactor, rho=args.rho, **kwargs)
    return Adafactor(parameters, **kwargs)


def _prepare_microbatches(
    model: DSIPlusToolT5ER,
    batch: dict[str, Any],
    micro_batch_size: int,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """Tokenize each task group once and reuse IDs in both SAM passes."""
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, sample_type in enumerate(batch["sample_type"]):
        grouped[sample_type].append(index)
    out = []
    for sample_type in ("indexing", "retrieval"):
        indices = grouped.get(sample_type, [])
        if not indices:
            continue
        maximum = args.indexing_max_length if sample_type == "indexing" else args.retrieval_max_length
        tokenized = model.tokenizer(
            [batch["input_text"][index] for index in indices],
            padding=False,
            truncation=True,
            max_length=maximum,
            add_special_tokens=True,
        )
        records = []
        for local_index, source_index in enumerate(indices):
            feature = {key: tokenized[key][local_index] for key in tokenized}
            records.append((len(feature["input_ids"]), source_index, feature))
        records.sort(key=lambda item: item[0])
        for start in range(0, len(records), micro_batch_size):
            selected = records[start : start + micro_batch_size]
            features = [item[2] for item in selected]
            source_indices = [item[1] for item in selected]
            out.append(
                {
                    "encoded": model.tokenizer.pad(features, padding=True, return_tensors="pt"),
                    **{
                        key: [values[index] for index in source_indices]
                        for key, values in batch.items()
                        if key != "input_text"
                    },
                }
            )
    return out


def _batch_signature(batch: dict[str, Any]) -> str:
    values = [
        f"{task}:{index}:{target}:{kind}"
        for task, index, target, kind in zip(
            batch["source_task_id"],
            batch["source_index"],
            batch["target_tool_id"],
            batch["sample_type"],
        )
    ]
    import hashlib

    return hashlib.sha256("|".join(values).encode("utf-8")).hexdigest()


def _backward_superbatch(
    model: DSIPlusToolT5ER,
    microbatches: Sequence[dict[str, Any]],
    *,
    visible_ids: Sequence[int],
    args: argparse.Namespace,
    device: torch.device,
    total_samples: int,
) -> float:
    loss_sum = 0.0
    for micro in microbatches:
        targets = torch.tensor(micro["target_tool_id"], dtype=torch.long, device=device)
        loss, _ = model.atomic_loss_from_encoded(
            micro["encoded"],
            targets,
            visible_ids,
            device=device,
            reduction="sum",
        )
        scaled = loss / total_samples
        scaled.backward()
        loss_sum += float(loss.detach().cpu())
    return loss_sum / max(total_samples, 1)


def _gradient_report(model: DSIPlusToolT5ER, current_ids: Sequence[int], future_ids: Sequence[int]) -> dict[str, Any]:
    names = {
        "encoder_first": "encoder.block.0.layer.0.SelfAttention.q.weight",
        "encoder_last": f"encoder.block.{len(model.t5.encoder.block) - 1}.layer.0.SelfAttention.q.weight",
        # With a one-token decoder sequence, self-attention Q/K gradients are
        # mathematically zero. Cross-attention is the decoder path conditioned
        # on the encoded query/tool text and must receive non-zero gradients.
        "decoder_first": "decoder.block.0.layer.1.EncDecAttention.q.weight",
        "decoder_last": f"decoder.block.{len(model.t5.decoder.block) - 1}.layer.1.EncDecAttention.q.weight",
        "decoder_ffn": f"decoder.block.{len(model.t5.decoder.block) - 1}.layer.2.DenseReluDense.wo.weight",
    }
    parameters = dict(model.t5.named_parameters())
    report: dict[str, Any] = {}
    for label, name in names.items():
        gradient = parameters[name].grad
        report[label] = {
            "parameter": name,
            "nonzero": bool(gradient is not None and torch.count_nonzero(gradient).item() > 0),
            "norm": float(gradient.float().norm().item()) if gradient is not None else 0.0,
        }
    shared_gradient = model.t5.shared.weight.grad
    current_tokens = torch.tensor(
        [model.atomic_token_ids[tool_id] for tool_id in current_ids],
        dtype=torch.long,
        device=shared_gradient.device,
    )
    future_tokens = torch.tensor(
        [model.atomic_token_ids[tool_id] for tool_id in future_ids],
        dtype=torch.long,
        device=shared_gradient.device,
    ) if future_ids else None
    report["shared_embedding"] = {
        "nonzero": bool(torch.count_nonzero(shared_gradient).item() > 0),
        "norm": float(shared_gradient.float().norm().item()),
    }
    current_gradient = shared_gradient.index_select(0, current_tokens)
    report["current_atomic_rows"] = {
        "nonzero": bool(torch.count_nonzero(current_gradient).item() > 0),
        "norm": float(current_gradient.float().norm().item()),
    }
    if future_tokens is not None:
        future_gradient = shared_gradient.index_select(0, future_tokens)
        report["future_atomic_rows"] = {
            "nonzero": bool(torch.count_nonzero(future_gradient).item() > 0),
            "max_abs": float(future_gradient.float().abs().max().item()),
        }
    required = (
        "encoder_first",
        "encoder_last",
        "decoder_first",
        "decoder_last",
        "decoder_ffn",
        "shared_embedding",
        "current_atomic_rows",
    )
    if not all(report[key]["nonzero"] for key in required):
        raise AssertionError(f"Full Transformer gradient test failed: {report}")
    if report.get("future_atomic_rows", {}).get("nonzero", False):
        raise AssertionError(f"Future atomic token received gradient: {report['future_atomic_rows']}")
    return report


def _train_epoch(
    model,
    loader,
    sampler,
    optimizer,
    *,
    visible_ids,
    current_ids,
    future_ids,
    args,
    device,
    global_step,
    gradient_report,
) -> tuple[dict[str, Any], int, dict[str, Any] | None]:
    model.train()
    started = time.perf_counter()
    loss_sum = 0.0
    second_loss_sum = 0.0
    samples = 0
    actual = Counter()
    batch_seconds = []
    same_batch_verified = True
    for step_in_epoch, batch in enumerate(loader, start=1):
        if args.max_steps and global_step >= args.max_steps:
            break
        step_started = time.perf_counter()
        signature_first = _batch_signature(batch)
        microbatches = _prepare_microbatches(model, batch, args.micro_batch_size, args)
        optimizer.zero_grad(set_to_none=True)
        first_loss = _backward_superbatch(
            model,
            microbatches,
            visible_ids=visible_ids,
            args=args,
            device=device,
            total_samples=len(batch["input_text"]),
        )
        if gradient_report is None:
            gradient_report = _gradient_report(model, current_ids, future_ids)

        if args.optimizer == "sam":
            optimizer.first_step(zero_grad=True)
            signature_second = _batch_signature(batch)
            same_batch_verified = same_batch_verified and signature_first == signature_second
            second_loss = _backward_superbatch(
                model,
                microbatches,
                visible_ids=visible_ids,
                args=args,
                device=device,
                total_samples=len(batch["input_text"]),
            )
            optimizer.second_step(zero_grad=True)
        else:
            second_loss = first_loss
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        global_step += 1
        count = len(batch["input_text"])
        samples += count
        loss_sum += first_loss * count
        second_loss_sum += second_loss * count
        actual.update(batch["sampling_pool"])
        elapsed = time.perf_counter() - step_started
        batch_seconds.append(elapsed)
        if step_in_epoch == 1 or step_in_epoch % args.log_every == 0:
            max_memory = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
            print(
                f"[step] stage={args.stage} epoch_step={step_in_epoch}/{len(sampler)} global_step={global_step} "
                f"loss={first_loss:.6f} second_loss={second_loss:.6f} seconds={elapsed:.3f} max_gpu_gib={max_memory:.2f}",
                flush=True,
            )

    elapsed = time.perf_counter() - started
    return (
        {
            "loss": loss_sum / max(samples, 1),
            "loss_second": second_loss_sum / max(samples, 1),
            "samples": samples,
            "batches": len(batch_seconds),
            "seconds": elapsed,
            "average_batch_seconds": sum(batch_seconds) / max(len(batch_seconds), 1),
            "samples_per_second": samples / max(elapsed, 1e-12),
            "actual_sampling_counts": dict(actual),
            "sam_same_effective_batch_verified": same_batch_verified,
            "learning_rate": args.lr,
        },
        global_step,
        gradient_report,
    )


def _validation(
    model,
    *,
    stage,
    mapping,
    validation_rows,
    indexing_rows,
    args,
    device,
) -> dict[str, Any]:
    retrieval_by_task: dict[str, dict[str, Any]] = {}
    for task in seen_stages(stage):
        retrieval = _select(
            validation_rows[task],
            args.validation_max_retrieval,
            args.seed + stage_index(stage) * 17 + stage_index(task) * 1009,
        )
        if not retrieval:
            raise ValueError(
                f"No training-derived validation retrieval rows for {task}; increase --validation_fraction"
            )
        retrieval_by_task[task] = evaluate_retrieval(
            model,
            retrieval,
            visible_tool_ids(stage, mapping),
            batch_size=args.eval_batch_size,
            max_length=args.retrieval_max_length,
            device=device,
        )
    indexing = [row for task in seen_stages(stage) for row in indexing_rows[task]]
    indexing = _select(indexing, args.validation_max_indexing, args.seed + stage_index(stage) * 29)
    candidates = visible_tool_ids(stage, mapping)
    # Continual checkpoint selection must not prefer the current task while
    # ignoring old-task retention. Macro averaging also prevents base's much
    # larger validation set from swamping each incremental task.
    ret = {
        "num_samples": sum(int(value["num_samples"]) for value in retrieval_by_task.values()),
        "num_candidates": len(candidates),
        "eval_seconds": sum(float(value["eval_seconds"]) for value in retrieval_by_task.values()),
        "aggregation": "macro_average_across_seen_tasks",
        "by_task": retrieval_by_task,
        **{
            metric: sum(float(value[metric]) for value in retrieval_by_task.values()) / len(retrieval_by_task)
            for metric in METRIC_NAMES
        },
    }
    idx = evaluate_indexing(
        model,
        indexing,
        candidates,
        batch_size=args.eval_batch_size,
        max_length=args.indexing_max_length,
        device=device,
    )
    combined = 0.5 * float(ret["MRR"]) + 0.5 * float(idx["Acc@1"])
    return {"retrieval": ret, "indexing": idx, "combined_score": combined}


def _append_csv(path: Path, row: dict[str, Any]) -> None:
    exists = path.exists()
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _atomic_artifacts(model: DSIPlusToolT5ER, mapping: dict[str, Any]) -> dict[str, Any]:
    tokens = [f"<tool_{tool_id:05d}>" for tool_id in range(model.num_tools)]
    return {
        "atomic/global_tool_id_to_atomic_token.json": {
            str(tool_id): tokens[tool_id] for tool_id in range(model.num_tools)
        },
        "atomic/atomic_token_id_to_global_tool_id.json": {
            str(model.atomic_token_ids[tool_id]): tool_id for tool_id in range(model.num_tools)
        },
        "atomic/stage_visible_atomic_token_ids.json": {
            task: [model.atomic_token_ids[tool_id] for tool_id in visible_tool_ids(task, mapping)]
            for task in STAGES
        },
    }


def _snapshot_artifacts(
    *,
    model: DSIPlusToolT5ER,
    mapping: dict[str, Any],
    split: dict[str, Any],
    data_manifest: dict[str, Any],
    replay_manifest: dict[str, Any],
    integrity: dict[str, Any],
    gradient_diagnostics: dict[str, Any],
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "split.json": split,
        "tool_mapping.json": mapping,
        "data_manifest.json": data_manifest,
        "replay_manifest.json": replay_manifest,
        "data_integrity.json": integrity,
        "gradient_diagnostics.json": gradient_diagnostics,
        "training_history.json": history,
        **_atomic_artifacts(model, mapping),
    }


def _checkpoint_run_root(checkpoint: Path) -> Path:
    for candidate in (checkpoint, *checkpoint.parents):
        if (candidate / "config").is_dir() and (candidate / "manifests").is_dir():
            return candidate
    raise FileNotFoundError(f"Cannot locate run root for checkpoint {checkpoint}")


def _required_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required checkpoint artifact source is missing: {path}")
    return load_json(path)


def _json_normalized(value: Any) -> Any:
    """Normalize JSON object keys so in-memory int keys compare like persisted JSON."""
    if isinstance(value, dict):
        return {str(key): _json_normalized(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_json_normalized(child) for child in value]
    return value


def _ensure_input_checkpoint_artifacts(
    args: argparse.Namespace,
    *,
    split: dict[str, Any],
    mapping: dict[str, Any],
) -> None:
    """Backfill snapshots made by a process launched before artifact support was added."""
    if args.resume_last:
        source = resolve_checkpoint(Path(args.output_dir) / "stages" / args.stage / "last")
    elif args.previous_checkpoint:
        source = resolve_checkpoint(args.previous_checkpoint)
    else:
        return

    existing_mapping = source / "artifacts" / "tool_mapping.json"
    if existing_mapping.is_file():
        if _json_normalized(load_json(existing_mapping)) != _json_normalized(mapping):
            raise AssertionError("Input checkpoint mapping differs from the current ToolHCL mapping")
        report = verify_checkpoint_artifacts(source)
        print(f"[checkpoint-artifacts] {json.dumps(report, sort_keys=True)}", flush=True)
        return

    metadata = read_metadata(source)
    source_stage = str(metadata["stage"])
    source_run = _checkpoint_run_root(source)
    source_config = metadata.get("config", {})
    source_split_path = Path(source_config.get("split_path", source_run / "config" / "toolhcl_full_seed42.json"))
    source_mapping_path = Path(source_config.get("mapping_path", source_run / "config" / "tool_mapping_seed42.json"))
    source_split = _required_json(source_split_path)
    source_mapping = _required_json(source_mapping_path)
    if _json_normalized(source_mapping) != _json_normalized(mapping):
        raise AssertionError("Input checkpoint run mapping differs from the current ToolHCL mapping")
    if _json_normalized(source_split) != _json_normalized(split):
        raise AssertionError("Input checkpoint run split differs from the current ToolHCL split")

    artifacts = {
        "split.json": source_split,
        "tool_mapping.json": source_mapping,
        "data_manifest.json": _required_json(source_run / "manifests" / f"{source_stage}_data_manifest.json"),
        "replay_manifest.json": _required_json(source_run / "manifests" / f"{source_stage}_replay_manifest.json"),
        "data_integrity.json": _required_json(source_run / "manifests" / f"{source_stage}_integrity.json"),
        "gradient_diagnostics.json": _required_json(source_run / "metrics" / f"{source_stage}_gradient_test.json"),
        "training_history.json": _required_json(source_run / "metrics" / f"{source_stage}_history.json"),
        "atomic/global_tool_id_to_atomic_token.json": _required_json(
            source_run / "manifests" / "global_tool_id_to_atomic_token.json"
        ),
        "atomic/atomic_token_id_to_global_tool_id.json": _required_json(
            source_run / "manifests" / "atomic_token_id_to_global_tool_id.json"
        ),
        "atomic/stage_visible_atomic_token_ids.json": _required_json(
            source_run / "manifests" / "stage_visible_atomic_token_ids.json"
        ),
    }
    for name, path in (
        ("future_rows.json", source_run / "metrics" / f"{source_stage}_future_rows.json"),
        ("stage_summary.json", source_run / "metrics" / f"{source_stage}_summary.json"),
        ("stage_args.json", source_run / "config" / f"{source_stage}_args.json"),
    ):
        if path.is_file():
            artifacts[name] = load_json(path)
    write_checkpoint_artifacts(source, artifacts)
    report = verify_checkpoint_artifacts(source)
    print(f"[checkpoint-artifacts] backfilled {json.dumps(report, sort_keys=True)}", flush=True)


def _load_model(args, mapping, device):
    # Keep FP32 master parameters so optimizer updates are not quantized away;
    # model.forward uses bf16 autocast for compute on CUDA.
    dtype = torch.float32
    gradient_checkpointing = not args.no_gradient_checkpointing
    inheritance = {"source": args.model_path, "verified": args.stage == "base"}
    resume_path = Path(args.output_dir) / "stages" / args.stage / "last"
    resume_metadata = None
    if args.resume_last:
        if not resume_path.exists():
            raise FileNotFoundError(f"--resume_last requested but no checkpoint exists at {resume_path}")
        source = resolve_checkpoint(resume_path)
        resume_metadata = read_metadata(source)
        if resume_metadata["stage"] != args.stage:
            raise ValueError(f"Resume checkpoint stage is {resume_metadata['stage']}, expected {args.stage}")
        model = DSIPlusToolT5ER.from_stage_checkpoint(
            source,
            torch_dtype=dtype,
            gradient_checkpointing=gradient_checkpointing,
        )
        exact_inheritance = verify_loaded_model_matches_snapshot(model, source)
        inheritance = {
            "source": str(source),
            "source_stage": args.stage,
            "resume": True,
            "verified": True,
            **exact_inheritance,
        }
    elif args.stage == "base":
        model = DSIPlusToolT5ER.from_pretrained_base(
            args.model_path,
            int(mapping["num_total_tools"]),
            torch_dtype=dtype,
            gradient_checkpointing=gradient_checkpointing,
        )
    else:
        source = resolve_checkpoint(args.previous_checkpoint)
        previous_metadata = read_metadata(source)
        expected_previous = STAGES[stage_index(args.stage) - 1]
        if previous_metadata["stage"] != expected_previous:
            raise ValueError(
                f"{args.stage} must inherit {expected_previous}, got {previous_metadata['stage']} from {source}"
            )
        model = DSIPlusToolT5ER.from_stage_checkpoint(
            source,
            torch_dtype=dtype,
            gradient_checkpointing=gradient_checkpointing,
        )
        exact_inheritance = verify_loaded_model_matches_snapshot(model, source)
        inheritance = {
            "source": str(source),
            "source_stage": previous_metadata["stage"],
            "source_global_step": previous_metadata.get("global_step"),
            "verified": True,
            **exact_inheritance,
        }
    if model.num_tools != int(mapping["num_total_tools"]):
        raise ValueError("Checkpoint tokenizer atomic-token count does not match ToolHCL mapping")
    model.to(device)
    model.assert_fully_trainable()
    return model, inheritance, resume_metadata


def _convergence_delta(previous: dict[str, Any], current: dict[str, Any]) -> tuple[float, float]:
    loss_delta = abs(float(current["loss"]) - float(previous["loss"]))
    previous_retrieval = previous.get("validation", {}).get("retrieval", {})
    current_retrieval = current.get("validation", {}).get("retrieval", {})
    recall_delta = max(
        abs(float(current_retrieval.get(name, 0.0)) - float(previous_retrieval.get(name, 0.0)))
        for name in ("R@1", "R@3", "R@5")
    )
    return loss_delta, recall_delta


def _rebuild_convergence_state(
    history: Sequence[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[int, int]:
    loss_stable_epochs = 0
    recall_stable_epochs = 0
    for previous, current in zip(history, history[1:]):
        loss_delta, recall_delta = _convergence_delta(previous, current)
        loss_stable_epochs = (
            loss_stable_epochs + 1
            if loss_delta <= args.loss_convergence_delta
            else 0
        )
        recall_stable_epochs = (
            recall_stable_epochs + 1
            if recall_delta <= args.recall_convergence_delta
            else 0
        )
    return loss_stable_epochs, recall_stable_epochs


def main() -> None:
    args = normalize_args(parse_args())
    set_seed(args.seed)
    device = resolve_device(args.device)
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Formal T5-Base training requires a CUDA GPU with bf16 support")
    output = Path(args.output_dir)
    for directory in ("config", "manifests", "logs", "metrics", "checkpoints", "stages"):
        ensure_dir(output / directory)
    save_json(vars(args), output / "config" / f"{args.stage}_args.json")
    if args.stage == "base" and not (output / "config.json").exists():
        save_json({"baseline": "DSI++-Tool-T5-ER", **vars(args)}, output / "config.json")
    split, mapping = load_or_build_exact_mapping(
        data_root=args.data_root,
        split_path=args.split_path,
        mapping_path=args.mapping_path,
        seed=args.seed,
    )
    _ensure_input_checkpoint_artifacts(args, split=split, mapping=mapping)
    model, inheritance, resume_metadata = _load_model(args, mapping, device)
    report = model.parameter_report()
    print(f"[parameters] {json.dumps(report, sort_keys=True)}", flush=True)
    print(f"[inheritance] {json.dumps(inheritance, sort_keys=True)}", flush=True)
    write_atomic_manifests(output / "manifests", mapping, [f"<tool_{i:05d}>" for i in range(model.num_tools)], model.atomic_token_ids)

    dataset, extras, data_diagnostics = build_stage_pools(
        args.stage,
        mapping=mapping,
        data_root=args.data_root,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    integrity = dataset_integrity_report(dataset)
    if integrity["test_sources_present"]:
        raise AssertionError("Training/replay data leakage: eval rows entered the training pools")
    save_json(data_diagnostics, output / "manifests" / f"{args.stage}_data_manifest.json")
    save_json(extras["replay_manifest"], output / "manifests" / f"{args.stage}_replay_manifest.json")
    save_json(integrity, output / "manifests" / f"{args.stage}_integrity.json")

    sampler = TaskAwareBatchSampler(
        dataset,
        effective_batch_size=args.effective_batch_size,
        indexing_to_retrieval_ratio=args.indexing_to_retrieval_ratio,
        current_to_old_indexing_ratio=args.current_to_old_indexing_ratio,
        current_to_replay_retrieval_ratio=args.current_to_replay_retrieval_ratio,
        seed=args.seed + stage_index(args.stage) * 1009,
        steps_per_epoch=args.steps_per_epoch,
    )
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_raw_samples, num_workers=0)
    concise_data = {
        "stage": args.stage,
        "current_task_tool_count": len(data_diagnostics["current_task_tool_ids"]),
        "visible_tool_count": len(data_diagnostics["visible_tool_ids"]),
        "current_tool_id_range": [
            data_diagnostics["current_task_tool_ids"][0],
            data_diagnostics["current_task_tool_ids"][-1],
        ],
        "visible_tool_id_range": [0, data_diagnostics["visible_tool_ids"][-1]],
        "pool_counts": data_diagnostics["pool_counts"],
        "validation_counts": data_diagnostics["validation_counts"],
        "retrieval_mapping": data_diagnostics["retrieval_mapping"],
        "replay": data_diagnostics["replay"],
    }
    print(f"[data] {json.dumps(concise_data, sort_keys=True)}", flush=True)
    print(f"[sampler] per_batch={sampler.counts} planned_epoch={sampler.planned_epoch_counts()}", flush=True)
    optimizer = _make_optimizer(args, model)
    if resume_metadata is not None:
        optimizer_path = resolve_checkpoint(output / "stages" / args.stage / "last") / "optimizer.pt"
        if not optimizer_path.exists():
            raise FileNotFoundError(
                f"Resume requires optimizer state at {optimizer_path}; use --save_optimizer_state"
            )
        optimizer.load_state_dict(torch.load(optimizer_path, map_location=device, weights_only=False))
    optimizer_param_count = sum(
        parameter.numel()
        for group in (optimizer.base_optimizer.param_groups if hasattr(optimizer, "base_optimizer") else optimizer.param_groups)
        for parameter in group["params"]
    )
    if optimizer_param_count != report["trainable_parameters"]:
        raise AssertionError(f"Optimizer sees {optimizer_param_count:,}, trainable T5 has {report['trainable_parameters']:,}")

    visible_ids = visible_tool_ids(args.stage, mapping)
    current_ids = current_tool_ids(args.stage, mapping)
    future_ids = list(range(len(visible_ids), model.num_tools))
    future_reference = atomic_rows(model.t5, [model.atomic_token_ids[tool_id] for tool_id in future_ids])
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None

    best = {"combined": (-math.inf, None), "retrieval": (-math.inf, None), "indexing": (-math.inf, None)}
    no_improvement = 0
    global_step = int(resume_metadata.get("global_step", 0)) if resume_metadata else 0
    history_path = output / "metrics" / f"{args.stage}_history.json"
    history = load_json(history_path) if resume_metadata and history_path.exists() else []
    for record in history:
        validation = record.get("validation", {})
        scores = {
            "combined": float(validation.get("combined_score", -math.inf)),
            "retrieval": float(validation.get("retrieval", {}).get("MRR", -math.inf)),
            "indexing": float(validation.get("indexing", {}).get("Acc@1", -math.inf)),
        }
        improved = [
            name
            for name, score in scores.items()
            if score > best[name][0] + args.early_stopping_min_delta
        ]
        for name in improved:
            score = scores[name]
            if score > best[name][0] + args.early_stopping_min_delta:
                best[name] = (score, int(record["epoch"]))
        no_improvement = 0 if "combined" in improved else no_improvement + 1
    loss_stable_epochs, recall_stable_epochs = _rebuild_convergence_state(history, args)
    gradient_diagnostics = None
    if resume_metadata is not None:
        resume_diagnostics = (
            resolve_checkpoint(output / "stages" / args.stage / "last")
            / "artifacts"
            / "gradient_diagnostics.json"
        )
        if resume_diagnostics.is_file():
            gradient_diagnostics = load_json(resume_diagnostics)
    train_started = time.perf_counter()
    snapshots_dir = ensure_dir(output / "stages" / args.stage / "snapshots")
    start_epoch = int(resume_metadata.get("epoch", 0)) + 1 if resume_metadata else 1
    stop_reason = "max_epochs_reached"
    convergence_enabled = args.convergence_patience > 0
    loss_converged = convergence_enabled and loss_stable_epochs >= args.convergence_patience
    recall_converged = convergence_enabled and recall_stable_epochs >= args.convergence_patience
    already_converged = len(history) >= args.min_epochs and (loss_converged or recall_converged)
    if already_converged:
        criterion = "loss" if loss_converged else "recall"
        stable_epochs = loss_stable_epochs if loss_converged else recall_stable_epochs
        threshold = args.loss_convergence_delta if loss_converged else args.recall_convergence_delta
        stop_reason = (
            f"{criterion}_converged_before_resume:stable_epochs={stable_epochs},"
            f"threshold={threshold:.8f}"
        )
        print(f"[stop] {stop_reason}", flush=True)
        epoch_range = range(0)
    else:
        epoch_range = range(start_epoch, args.max_epochs + 1)

    for epoch in epoch_range:
        sampler.set_epoch(epoch - 1)
        epoch_metrics, global_step, gradient_diagnostics = _train_epoch(
            model,
            loader,
            sampler,
            optimizer,
            visible_ids=visible_ids,
            current_ids=current_ids,
            future_ids=future_ids,
            args=args,
            device=device,
            global_step=global_step,
            gradient_report=gradient_diagnostics,
        )
        validation = _validation(
            model,
            stage=args.stage,
            mapping=mapping,
            validation_rows=extras["retrieval_validation_by_stage"],
            indexing_rows=extras["indexing_by_stage"],
            args=args,
            device=device,
        )
        epoch_record = {"stage": args.stage, "epoch": epoch, "global_step": global_step, **epoch_metrics, "validation": validation}
        if history:
            loss_delta, recall_delta = _convergence_delta(history[-1], epoch_record)
            loss_stable_epochs = (
                loss_stable_epochs + 1
                if loss_delta <= args.loss_convergence_delta
                else 0
            )
            recall_stable_epochs = (
                recall_stable_epochs + 1
                if recall_delta <= args.recall_convergence_delta
                else 0
            )
        else:
            loss_delta = None
            recall_delta = None
        epoch_record["convergence"] = {
            "loss_delta": loss_delta,
            "recall_max_delta": recall_delta,
            "loss_stable_epochs": loss_stable_epochs,
            "recall_stable_epochs": recall_stable_epochs,
        }
        history.append(epoch_record)
        print(f"[epoch] {json.dumps(epoch_record, sort_keys=True)}", flush=True)
        flat = {
            "stage": args.stage,
            "epoch": epoch,
            "global_step": global_step,
            "loss": epoch_metrics["loss"],
            "loss_second": epoch_metrics["loss_second"],
            "batches": epoch_metrics["batches"],
            "seconds": epoch_metrics["seconds"],
            "average_batch_seconds": epoch_metrics["average_batch_seconds"],
            "samples_per_second": epoch_metrics["samples_per_second"],
            "validation_MRR": validation["retrieval"]["MRR"],
            "validation_indexing_Acc@1": validation["indexing"]["Acc@1"],
            "combined_score": validation["combined_score"],
        }
        _append_csv(output / "metrics" / "training_time.csv", flat)

        scores = {
            "combined": float(validation["combined_score"]),
            "retrieval": float(validation["retrieval"]["MRR"]),
            "indexing": float(validation["indexing"]["Acc@1"]),
        }
        improved = [name for name, score in scores.items() if score > best[name][0] + args.early_stopping_min_delta]
        last_path = snapshots_dir / f"epoch_{epoch:02d}"
        metadata = {
            "baseline": "DSI++-Tool-T5-ER",
            "stage": args.stage,
            "num_tools": model.num_tools,
            "epoch": epoch,
            "global_step": global_step,
            "visible_tool_ids": visible_ids,
            "current_task_tool_ids": current_ids,
            "parameter_report": report,
            "inheritance": inheritance,
            "validation": validation,
            "config": vars(args),
        }
        save_snapshot(
            last_path,
            model,
            metadata=metadata,
            optimizer=optimizer if args.save_optimizer_state else None,
            artifacts=_snapshot_artifacts(
                model=model,
                mapping=mapping,
                split=split,
                data_manifest=data_diagnostics,
                replay_manifest=extras["replay_manifest"],
                integrity=integrity,
                gradient_diagnostics=gradient_diagnostics,
                history=history,
            ),
        )
        artifact_report = verify_checkpoint_artifacts(last_path)
        print(f"[checkpoint-artifacts] {json.dumps(artifact_report, sort_keys=True)}", flush=True)
        update_alias(output / "stages" / args.stage / "last", last_path)
        for name in improved:
            best[name] = (scores[name], epoch)
            update_alias(output / "stages" / args.stage / f"best_{name}", last_path)
        if "combined" in improved:
            no_improvement = 0
        else:
            no_improvement += 1

        selected_epochs = {value[1] for value in best.values() if value[1] is not None} | {epoch}
        for candidate in snapshots_dir.glob("epoch_*"):
            candidate_epoch = int(candidate.name.rsplit("_", 1)[1])
            if candidate_epoch not in selected_epochs:
                shutil.rmtree(candidate)
        save_json(history, history_path)
        if args.max_steps and global_step >= args.max_steps:
            stop_reason = f"max_steps_reached:{args.max_steps}"
            print(f"[stop] max_steps={args.max_steps} reached", flush=True)
            break
        if epoch >= args.min_epochs and no_improvement >= args.early_stopping_patience:
            stop_reason = f"combined_validation_no_improvement:{no_improvement}"
            print(f"[stop] combined validation score did not improve for {no_improvement} epochs", flush=True)
            break
        loss_converged = convergence_enabled and loss_stable_epochs >= args.convergence_patience
        recall_converged = convergence_enabled and recall_stable_epochs >= args.convergence_patience
        if epoch >= args.min_epochs and (loss_converged or recall_converged):
            criterion = "loss" if loss_converged else "recall"
            stable_epochs = loss_stable_epochs if loss_converged else recall_stable_epochs
            delta = loss_delta if loss_converged else recall_delta
            threshold = args.loss_convergence_delta if loss_converged else args.recall_convergence_delta
            stop_reason = (
                f"{criterion}_converged:stable_epochs={stable_epochs},"
                f"delta={delta:.8f},threshold={threshold:.8f}"
            )
            print(f"[stop] {stop_reason}", flush=True)
            break

    selected = (output / "stages" / args.stage / "best_combined").resolve()
    update_alias(output / "checkpoints" / f"{args.stage}.pt", selected)
    last_future_check = compare_atomic_rows(
        model.t5,
        [model.atomic_token_ids[tool_id] for tool_id in future_ids],
        future_reference,
    )
    if not last_future_check["unchanged_exactly"]:
        raise AssertionError(f"Future atomic token rows changed before becoming visible: {last_future_check}")
    save_json(gradient_diagnostics, output / "metrics" / f"{args.stage}_gradient_test.json")

    # Reload the selected checkpoint so automatic stage-level test evaluation cannot accidentally use last.
    selected_model = DSIPlusToolT5ER.from_stage_checkpoint(
        selected,
        torch_dtype=torch.float32,
        gradient_checkpointing=False,
    ).to(device)
    selected_future_check = compare_atomic_rows(
        selected_model.t5,
        [selected_model.atomic_token_ids[tool_id] for tool_id in future_ids],
        future_reference,
    )
    if not selected_future_check["unchanged_exactly"]:
        raise AssertionError(
            f"Selected checkpoint future atomic token rows changed before becoming visible: {selected_future_check}"
        )
    future_check = {**selected_future_check, "last_model": last_future_check}
    save_json(future_check, output / "metrics" / f"{args.stage}_future_rows.json")
    write_checkpoint_artifacts(
        selected,
        {
            "gradient_diagnostics.json": gradient_diagnostics,
            "future_rows.json": future_check,
        },
    )
    test_results = {}
    if not args.skip_stage_test_eval:
        for eval_task in seen_stages(args.stage):
            test_rows, summary = __import__(
                "tool_dsi_t5_er.data", fromlist=["build_retrieval_samples"]
            ).build_retrieval_samples(eval_task, "eval", mapping=mapping, data_root=args.data_root)
            result = evaluate_retrieval(
                selected_model,
                test_rows,
                visible_ids,
                batch_size=args.eval_batch_size,
                max_length=args.retrieval_max_length,
                device=device,
                collect_topk_distribution=eval_task == args.stage,
                mapping=mapping,
            )
            test_results[eval_task] = {**result, "mapping_summary": summary}
        scopes = indexing_scopes(args.stage, mapping, extras["indexing_by_stage"])
        test_results["indexing"] = {
            scope: evaluate_indexing(
                selected_model,
                rows,
                visible_ids,
                batch_size=args.eval_batch_size,
                max_length=args.indexing_max_length,
                device=device,
            ) if rows else {"num_samples": 0, "Acc@1": 0.0, "Hit@3": 0.0, "Hit@5": 0.0}
            for scope, rows in scopes.items()
        }
        sample_row = extras["retrieval_validation_by_stage"][args.stage][0]
        test_results["constrained_generation_check"] = verify_constrained_generation(
            selected_model,
            sample_row,
            visible_ids,
            max_length=args.retrieval_max_length,
            device=device,
        )
        if not test_results["constrained_generation_check"]["match"]:
            raise AssertionError("Direct atomic-logit Top-1 differs from constrained generate() Top-1")
    stage_summary = {
        "stage": args.stage,
        "selected_checkpoint": str(selected),
        "checkpoint_alias": str(output / "checkpoints" / f"{args.stage}.pt"),
        "best": best,
        "epochs_completed": len(history),
        "global_steps": global_step,
        "stop_reason": stop_reason,
        "training_seconds": time.perf_counter() - train_started,
        "peak_gpu_memory_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0,
        "future_rows": future_check,
        "test": test_results,
    }
    save_json(stage_summary, output / "metrics" / f"{args.stage}_summary.json")
    write_checkpoint_artifacts(selected, {"stage_summary.json": stage_summary})
    stage_summary["checkpoint_artifacts"] = verify_checkpoint_artifacts(selected)
    save_json(stage_summary, output / "metrics" / f"{args.stage}_summary.json")
    write_checkpoint_artifacts(selected, {"stage_summary.json": stage_summary})
    print(f"[complete] {json.dumps(stage_summary, sort_keys=True)}", flush=True)


if __name__ == "__main__":
    main()
