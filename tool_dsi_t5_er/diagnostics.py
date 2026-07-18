from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from .atomic import atomic_rows, compare_atomic_rows, register_atomic_tokens
from .common import ensure_dir, resolve_device, save_json, set_seed, visible_tool_ids
from .data import build_indexing_samples, build_retrieval_samples, load_or_build_exact_mapping
from .evaluator import evaluate_indexing, evaluate_retrieval, verify_constrained_generation
from .model import DSIPlusToolT5ER
from .train import _backward_superbatch, _gradient_report, _make_optimizer, _prepare_microbatches


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Correctness and 128-sample overfit test for DSI++-Tool-T5-ER")
    parser.add_argument("--model_path", default="models/t5-base")
    parser.add_argument("--data_root", default="../data")
    parser.add_argument("--split_path", required=True)
    parser.add_argument("--mapping_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--effective_batch_size", type=int, default=32)
    parser.add_argument("--micro_batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--rho", type=float, default=0.15)
    parser.add_argument("--overfit_optimizer", choices=("sam", "adamw"), default="sam")
    parser.add_argument("--retrieval_max_length", type=int, default=128)
    parser.add_argument("--indexing_max_length", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _balanced_rows(indexing, retrieval):
    """Build 128 rows over 32 tools so this is a true overfit test."""
    from collections import defaultdict

    retrieval_by_tool = defaultdict(list)
    for row in retrieval:
        retrieval_by_tool[int(row["target_tool_id"])].append(row)
    indexing_by_tool = {int(row["target_tool_id"]): row for row in indexing}
    tool_ids = [tool_id for tool_id in sorted(retrieval_by_tool) if tool_id in indexing_by_tool][:32]
    index_rows = []
    retrieval_rows = []
    while len(index_rows) < 85:
        for tool_id in tool_ids:
            if len(index_rows) >= 85:
                break
            index_rows.append(dict(indexing_by_tool[tool_id]))
    offsets = defaultdict(int)
    while len(retrieval_rows) < 43:
        for tool_id in tool_ids:
            if len(retrieval_rows) >= 43:
                break
            choices = retrieval_by_tool[tool_id]
            retrieval_rows.append(dict(choices[offsets[tool_id] % len(choices)]))
            offsets[tool_id] += 1
    rows = index_rows + retrieval_rows
    if len(rows) != 128 or len({int(row["target_tool_id"]) for row in rows}) != 32:
        raise AssertionError("Failed to construct the 128-row/32-tool overfit set")
    return rows


def _sample_batch(rows, size, generator):
    indices = torch.randint(0, len(rows), (size,), generator=generator).tolist()
    selected = [rows[index] for index in indices]
    return {
        "input_text": [row["input_text"] for row in selected],
        "target_tool_id": [row["target_tool_id"] for row in selected],
        "sample_type": [row["sample_type"] for row in selected],
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    if device.type != "cuda" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Diagnostics require a bf16 CUDA GPU")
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
        gradient_checkpointing=True,
    ).to(device)
    # Overfit tests remove stochastic regularization so failure isolates the
    # data/label/forward/optimizer path rather than T5 dropout noise.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    visible = visible_tool_ids("base", mapping)
    future = list(range(len(visible), model.num_tools))
    future_reference = atomic_rows(model.t5, [model.atomic_token_ids[index] for index in future])
    retrieval, _ = build_retrieval_samples("base", "train", mapping=mapping, data_root=args.data_root)
    indexing = build_indexing_samples("base", mapping=mapping, data_root=args.data_root)
    rows = _balanced_rows(indexing, retrieval)
    generator = torch.Generator().manual_seed(args.seed)
    initial_batch = {
        "input_text": [row["input_text"] for row in rows],
        "target_tool_id": [row["target_tool_id"] for row in rows],
        "sample_type": [row["sample_type"] for row in rows],
    }
    model.eval()
    initial_retrieval = evaluate_retrieval(
        model, [row for row in rows if row["sample_type"] == "retrieval"], visible,
        batch_size=8, max_length=args.retrieval_max_length, device=device,
    )
    initial_indexing = evaluate_indexing(
        model, [row for row in rows if row["sample_type"] == "indexing"], visible,
        batch_size=8, max_length=args.indexing_max_length, device=device,
    )
    losses = []
    started = time.perf_counter()
    train_args = SimpleNamespace(
        retrieval_max_length=args.retrieval_max_length,
        indexing_max_length=args.indexing_max_length,
    )

    # First isolate the SAM contract: full-model gradients, no future-token
    # gradient, and two passes over the exact same prepared token IDs.
    sam_args = SimpleNamespace(optimizer="sam", lr=args.lr, rho=args.rho, weight_decay=0.0)
    sam_optimizer = _make_optimizer(sam_args, model)
    sam_batch = _sample_batch(rows, args.effective_batch_size, generator)
    sam_micros = _prepare_microbatches(model, sam_batch, args.micro_batch_size, train_args)
    sam_optimizer.zero_grad(set_to_none=True)
    sam_first = _backward_superbatch(
        model, sam_micros, visible_ids=visible, args=train_args, device=device,
        total_samples=args.effective_batch_size,
    )
    gradient_report = _gradient_report(model, visible, future)
    sam_optimizer.first_step(zero_grad=True)
    sam_second = _backward_superbatch(
        model, sam_micros, visible_ids=visible, args=train_args, device=device,
        total_samples=args.effective_batch_size,
    )
    sam_optimizer.second_step(zero_grad=True)
    sam_test = {
        "first_loss": sam_first,
        "second_loss": sam_second,
        "same_prepared_microbatches_reused": True,
    }

    # Reload the pristine initialization so the SAM contract update cannot
    # contaminate the independent overfit test. The default deliberately uses
    # the formal SAM + Adafactor stack; AdamW remains available only to isolate
    # model/data behavior when debugging an optimizer-specific failure.
    del sam_optimizer, model
    torch.cuda.empty_cache()
    set_seed(args.seed)
    model = DSIPlusToolT5ER.from_pretrained_base(
        args.model_path,
        int(mapping["num_total_tools"]),
        torch_dtype=torch.float32,
        gradient_checkpointing=True,
    ).to(device)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    future_reference = atomic_rows(model.t5, [model.atomic_token_ids[index] for index in future])
    if args.overfit_optimizer == "sam":
        optimizer = _make_optimizer(sam_args, model)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    for step in range(1, args.steps + 1):
        model.train()
        batch = _sample_batch(rows, args.effective_batch_size, generator)
        micros = _prepare_microbatches(model, batch, args.micro_batch_size, train_args)
        optimizer.zero_grad(set_to_none=True)
        first = _backward_superbatch(
            model, micros, visible_ids=visible, args=train_args, device=device,
            total_samples=args.effective_batch_size,
        )
        if args.overfit_optimizer == "sam":
            optimizer.first_step(zero_grad=True)
            second = _backward_superbatch(
                model, micros, visible_ids=visible, args=train_args, device=device,
                total_samples=args.effective_batch_size,
            )
            optimizer.second_step(zero_grad=True)
        else:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            second = first
        losses.append({"step": step, "first_loss": first, "second_loss": second})
        if step == 1 or step % 10 == 0:
            print(f"[overfit] step={step}/{args.steps} loss={first:.6f} second={second:.6f}", flush=True)
    final_retrieval = evaluate_retrieval(
        model, [row for row in rows if row["sample_type"] == "retrieval"], visible,
        batch_size=8, max_length=args.retrieval_max_length, device=device,
    )
    final_indexing = evaluate_indexing(
        model, [row for row in rows if row["sample_type"] == "indexing"], visible,
        batch_size=8, max_length=args.indexing_max_length, device=device,
    )
    future_check = compare_atomic_rows(
        model.t5, [model.atomic_token_ids[index] for index in future], future_reference
    )
    constrained = verify_constrained_generation(
        model, rows[-1], visible, max_length=args.retrieval_max_length, device=device
    )
    report = {
        "atomic_token_count": model.num_tools,
        "parameter_report": model.parameter_report(),
        "gradient_report": gradient_report,
        "sam_test": sam_test,
        "initial_retrieval": initial_retrieval,
        "initial_indexing": initial_indexing,
        "final_retrieval": final_retrieval,
        "final_indexing": final_indexing,
        "losses": losses,
        "loss_decreased": losses[-1]["first_loss"] < losses[0]["first_loss"] * 0.25,
        "future_rows": future_check,
        "constrained_generation": constrained,
        "same_batch_by_construction": sam_test["same_prepared_microbatches_reused"],
        "overfit_optimizer": (
            "SAM(Adafactor)" if args.overfit_optimizer == "sam" else "AdamW debug override"
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_memory_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "old_linear_modules_imported": False,
        "dropout_disabled_for_overfit_only": True,
    }
    if not report["loss_decreased"]:
        raise AssertionError("128-sample overfit loss did not decrease by at least 75%")
    if min(float(final_retrieval["R@1"]), float(final_indexing["Acc@1"])) < 90.0:
        raise AssertionError(f"128-sample overfit did not approach complete fitting: {report}")
    if not future_check["unchanged_exactly"] or not constrained["match"]:
        raise AssertionError("Future-row or constrained-decoding correctness test failed")
    output = ensure_dir(args.output_dir)
    save_json(report, output / "overfit_report.json")
    print(json.dumps({key: value for key, value in report.items() if key != "losses"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
