import argparse
import os
from collections import Counter
from typing import Any, Dict, Iterable, List, Sequence

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .data import (
    DSIPlusDataset,
    build_eval_retrieval_samples,
    build_indexing_samples,
    build_retrieval_samples,
    collate_dsi_plus_batch,
    load_or_create_split,
)
from .eval import run_indexing_evaluation, run_retrieval_evaluation, topk_task_distribution
from .metrics import format_metrics
from .model import (
    DSIPlusToolModel,
    build_model,
    checkpoint_config,
    dsi_plus_loss,
    load_checkpoint_model,
    save_checkpoint,
)
from .replay import build_replay_pool, mix_current_and_replay
from .sam import SAM
from .utils import (
    STAGES,
    append_metrics,
    build_continual_summary,
    check_stage,
    current_task_tool_ids,
    default_metrics_path,
    default_output_dir,
    default_split_path,
    ensure_dir,
    load_json,
    previous_visible_tool_ids,
    print_json,
    resolve_device,
    save_json,
    set_seed,
    stage_index,
    variant_name,
    visible_tool_ids,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the DSI++-Tool baseline.")
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--ckpt", default=None, help="Previous-stage checkpoint for incremental training.")
    parser.add_argument("--mini_subset", action="store_true")
    parser.add_argument("--full_data", action="store_true")
    parser.add_argument("--max_base_tools", type=int, default=500)
    parser.add_argument("--max_incremental_tools", type=int, default=50)
    parser.add_argument("--max_train_samples_per_tool", type=int, default=5)
    parser.add_argument("--max_eval_samples_per_tool", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split_path", default=None)
    parser.add_argument("--mapping_path", default=None)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--metrics_path", default=None)
    parser.add_argument("--save_path", default=None)

    parser.add_argument(
        "--encoder_backend",
                default=None,
        choices=["auto", "sentence_transformer", "hashing", "toolhcl", "toolhcl_st"],
    )
    parser.add_argument("--encoder_model", default="auto")
    parser.add_argument("--encoder_model_path", default=None)
    parser.add_argument(
        "--toolhcl_query_proj_ckpt",
        default=None,
        help="Optional ToolHCL checkpoint containing query_proj_state_dict.",
    )
    parser.add_argument("--llm_pooling", default="embedding_only", choices=["embedding_only", "transformer_layer"])
    parser.add_argument("--hidden_dim", type=int, default=384)

    parser.add_argument("--use_indexing_task", action="store_true")
    parser.add_argument("--replay", dest="replay", action="store_true", default=None)
    parser.add_argument("--no_replay", dest="replay", action="store_false")
    parser.add_argument("--replay_ratio", type=float, default=0.25)
    parser.add_argument("--max_replay_samples_per_task", type=int, default=500)
    parser.add_argument("--replay_indexing_ratio", type=float, default=0.5)
    parser.add_argument("--replay_retrieval_ratio", type=float, default=0.5)

    parser.add_argument("--alpha_retrieval", type=float, default=1.0)
    parser.add_argument("--alpha_indexing", type=float, default=1.0)
    parser.add_argument("--alpha_replay", type=float, default=1.0)

    parser.add_argument("--optimizer", choices=["adamw", "sam"], default="sam")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--rho", type=float, default=0.05)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--topk_distribution_max_samples", type=int, default=2000)
    return parser.parse_args()


def normalize_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.mini_subset and args.full_data:
        raise ValueError("Choose only one of --mini_subset or --full_data.")
    args.encoder_backend_override = args.encoder_backend is not None
    if args.replay is None:
        args.replay = True
    if not args.full_data:
        args.mini_subset = True
    if args.full_data:
        args.max_base_tools = 0
        args.max_incremental_tools = 0
        args.max_train_samples_per_tool = 0
        args.max_eval_samples_per_tool = 0
    if args.encoder_model_path:
        args.encoder_model = args.encoder_model_path
    if args.encoder_backend is None:
        args.encoder_backend = "auto"
    if args.learning_rate is not None:
        args.lr = args.learning_rate
    if args.split_path is None:
        args.split_path = default_split_path(args.seed, args.mini_subset)
    if args.output_dir is None:
        args.output_dir = default_output_dir(
            use_indexing_task=args.use_indexing_task,
            optimizer=args.optimizer,
            replay=args.replay,
        )
    if args.metrics_path is None:
        args.metrics_path = default_metrics_path(
            use_indexing_task=args.use_indexing_task,
            optimizer=args.optimizer,
            replay=args.replay,
        )
    return args


def _build_current_samples(args: argparse.Namespace, mapping: Dict[str, Any]) -> Dict[str, Any]:
    retrieval_samples = build_retrieval_samples(
        stage=args.stage,
        split="train",
        mapping=mapping,
        data_root=args.data_root,
        max_samples_per_tool=args.max_train_samples_per_tool,
        seed=args.seed,
    )
    indexing_samples = (
        build_indexing_samples(stage=args.stage, mapping=mapping, data_root=args.data_root)
        if args.use_indexing_task
        else []
    )
    current_samples = retrieval_samples + indexing_samples
    return {
        "retrieval_samples": retrieval_samples,
        "indexing_samples": indexing_samples,
        "current_samples": current_samples,
        "summary": {
            "retrieval_samples": len(retrieval_samples),
            "indexing_samples": len(indexing_samples),
            "current_samples": len(current_samples),
        },
    }


def _build_train_samples(args: argparse.Namespace, mapping: Dict[str, Any]) -> Dict[str, Any]:
    current = _build_current_samples(args, mapping)
    replay_pool, replay_summary = build_replay_pool(
        stage=args.stage,
        mapping=mapping,
        data_root=args.data_root,
        max_train_samples_per_tool=args.max_train_samples_per_tool,
        seed=args.seed,
        use_indexing_task=args.use_indexing_task,
        max_replay_samples_per_task=args.max_replay_samples_per_task,
        replay_retrieval_ratio=args.replay_retrieval_ratio,
        replay_indexing_ratio=args.replay_indexing_ratio,
    ) if args.replay and args.stage != "base" else ([], {"enabled": False, "num_samples": 0, "by_task": {}})

    train_samples, mix_summary = mix_current_and_replay(
        current_samples=current["current_samples"],
        replay_pool=replay_pool,
        replay_ratio=args.replay_ratio if args.replay and args.stage != "base" else 0.0,
        seed=args.seed + stage_index(args.stage) * 100003,
    )
    return {
        **current,
        "replay_pool": replay_pool,
        "train_samples": train_samples,
        "replay_summary": replay_summary,
        "mix_summary": mix_summary,
    }


def _build_or_load_model(
    args: argparse.Namespace,
    mapping: Dict[str, Any],
    device: torch.device,
) -> DSIPlusToolModel:
    num_total_tools = int(mapping.get("num_total_tools") or len(mapping["tool_to_id"]))
    if args.ckpt:
        model, ckpt_config, _ = load_checkpoint_model(
            args.ckpt,
            device=device,
            encoder_backend_override=args.encoder_backend if args.encoder_backend_override else None,
            toolhcl_query_proj_ckpt_override=args.toolhcl_query_proj_ckpt,
        )
        if model.num_tools != num_total_tools:
            raise ValueError(
                f"Checkpoint classifier size ({model.num_tools}) does not match sampled mapping "
                f"num_total_tools ({num_total_tools}). Use the same split_path/mapping_path."
            )
        print(f"[train] loaded checkpoint {args.ckpt} from stage={ckpt_config.get('stage')}")
    else:
        if args.stage != "base":
            print(f"[train] warning: no --ckpt supplied for {args.stage}; initializing from scratch.")
        model = build_model(
            encoder_backend=args.encoder_backend,
            encoder_model=args.encoder_model,
            hidden_dim=args.hidden_dim,
            num_tools=num_total_tools,
            device=device,
            llm_pooling=args.llm_pooling,
            toolhcl_query_proj_ckpt=args.toolhcl_query_proj_ckpt,
        )

    for name, param in model.named_parameters():
        param.requires_grad = not name.startswith("encoder.")
    return model


def _parameter_trainability(model: DSIPlusToolModel) -> Dict[str, Any]:
    trainable_names: List[str] = []
    trainable_params = 0
    frozen_params = 0
    for name, param in model.named_parameters():
        count = int(param.numel())
        if param.requires_grad:
            trainable_names.append(name)
            trainable_params += count
        else:
            frozen_params += count
    return {
        "trainable_names": trainable_names,
        "trainable_parameter_count": trainable_params,
        "frozen_parameter_count": frozen_params,
    }


def _make_optimizer(args: argparse.Namespace, model: DSIPlusToolModel):
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found. The DSI++ classifier head should be trainable.")
    if args.optimizer == "sam":
        return SAM(
            trainable_params,
            AdamW,
            rho=args.rho,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    return AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)


def _loss_for_batch(
    *,
    model: DSIPlusToolModel,
    batch: Dict[str, Any],
    visible_ids: Sequence[int],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, Dict[str, float]]:
    outputs = model(batch["input_text"])
    return dsi_plus_loss(
        outputs,
        batch["target_tool_id"].to(device),
        visible_ids,
        model.num_tools,
        sample_types=batch["sample_type"],
        is_replay=batch["is_replay"].to(device),
        alpha_retrieval=args.alpha_retrieval,
        alpha_indexing=args.alpha_indexing,
        alpha_replay=args.alpha_replay,
    )


def _train_one_epoch(
    model: DSIPlusToolModel,
    loader: DataLoader,
    optimizer,
    optimizer_type: str,
    visible_ids: Sequence[int],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    sums = {
        "loss": 0.0,
        "loss_ce": 0.0,
        "loss_second": 0.0,
        "loss_retrieval": 0.0,
        "loss_indexing": 0.0,
        "loss_replay": 0.0,
        "loss_current": 0.0,
        "candidate_count_mean": 0.0,
    }
    total = 0
    sample_type_counts: Counter[str] = Counter()
    replay_count = 0

    for batch in loader:
        batch_size = len(batch["input_text"])
        if optimizer_type == "sam":
            optimizer.zero_grad(set_to_none=True)
            loss, parts = _loss_for_batch(model=model, batch=batch, visible_ids=visible_ids, args=args, device=device)
            loss.backward()
            optimizer.first_step(zero_grad=True)

            loss_second, _ = _loss_for_batch(model=model, batch=batch, visible_ids=visible_ids, args=args, device=device)
            loss_second.backward()
            optimizer.second_step(zero_grad=True)
            parts["loss_second"] = float(loss_second.detach().cpu())
        else:
            optimizer.zero_grad(set_to_none=True)
            loss, parts = _loss_for_batch(model=model, batch=batch, visible_ids=visible_ids, args=args, device=device)
            loss.backward()
            optimizer.step()
            parts["loss_second"] = 0.0

        total += batch_size
        replay_count += int(batch["is_replay"].sum().item())
        sample_type_counts.update(str(x) for x in batch["sample_type"])
        for key in sums:
            sums[key] += float(parts.get(key, 0.0)) * batch_size

    if total == 0:
        return sums
    averaged = {key: value / total for key, value in sums.items()}
    averaged["num_samples"] = total
    averaged["num_replay_samples"] = replay_count
    averaged["replay_ratio_observed"] = replay_count / max(total, 1)
    averaged["retrieval_samples_seen"] = int(sample_type_counts.get("retrieval", 0))
    averaged["indexing_samples_seen"] = int(sample_type_counts.get("indexing", 0))
    return averaged


@torch.no_grad()
def classifier_norm_diagnostics(
    model: DSIPlusToolModel,
    *,
    task_to_tool_ids: Dict[str, List[int]],
    old_tool_ids: Iterable[int],
    new_tool_ids: Iterable[int],
    visible_ids: Iterable[int],
) -> Dict[str, Any]:
    def stats(ids: Iterable[int]) -> Dict[str, float]:
        idx = [int(x) for x in ids]
        if not idx:
            return {
                "num_tools": 0,
                "weight_norm_mean": 0.0,
                "weight_norm_max": 0.0,
                "bias_mean": 0.0,
                "bias_max": 0.0,
                "bias_abs_max": 0.0,
            }
        tensor_idx = torch.tensor(idx, dtype=torch.long, device=model.classifier.weight.device)
        weights = model.classifier.weight.index_select(0, tensor_idx).detach()
        bias = model.classifier.bias.index_select(0, tensor_idx).detach()
        norms = weights.norm(dim=1)
        return {
            "num_tools": len(idx),
            "weight_norm_mean": float(norms.mean().cpu()),
            "weight_norm_max": float(norms.max().cpu()),
            "bias_mean": float(bias.mean().cpu()),
            "bias_max": float(bias.max().cpu()),
            "bias_abs_max": float(bias.abs().max().cpu()),
        }

    return {
        "old_tools": stats(old_tool_ids),
        "new_tools": stats(new_tool_ids),
        "visible_tools": stats(visible_ids),
        "by_task": {stage: stats(task_to_tool_ids.get(stage, [])) for stage in STAGES},
    }


def _post_train_retrieval_eval(
    args: argparse.Namespace,
    model: DSIPlusToolModel,
    mapping: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Dict[str, Any]]:
    eval_results: Dict[str, Dict[str, Any]] = {}
    eval_plan = [(args.stage, "local"), (args.stage, "global")]
    for prior in STAGES[: stage_index(args.stage)]:
        eval_plan.append((prior, "global"))

    for eval_task, mode in eval_plan:
        key = f"{eval_task}_{mode}"
        try:
            metrics = run_retrieval_evaluation(
                model=model,
                checkpoint_stage=args.stage,
                eval_task=eval_task,
                mode=mode,
                mapping=mapping,
                data_root=args.data_root,
                max_eval_samples_per_tool=args.max_eval_samples_per_tool,
                seed=args.seed,
                batch_size=args.batch_size,
                device=device,
            )
            eval_results[key] = metrics
            print(f"[eval:{key}] {format_metrics(metrics)} candidates={metrics['num_candidates']}")
        except FileNotFoundError as exc:
            eval_results[key] = {"error": str(exc), "valid_samples": 0}
            print(f"[eval:{key}] skipped: {exc}")
    return eval_results


def _post_train_indexing_eval(
    args: argparse.Namespace,
    model: DSIPlusToolModel,
    mapping: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Dict[str, Any]]:
    if not args.use_indexing_task:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for eval_task in STAGES[: stage_index(args.stage) + 1]:
        key = f"{eval_task}_global_indexing"
        metrics = run_indexing_evaluation(
            model=model,
            checkpoint_stage=args.stage,
            eval_task=eval_task,
            mode="global",
            mapping=mapping,
            data_root=args.data_root,
            batch_size=args.batch_size,
            device=device,
        )
        out[key] = metrics
        print(
            f"[indexing:{key}] acc={metrics.get('indexing_accuracy', 0.0):.2f} "
            f"valid={metrics.get('valid_samples', 0)} candidates={metrics.get('num_candidates', 0)}"
        )
    return out


def _topk_distribution_diagnostic(
    args: argparse.Namespace,
    model: DSIPlusToolModel,
    mapping: Dict[str, Any],
    visible_ids: Sequence[int],
    device: torch.device,
) -> Dict[str, Any]:
    samples: List[Dict[str, Any]] = []
    for eval_task in STAGES[: stage_index(args.stage) + 1]:
        samples.extend(
            build_eval_retrieval_samples(
                eval_task=eval_task,
                mapping=mapping,
                data_root=args.data_root,
                max_eval_samples_per_tool=args.max_eval_samples_per_tool,
                seed=args.seed + stage_index(eval_task) * 1777,
            )
        )
    return topk_task_distribution(
        model=model,
        samples=samples,
        candidate_tool_ids=visible_ids,
        mapping=mapping,
        batch_size=args.batch_size,
        device=device,
        k=5,
        max_samples=args.topk_distribution_max_samples,
        seed=args.seed + stage_index(args.stage) * 2917,
    )


def _args_config(args: argparse.Namespace) -> Dict[str, Any]:
    keys = [
        "stage",
        "ckpt",
        "mini_subset",
        "full_data",
        "max_base_tools",
        "max_incremental_tools",
        "max_train_samples_per_tool",
        "max_eval_samples_per_tool",
        "seed",
        "split_path",
        "mapping_path",
        "data_root",
        "encoder_backend",
        "encoder_model",
        "toolhcl_query_proj_ckpt",
        "llm_pooling",
        "hidden_dim",
        "use_indexing_task",
        "replay",
        "replay_ratio",
        "max_replay_samples_per_task",
        "replay_indexing_ratio",
        "replay_retrieval_ratio",
        "alpha_retrieval",
        "alpha_indexing",
        "alpha_replay",
        "optimizer",
        "epochs",
        "batch_size",
        "lr",
        "weight_decay",
        "rho",
        "device",
    ]
    return {key: getattr(args, key) for key in keys if hasattr(args, key)}


def _metric_row(
    *,
    checkpoint_stage: str,
    eval_task: str,
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "checkpoint_stage": checkpoint_stage,
        "eval_task": eval_task,
        "candidates": int(metrics.get("num_candidates", 0)),
        "valid_samples": int(metrics.get("valid_samples", 0)),
        "Recall@1": float(metrics.get("recall@1", 0.0)),
        "Recall@3": float(metrics.get("recall@3", 0.0)),
        "Recall@5": float(metrics.get("recall@5", 0.0)),
        "NDCG@1": float(metrics.get("ndcg@1", 0.0)),
        "NDCG@3": float(metrics.get("ndcg@3", 0.0)),
        "NDCG@5": float(metrics.get("ndcg@5", 0.0)),
        "MRR": float(metrics.get("mrr", 0.0)),
    }


def _build_summary_tables(metrics_payload: Dict[str, Any]) -> Dict[str, Any]:
    current_task_global_eval: List[Dict[str, Any]] = []
    all_seen_global_eval_by_checkpoint: List[Dict[str, Any]] = []
    current_task_local_eval: List[Dict[str, Any]] = []
    indexing_accuracy_by_checkpoint: List[Dict[str, Any]] = []
    classifier_norm_by_checkpoint: Dict[str, Any] = {}
    topk_task_distribution: Dict[str, Any] = {}

    for stage in STAGES:
        payload = metrics_payload.get(stage)
        if not isinstance(payload, dict):
            continue
        evals = payload.get("eval", {})
        current_global = evals.get(f"{stage}_global")
        if isinstance(current_global, dict):
            current_task_global_eval.append(
                _metric_row(checkpoint_stage=stage, eval_task=stage, metrics=current_global)
            )
        current_local = evals.get(f"{stage}_local")
        if isinstance(current_local, dict):
            current_task_local_eval.append(
                _metric_row(checkpoint_stage=stage, eval_task=stage, metrics=current_local)
            )
        for eval_task in STAGES[: stage_index(stage) + 1]:
            metrics = evals.get(f"{eval_task}_global")
            if isinstance(metrics, dict):
                all_seen_global_eval_by_checkpoint.append(
                    _metric_row(checkpoint_stage=stage, eval_task=eval_task, metrics=metrics)
                )

        diagnostics = payload.get("diagnostics", {})
        idx_eval = diagnostics.get("indexing_eval", {}) if isinstance(diagnostics, dict) else {}
        for key, value in sorted(idx_eval.items()):
            if not isinstance(value, dict):
                continue
            eval_task = key.replace("_global_indexing", "")
            indexing_accuracy_by_checkpoint.append(
                {
                    "checkpoint_stage": stage,
                    "eval_task": eval_task,
                    "indexing_accuracy": float(value.get("indexing_accuracy", value.get("recall@1", 0.0))),
                    "valid_samples": int(value.get("valid_samples", 0)),
                    "candidates": int(value.get("num_candidates", 0)),
                }
            )
        classifier_norm_by_checkpoint[stage] = diagnostics.get("classifier_norm", {})
        topk_task_distribution[stage] = diagnostics.get("topk_task_distribution", {})

    final_task3_global_eval = [
        {
            key: value
            for key, value in row.items()
            if key != "checkpoint_stage"
        }
        for row in all_seen_global_eval_by_checkpoint
        if row.get("checkpoint_stage") == "task3"
    ]

    forgetting_metrics: Dict[str, Any] = {}
    task_best: Dict[str, Dict[str, Any]] = {}
    task_final: Dict[str, Dict[str, Any]] = {}
    for row in current_task_global_eval:
        task_best[str(row["eval_task"])] = row
    for row in final_task3_global_eval:
        task_final[str(row["eval_task"])] = row
    for task, learned in task_best.items():
        final = task_final.get(task)
        if not final:
            continue
        forgetting_metrics[task] = {
            "Recall@1_drop": float(learned.get("Recall@1", 0.0)) - float(final.get("Recall@1", 0.0)),
            "Recall@5_drop": float(learned.get("Recall@5", 0.0)) - float(final.get("Recall@5", 0.0)),
            "MRR_drop": float(learned.get("MRR", 0.0)) - float(final.get("MRR", 0.0)),
        }

    return {
        "current_task_global_eval": current_task_global_eval,
        "all_seen_global_eval_by_checkpoint": all_seen_global_eval_by_checkpoint,
        "final_task3_global_eval": final_task3_global_eval,
        "current_task_local_eval": current_task_local_eval,
        "indexing_accuracy_by_checkpoint": indexing_accuracy_by_checkpoint,
        "classifier_norm_by_checkpoint": classifier_norm_by_checkpoint,
        "topk_task_distribution": topk_task_distribution,
        "forgetting_metrics": forgetting_metrics,
    }


def _refresh_summary_tables(metrics_path: str) -> None:
    if not os.path.exists(metrics_path):
        return
    payload = load_json(metrics_path)
    if not isinstance(payload, dict):
        return
    payload["summary_tables"] = _build_summary_tables(payload)
    save_json(payload, metrics_path)


def main() -> None:
    args = normalize_args(parse_args())
    args.stage = check_stage(args.stage)

    set_seed(args.seed)
    device = resolve_device(args.device)
    ensure_dir(args.output_dir)

    split, mapping, mapping_path = load_or_create_split(
        split_path=args.split_path,
        mapping_path=args.mapping_path,
        seed=args.seed,
        data_root=args.data_root,
        max_base_tools=args.max_base_tools,
        max_incremental_tools=args.max_incremental_tools,
        full_data=args.full_data,
    )
    task_to_tool_ids = mapping["task_to_tool_ids"]
    visible_ids = visible_tool_ids(args.stage, task_to_tool_ids)
    current_ids = current_task_tool_ids(args.stage, task_to_tool_ids)
    old_ids = previous_visible_tool_ids(args.stage, task_to_tool_ids)
    variant = variant_name(use_indexing_task=args.use_indexing_task, optimizer=args.optimizer, replay=args.replay)

    print(
        f"[split] loaded split={args.split_path} mapping={mapping_path} "
        f"num_total_tools={mapping.get('num_total_tools', len(mapping['tool_to_id']))}"
    )
    print(f"[mode] {'mini_subset' if args.mini_subset else 'full_data'} variant={variant}")
    print(
        f"[stage] {args.stage}: current_task_tool_ids={len(current_ids)} "
        f"visible_tool_ids={len(visible_ids)} old_tool_ids={len(old_ids)}"
    )

    sample_payload = _build_train_samples(args, mapping)
    train_samples = sample_payload["train_samples"]
    if not train_samples:
        raise RuntimeError(
            f"No train samples for stage={args.stage} after sampled-split filtering. "
            "Check retrieval files, tool metadata, and split_path."
        )
    print_json("[data] current sample summary", sample_payload["summary"])
    print_json("[data] replay pool summary", sample_payload["replay_summary"])
    print_json("[data] epoch mix summary", sample_payload["mix_summary"])

    model = _build_or_load_model(args, mapping, device)
    trainability = _parameter_trainability(model)
    print_json("[diagnostic] parameter trainability", trainability)

    optimizer = _make_optimizer(args, model)
    loader = DataLoader(
        DSIPlusDataset(train_samples),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_dsi_plus_batch,
    )

    epoch_logs: List[Dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        metrics = _train_one_epoch(
            model=model,
            loader=loader,
            optimizer=optimizer,
            optimizer_type=args.optimizer,
            visible_ids=visible_ids,
            args=args,
            device=device,
        )
        epoch_logs.append(metrics)
        extra = f" second={metrics['loss_second']:.4f}" if args.optimizer == "sam" else ""
        print(
            f"[train] epoch={epoch}/{args.epochs} loss={metrics['loss']:.4f} "
            f"retrieval={metrics['loss_retrieval']:.4f} indexing={metrics['loss_indexing']:.4f} "
            f"replay={metrics['loss_replay']:.4f}{extra}"
        )

    norm_diag = classifier_norm_diagnostics(
        model,
        task_to_tool_ids=task_to_tool_ids,
        old_tool_ids=old_ids,
        new_tool_ids=current_ids,
        visible_ids=visible_ids,
    )
    print_json("[diagnostic] classifier norm old/new/by_task", norm_diag)

    indexing_eval = _post_train_indexing_eval(args, model, mapping, device)
    topk_distribution = _topk_distribution_diagnostic(args, model, mapping, visible_ids, device)
    print_json("[diagnostic] top-5 task distribution", topk_distribution)

    save_path = args.save_path or os.path.join(args.output_dir, f"{args.stage}.pt")
    ensure_dir(os.path.dirname(save_path))
    config = checkpoint_config(
        model,
        stage=args.stage,
        encoder_backend=args.encoder_backend,
        encoder_model=args.encoder_model,
        llm_pooling=args.llm_pooling,
        split_path=args.split_path,
        mapping_path=mapping_path,
        optimizer=args.optimizer,
        use_indexing_task=args.use_indexing_task,
        replay=args.replay,
        toolhcl_query_proj_ckpt=args.toolhcl_query_proj_ckpt,
    )
    save_checkpoint(
        save_path,
        model,
        config,
        extra={
            "train_epochs": epoch_logs,
            "classifier_norm": norm_diag,
            "topk_task_distribution": topk_distribution,
            "replay_summary": sample_payload["replay_summary"],
            "mix_summary": sample_payload["mix_summary"],
            "split": split,
            "visible_tool_ids": visible_ids,
            "current_task_tool_ids": current_ids,
        },
    )
    print(f"[ckpt] saved {save_path}")

    eval_results = _post_train_retrieval_eval(args, model, mapping, device)
    cl_summary = build_continual_summary(args.metrics_path, args.stage, eval_results)
    print_json("[continual] summary", cl_summary)

    stage_payload = {
        "variant": variant,
        "checkpoint": save_path,
        "split_path": args.split_path,
        "mapping_path": mapping_path,
        "args": _args_config(args),
        "train": {
            "num_samples": len(train_samples),
            "epochs": epoch_logs,
            "visible_tool_ids": len(visible_ids),
            "current_task_tool_ids": len(current_ids),
            "old_tool_ids": len(old_ids),
            "retrieval_samples": len(sample_payload["retrieval_samples"]),
            "indexing_samples": len(sample_payload["indexing_samples"]),
            "replay_pool_samples": len(sample_payload["replay_pool"]),
        },
        "replay": {
            "pool": sample_payload["replay_summary"],
            "mix": sample_payload["mix_summary"],
        },
        "diagnostics": {
            "classifier_norm": norm_diag,
            "trainability": trainability,
            "indexing_eval": indexing_eval,
            "topk_task_distribution": topk_distribution,
        },
        "eval": eval_results,
        "continual_summary": cl_summary,
    }
    append_metrics(
        args.metrics_path,
        args.stage,
        stage_payload,
    )
    _refresh_summary_tables(args.metrics_path)
    print(f"[metrics] updated {args.metrics_path}")


if __name__ == "__main__":
    main()
