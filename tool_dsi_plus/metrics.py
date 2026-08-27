from typing import Dict, Iterable, List

import torch


def ranking_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    candidate_tool_ids: Iterable[int],
    ks: Iterable[int] = (1, 3, 5),
) -> Dict[str, float]:
    candidate_ids = [int(x) for x in candidate_tool_ids]
    ks = [int(k) for k in ks]
    out = {f"recall@{k}": 0.0 for k in ks}
    out.update({f"ndcg@{k}": 0.0 for k in ks})
    out["mrr"] = 0.0
    out["valid_samples"] = 0

    if logits.numel() == 0 or not candidate_ids:
        return out

    device = logits.device
    candidate_tensor = torch.tensor(candidate_ids, dtype=torch.long, device=device)
    candidate_logits = logits.index_select(1, candidate_tensor)

    # There is exactly one relevant tool per query. Its rank can be computed
    # directly without sorting every candidate, which is substantially cheaper
    # for the 10K-20K tool candidate sets used by Transaction.
    local_lookup = torch.full((logits.shape[1],), -1, dtype=torch.long, device=device)
    local_lookup[candidate_tensor] = torch.arange(candidate_tensor.numel(), device=device)
    targets = targets.to(device=device, dtype=torch.long)
    in_range = (targets >= 0) & (targets < local_lookup.numel())
    target_local = torch.full_like(targets, -1)
    target_local[in_range] = local_lookup[targets[in_range]]
    valid_mask = target_local >= 0
    valid = int(valid_mask.sum().item())
    out["valid_samples"] = valid
    if valid > 0:
        valid_logits = candidate_logits[valid_mask]
        valid_target_local = target_local[valid_mask]
        target_scores = valid_logits.gather(1, valid_target_local.unsqueeze(1))
        ranks = (valid_logits > target_scores).sum(dim=1) + 1
        ranks_float = ranks.to(dtype=torch.float32)
        out["mrr"] = float((1.0 / ranks_float).mean().item() * 100.0)
        for k in ks:
            k_eff = min(k, len(candidate_ids))
            hits = ranks <= k_eff
            out[f"recall@{k}"] = float(hits.float().mean().item() * 100.0)
            discounted = torch.where(
                hits,
                1.0 / torch.log2(ranks_float + 1.0),
                torch.zeros_like(ranks_float),
            )
            out[f"ndcg@{k}"] = float(discounted.mean().item() * 100.0)
    return out


def merge_metric_batches(metric_batches: List[Dict[str, float]]) -> Dict[str, float]:
    if not metric_batches:
        return {
            "recall@1": 0.0,
            "recall@3": 0.0,
            "recall@5": 0.0,
            "ndcg@1": 0.0,
            "ndcg@3": 0.0,
            "ndcg@5": 0.0,
            "mrr": 0.0,
            "valid_samples": 0,
        }

    count = sum(int(m.get("valid_samples", 0)) for m in metric_batches)
    keys = [k for k in metric_batches[0] if k != "valid_samples"]
    out = {"valid_samples": count}
    for key in keys:
        if count == 0:
            out[key] = 0.0
            continue
        out[key] = sum(float(m.get(key, 0.0)) * int(m.get("valid_samples", 0)) for m in metric_batches) / count
    return out


def format_metrics(metrics: Dict[str, float]) -> str:
    keys = ["recall@1", "recall@3", "recall@5", "ndcg@1", "ndcg@3", "ndcg@5", "mrr"]
    parts = [f"{k}={metrics.get(k, 0.0):.2f}" for k in keys]
    parts.append(f"valid={int(metrics.get('valid_samples', 0))}")
    return " ".join(parts)
