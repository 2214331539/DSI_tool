#!/usr/bin/env python
"""Print the fixed checkpoint x eval_task matrix from eval_matrix.json."""

import argparse
import json
import math
from typing import Any, Dict, List


ORDER = [
    ("base.pt", "base"),
    ("task1.pt", "base"),
    ("task1.pt", "task1"),
    ("task2.pt", "base"),
    ("task2.pt", "task1"),
    ("task2.pt", "task2"),
    ("task3.pt", "base"),
    ("task3.pt", "task1"),
    ("task3.pt", "task2"),
    ("task3.pt", "task3"),
]


def _load_rows(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict) and isinstance(payload.get("eval_matrix"), list):
        rows = payload["eval_matrix"]
    elif isinstance(payload, dict) and isinstance(payload.get("all_seen_global_eval_by_checkpoint"), list):
        rows = []
        for item in payload["all_seen_global_eval_by_checkpoint"]:
            stage = item.get("checkpoint_stage", "")
            rows.append(
                {
                    "checkpoint": item.get("checkpoint", f"{stage}.pt"),
                    "eval_task": item.get("eval_task", ""),
                    "R@1": item.get("R@1", item.get("Recall@1", 0.0)),
                    "R@3": item.get("R@3", item.get("Recall@3", 0.0)),
                    "R@5": item.get("R@5", item.get("Recall@5", 0.0)),
                    "NDCG@1": item.get("NDCG@1", 0.0),
                    "NDCG@3": item.get("NDCG@3", 0.0),
                    "NDCG@5": item.get("NDCG@5", 0.0),
                    "MRR": item.get("MRR", 0.0),
                }
            )
    else:
        raise ValueError(f"Cannot find eval matrix rows in {path}")

    by_key = {(str(row.get("checkpoint")), str(row.get("eval_task"))): row for row in rows}
    ordered = [by_key[key] for key in ORDER if key in by_key]
    return ordered


def _validate(rows: List[Dict[str, Any]]) -> None:
    for row in rows:
        values = {key: float(row.get(key, 0.0)) for key in ["R@1", "R@3", "R@5", "NDCG@1", "NDCG@3", "NDCG@5", "MRR"]}
        for key, value in values.items():
            if math.isnan(value) or math.isinf(value):
                raise ValueError(f"{row.get('checkpoint')} {row.get('eval_task')} has invalid {key}={value}")
            if value < -1e-9 or value > 100.000001:
                raise ValueError(f"{row.get('checkpoint')} {row.get('eval_task')} has out-of-range {key}={value}")
        if values["R@1"] > values["R@3"] + 1e-9 or values["R@3"] > values["R@5"] + 1e-9:
            raise ValueError(f"Recall monotonicity failed for {row.get('checkpoint')} {row.get('eval_task')}")


def _print(rows: List[Dict[str, Any]]) -> None:
    columns = ["checkpoint", "eval_task", "R@1", "R@3", "R@5", "NDCG@1", "NDCG@3", "NDCG@5", "MRR"]
    widths = {col: len(col) for col in columns}
    for row in rows:
        for col in columns:
            value = row.get(col, "")
            text = f"{float(value):.2f}" if col not in {"checkpoint", "eval_task"} else str(value)
            widths[col] = max(widths[col], len(text))

    print(" | ".join(col.ljust(widths[col]) for col in columns))
    print("-+-".join("-" * widths[col] for col in columns))
    for row in rows:
        parts = []
        for col in columns:
            value = row.get(col, "")
            parts.append((f"{float(value):.2f}" if col not in {"checkpoint", "eval_task"} else str(value)).ljust(widths[col]))
        print(" | ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("eval_matrix_json")
    args = parser.parse_args()
    rows = _load_rows(args.eval_matrix_json)
    _validate(rows)
    _print(rows)


if __name__ == "__main__":
    main()
