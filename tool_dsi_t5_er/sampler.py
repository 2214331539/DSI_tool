from __future__ import annotations

import math
import random
from collections import Counter
from typing import Iterator

from torch.utils.data import Sampler

from .data import PooledSamplesDataset


def _split_count(total: int, first_ratio: float, first_available: bool, second_available: bool) -> tuple[int, int]:
    if not first_available and not second_available:
        return 0, 0
    if not first_available:
        return 0, total
    if not second_available:
        return total, 0
    first = int(round(total * float(first_ratio)))
    first = min(max(first, 1), total - 1)
    return first, total - first


class _Cycler:
    def __init__(self, indices: list[int], seed: int):
        self.indices = list(indices)
        self.seed = seed
        self.cycle = 0
        self.position = 0
        self.order: list[int] = []
        self._reshuffle()

    def _reshuffle(self) -> None:
        self.order = list(self.indices)
        random.Random(self.seed + self.cycle * 1_000_003).shuffle(self.order)
        self.cycle += 1
        self.position = 0

    def take(self, count: int) -> list[int]:
        if count and not self.indices:
            raise RuntimeError("Cannot sample from an empty task-aware pool")
        out = []
        while len(out) < count:
            if self.position >= len(self.order):
                self._reshuffle()
            amount = min(count - len(out), len(self.order) - self.position)
            out.extend(self.order[self.position : self.position + amount])
            self.position += amount
        return out


class TaskAwareBatchSampler(Sampler[list[int]]):
    """Balanced effective batches for indexing/current/replay task mixtures."""

    def __init__(
        self,
        dataset: PooledSamplesDataset,
        *,
        effective_batch_size: int,
        indexing_to_retrieval_ratio: float,
        current_to_old_indexing_ratio: float,
        current_to_replay_retrieval_ratio: float,
        seed: int,
        steps_per_epoch: int = 0,
    ):
        if effective_batch_size < 2:
            raise ValueError("effective_batch_size must be at least 2")
        self.dataset = dataset
        self.batch_size = int(effective_batch_size)
        self.seed = int(seed)
        self.epoch = 0

        indexing = int(round(self.batch_size * indexing_to_retrieval_ratio / (1.0 + indexing_to_retrieval_ratio)))
        indexing = min(max(indexing, 1), self.batch_size - 1)
        retrieval = self.batch_size - indexing
        self.counts: dict[str, int] = {}
        self.counts["index_current"], self.counts["index_old"] = _split_count(
            indexing,
            current_to_old_indexing_ratio,
            bool(dataset.pools["index_current"]),
            bool(dataset.pools["index_old"]),
        )
        self.counts["retrieval_current"], self.counts["retrieval_replay"] = _split_count(
            retrieval,
            current_to_replay_retrieval_ratio,
            bool(dataset.pools["retrieval_current"]),
            bool(dataset.pools["retrieval_replay"]),
        )
        if sum(self.counts.values()) != self.batch_size:
            raise AssertionError(f"Invalid batch allocation: {self.counts}")

        if steps_per_epoch > 0:
            self.steps = int(steps_per_epoch)
        else:
            current_per_batch = self.counts["retrieval_current"]
            if current_per_batch <= 0:
                raise ValueError("Each effective batch must include current retrieval samples")
            self.steps = math.ceil(len(dataset.pools["retrieval_current"]) / current_per_batch)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.steps

    def __iter__(self) -> Iterator[list[int]]:
        cyclers = {
            pool: _Cycler(
                self.dataset.global_indices(pool),
                self.seed + self.epoch * 10_000_019 + offset * 100_003,
            )
            for offset, pool in enumerate(self.dataset.POOL_ORDER)
            if self.counts[pool] > 0
        }
        batch_rng = random.Random(self.seed + self.epoch * 97_409)
        for _ in range(self.steps):
            batch: list[int] = []
            for pool in self.dataset.POOL_ORDER:
                if self.counts[pool]:
                    batch.extend(cyclers[pool].take(self.counts[pool]))
            batch_rng.shuffle(batch)
            yield batch

    def planned_epoch_counts(self) -> dict[str, int | float]:
        counts = {pool: self.counts[pool] * self.steps for pool in self.dataset.POOL_ORDER}
        counts["total"] = self.batch_size * self.steps
        counts["indexing_fraction"] = (
            counts["index_current"] + counts["index_old"]
        ) / max(int(counts["total"]), 1)
        counts["replay_retrieval_fraction"] = counts["retrieval_replay"] / max(
            counts["retrieval_current"] + counts["retrieval_replay"], 1
        )
        return counts
