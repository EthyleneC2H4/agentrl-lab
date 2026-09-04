"""多训练种子、配对任务的层次 bootstrap 与多重比较校正。"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean
from typing import Any


@dataclass(frozen=True)
class BootstrapInterval:
    point: float
    low: float
    high: float
    confidence: float = 0.95


@dataclass(frozen=True)
class PairedComparison:
    delta: float
    low: float
    high: float
    pairs: int
    raw_p_value: float
    holm_p_value: float


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = round((len(ordered) - 1) * probability)
    return ordered[index]


def hierarchical_bootstrap_success(
    records: list[dict[str, Any]],
    arm: str,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> BootstrapInterval:
    """先重采样训练 seed，再在 seed 内重采样任务。"""
    if n_resamples < 1:
        raise ValueError("n_resamples 必须 >=1")
    by_seed: dict[int, list[float]] = defaultdict(list)
    for row in records:
        if row.get("arm") == arm:
            by_seed[int(row["train_seed"])].append(float(row["success"]))
    if not by_seed or any(not values for values in by_seed.values()):
        raise ValueError(f"arm={arm!r} 没有可用记录")
    seeds = sorted(by_seed)
    point = fmean(value for values in by_seed.values() for value in values)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_resamples):
        sampled: list[float] = []
        for _seed_slot in seeds:
            selected_seed = rng.choice(seeds)
            values = by_seed[selected_seed]
            sampled.extend(rng.choice(values) for _ in values)
        draws.append(fmean(sampled))
    return BootstrapInterval(point, _quantile(draws, 0.025), _quantile(draws, 0.975))


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Holm step-down family-wise error correction。"""
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    adjusted: dict[str, float] = {}
    running = 0.0
    total = len(ordered)
    for rank, (name, value) in enumerate(ordered):
        running = max(running, min(1.0, (total - rank) * value))
        adjusted[name] = running
    return adjusted


def paired_arm_analysis(
    records: list[dict[str, Any]],
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, PairedComparison]:
    """structured 对 naive/head 的配对差异、层次 CI、置换 p 值与 Holm 校正。"""
    if n_resamples < 1:
        raise ValueError("n_resamples 必须 >=1")
    indexed: dict[tuple[object, ...], dict[str, float]] = defaultdict(dict)
    for row in records:
        key = (
            int(row["train_seed"]),
            row.get("env"),
            str(row["difficulty"]),
            str(row["task_id"]),
        )
        indexed[key][str(row["arm"])] = float(row["success"])

    interim: dict[str, tuple[float, float, float, int, float]] = {}
    raw_p: dict[str, float] = {}
    for comparison_index, control in enumerate(("naive_truncate", "head_only")):
        name = f"structured_vs_{control}"
        by_seed: dict[int, list[float]] = defaultdict(list)
        for key, arms in indexed.items():
            if "structured" in arms and control in arms:
                by_seed[int(key[0])].append(arms["structured"] - arms[control])
        differences = [value for values in by_seed.values() for value in values]
        if not differences:
            continue
        delta = fmean(differences)
        rng = random.Random(seed + comparison_index)
        seeds = sorted(by_seed)
        bootstrap: list[float] = []
        for _ in range(n_resamples):
            sampled: list[float] = []
            for _seed_slot in seeds:
                selected_seed = rng.choice(seeds)
                values = by_seed[selected_seed]
                sampled.extend(rng.choice(values) for _ in values)
            bootstrap.append(fmean(sampled))
        extreme = 0
        for _ in range(n_resamples):
            permuted = [
                value * sign
                for values in by_seed.values()
                for sign in [rng.choice((-1, 1))]
                for value in values
            ]
            if abs(fmean(permuted)) >= abs(delta):
                extreme += 1
        p_value = (extreme + 1) / (n_resamples + 1)
        raw_p[name] = p_value
        interim[name] = (
            delta,
            _quantile(bootstrap, 0.025),
            _quantile(bootstrap, 0.975),
            len(differences),
            p_value,
        )
    adjusted = holm_adjust(raw_p)
    return {
        name: PairedComparison(*values, holm_p_value=adjusted[name])
        for name, values in interim.items()
    }
