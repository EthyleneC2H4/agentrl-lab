"""训练稳定性诊断：策略熵估计、组内 reward 方差曲线、Echo Trap 检测。"""

from __future__ import annotations

import math
from collections import Counter
from statistics import fmean, pvariance

from ..rollout.schema import Trajectory


def entropy_from_counts(counts: list[int]) -> float:
    """由动作计数估计香农熵（nat）。均匀分布最高，塌缩到单一动作为 0。"""
    total = sum(counts)
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            h -= p * math.log(p)
    return h


def policy_entropy(trajectories: list[Trajectory]) -> float:
    counts = Counter(a for t in trajectories for a in t.actions())
    return entropy_from_counts(list(counts.values()))


def group_variance_series(groups: list[list[float]]) -> list[float]:
    """每组 reward 方差 —— 持续趋近 0 是优势同质化/熵坍塌的前兆。"""
    return [pvariance(g) for g in groups]


def echo_trap_ratio(trajectories: list[Trajectory], ngram: int = 3) -> float:
    """轨迹内重复 n-gram 覆盖率的均值：单条轨迹陷入模板循环（Echo Trap）的指标。

    定义：对每条轨迹，被「出现 >1 次的 n-gram」覆盖的动作步比例；
    再对所有轨迹取均值。跨轨迹池化会把「rollout 彼此相同」与
    「单条循环」混为一谈——前者由组方差诊断负责。
    """
    if not trajectories:
        return 0.0
    ratios: list[float] = []
    for t in trajectories:
        acts = t.actions()
        total = len(acts)
        if total < ngram or total == 0:
            ratios.append(0.0)
            continue
        windows = [tuple(acts[i : i + ngram]) for i in range(total - ngram + 1)]
        counts: Counter[tuple[str, ...]] = Counter(windows)
        covered_positions: set[int] = set()
        for start, gram in enumerate(windows):
            if counts[gram] > 1:
                covered_positions.update(range(start, start + ngram))
        ratios.append(len(covered_positions) / total)
    return fmean(ratios)


def stability_report(
    trajectories: list[Trajectory], groups: list[list[float]]
) -> dict[str, object]:
    """汇总诊断快照，供 wandb/swanlab 曲线导出前的本地检查。"""
    return {
        "policy_entropy": round(policy_entropy(trajectories), 4),
        "echo_trap_ratio_3gram": round(echo_trap_ratio(trajectories), 4),
        "group_variances": [round(v, 6) for v in group_variance_series(groups)],
        "mean_group_variance": (
            sum(group_variance_series(groups)) / len(groups) if groups else 0.0
        ),
    }
