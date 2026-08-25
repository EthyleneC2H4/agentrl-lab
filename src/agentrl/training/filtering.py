"""轨迹过滤：方差阈值 与 SNR 自适应（RAGEN 思路 mini 实现）。

动机：多轮 GRPO 的优势同质化——一组 rollout 全对/全错时 advantage 全 0。
SNR（信噪比）= 组间信号强度 / 组内噪声水平；低于阈值的组被丢弃，
避免无效组稀释 batch 并延缓 Echo Trap。
"""

from __future__ import annotations

from statistics import fmean, pvariance


def variance_threshold_filter(group_rewards: list[list[float]], min_var: float = 1e-4) -> list[int]:
    """保留组内方差 >= min_var 的组（有区分度的组才有梯度）。"""
    return [i for i, g in enumerate(group_rewards) if pvariance(g) >= min_var]


def snr(group_rewards: list[list[float]]) -> float:
    """SNR = between-group 方差 / mean(within-group 方差) + eps 防零除。

    组间差异大（信号强）、组内波动小（噪声低）→ 高 SNR。
    """
    if len(group_rewards) < 2:
        return 0.0
    means = [fmean(g) for g in group_rewards]
    within = [pvariance(g) for g in group_rewards]
    mu_all = fmean(means)
    between = fmean([(m - mu_all) ** 2 for m in means])
    noise = fmean(within) if within else 0.0
    return between / (noise + 1e-9)


def filter_by_snr(
    group_rewards: list[list[float]], min_snr: float = 1.0
) -> tuple[list[int], float]:
    """返回 (保留组的下标, 整批 SNR)；整批 SNR 低于阈值时全部丢弃。"""
    overall = snr(group_rewards)
    if overall < min_snr:
        return [], overall
    kept = variance_threshold_filter(group_rewards)
    return kept, overall
