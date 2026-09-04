"""轨迹过滤：方差阈值 与 SNR 自适应（RAGEN 思路 mini 实现）。

动机：多轮 GRPO 的优势同质化——一组 rollout 全对/全错时 advantage 全 0。
SNR（信噪比）= 组间信号强度 / 组内噪声水平；低于阈值的组被丢弃，
避免无效组稀释 batch 并延缓 Echo Trap。
"""

from __future__ import annotations

from statistics import fmean, pvariance


def _validate_groups(group_rewards: list[list[float]]) -> None:
    for index, group in enumerate(group_rewards):
        if not group:
            raise ValueError(f"第 {index} 个为空 reward group")


def variance_threshold_filter(group_rewards: list[list[float]], min_var: float = 1e-4) -> list[int]:
    """保留组内方差 >= min_var 的组（有区分度的组才有梯度）。"""
    _validate_groups(group_rewards)
    return [i for i, g in enumerate(group_rewards) if pvariance(g) >= min_var]


def snr(group_rewards: list[list[float]]) -> float:
    """SNR = between-group 方差 / mean(within-group 方差) + eps 防零除。

    组间差异大（信号强）、组内波动小（噪声低）→ 高 SNR。
    """
    _validate_groups(group_rewards)
    if len(group_rewards) < 2:
        return 0.0
    means = [fmean(g) for g in group_rewards]
    within = [pvariance(g) for g in group_rewards]
    mu_all = fmean(means)
    between = fmean([(m - mu_all) ** 2 for m in means])
    noise = fmean(within) if within else 0.0
    return between / (noise + 1e-9)


def filter_by_snr(
    group_rewards: list[list[float]], min_snr: float = 1.0, min_var: float = 1e-4
) -> tuple[list[int], float]:
    """返回 (保留组的下标, 整批 SNR)；整批 SNR 低于阈值时全部丢弃。

    过门槛的批次再按组内方差 >= min_var 过滤（与 variance 模式同一口径，
    min_var 必须透传，否则调用方的阈值配置会被静默忽略）。
    """
    overall = snr(group_rewards)
    if overall < min_snr:
        return [], overall
    kept = variance_threshold_filter(group_rewards, min_var=min_var)
    return kept, overall


def group_keep_mask(
    group_rewards: list[list[float]],
    mode: str = "off",
    min_var: float = 1e-4,
    min_snr: float = 1.0,
) -> tuple[list[bool], dict[str, float]]:
    """组级过滤决策 → 逐组 keep 布尔 + 埋点统计（P1-4 训练侧接线的纯逻辑核心）。

    - off     ：全保留（消融对照臂）；
    - variance：组内方差 < min_var 的零区分度组丢弃；
    - snr     ：整批 SNR < min_snr 时全弃，否则同 variance 规则（min_var 同样生效）。
                单组批次 SNR 恒为 0 → snr 模式下必被丢弃（文档化行为，
                训练配置应保证每步 ≥2 组，或改用 variance 模式）。
    """
    n_groups = len(group_rewards)

    def _stats(n_kept: int, batch_snr: float) -> dict[str, float]:
        return {"n_groups": n_groups, "n_kept": n_kept, "batch_snr": batch_snr}

    if mode == "off":
        return [True] * n_groups, _stats(n_groups, snr(group_rewards))
    if mode == "snr":
        kept, overall = filter_by_snr(group_rewards, min_snr=min_snr, min_var=min_var)
    elif mode == "variance":
        kept = variance_threshold_filter(group_rewards, min_var=min_var)
        overall = snr(group_rewards)
    else:
        raise ValueError(f"未知 snr_filter mode: {mode}（可选 off|variance|snr）")
    keep_set = set(kept)
    return [i in keep_set for i in range(n_groups)], _stats(len(kept), overall)
