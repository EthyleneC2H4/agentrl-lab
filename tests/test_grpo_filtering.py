import pytest

from agentrl.training.filtering import (
    filter_by_snr,
    group_keep_mask,
    snr,
    variance_threshold_filter,
)
from agentrl.training.grpo import GRPOConfig, compute_group_advantages, grpo_diagnostics


def test_advantages_zero_mean_unit_var():
    advs = compute_group_advantages([1.0, 0.0, 0.0, 1.0, 0.5])
    mu = sum(advs) / len(advs)
    var = sum((a - mu) ** 2 for a in advs) / len(advs)
    assert abs(mu) < 1e-9
    assert abs(var - 1.0) < 1e-9


def test_identical_group_gives_zero_gradient():
    assert compute_group_advantages([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
    assert compute_group_advantages([0.0]) == [0.0]


def test_empty_and_ordering():
    assert compute_group_advantages([]) == []
    advs = compute_group_advantages([0.0, 2.0])
    assert advs[0] < 0 < advs[1]  # 低奖励负优势、高奖励正优势


def test_diagnostics_counts_zero_groups():
    diag = grpo_diagnostics([[1.0, 1.0], [0.0, 1.0]], GRPOConfig(group_size=2))
    assert diag["num_groups"] == 2
    assert diag["zero_gradient_groups"] == 1
    assert diag["zero_gradient_ratio"] == 0.5


def test_diagnostics_rejects_empty_reward_group():
    """空内组不能进入 max()/方差计算并以原生异常崩溃。"""
    with pytest.raises(ValueError, match="空 reward group"):
        grpo_diagnostics([[]], GRPOConfig(group_size=1))


def test_diagnostics_rejects_group_size_mismatch():
    """配置 G 与实际 group 长度不一致时必须启动即失败。"""
    with pytest.raises(ValueError, match="group_size=3"):
        grpo_diagnostics([[0.0, 1.0]], GRPOConfig(group_size=3))


def test_diagnostics_uses_configured_min_group_variance():
    diag = grpo_diagnostics(
        [[0.0, 0.001], [0.0, 1.0]],
        GRPOConfig(group_size=2, min_group_var=1e-4),
    )
    assert diag["zero_gradient_groups"] == 1


def test_variance_threshold_keeps_discriminative_groups():
    groups = [[1.0, 1.0, 1.0], [0.0, 1.0, 0.0]]
    kept = variance_threshold_filter(groups, min_var=1e-4)
    assert kept == [1]


def test_filters_reject_empty_inner_group():
    """空 batch 合法，但空 inner group 是分组损坏而不是零信号。"""
    with pytest.raises(ValueError, match="空 reward group"):
        variance_threshold_filter([[1.0, 0.0], []])
    with pytest.raises(ValueError, match="空 reward group"):
        snr([[1.0, 0.0], []])


def test_snr_mode_respects_min_var():
    """snr 模式下 min_var 必须透传生效（曾静默忽略、恒用硬编码默认）。"""
    groups = [[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5, 0.5]]
    # 整批 SNR≈0.125 过 0.1 门槛；组3 方差 0 恒滤；组1/2 方差 2/9 随 min_var 分化
    loose, _ = group_keep_mask(groups, mode="snr", min_var=1e-4, min_snr=0.1)
    strict, _ = group_keep_mask(groups, mode="snr", min_var=0.5, min_snr=0.1)
    assert loose == [True, True, False]
    assert strict == [False, False, False]


def test_snr_orders_signal_over_noise():
    high = snr([[0.0] * 5, [1.0] * 5])          # 组间差异大、组内无噪声
    low = snr([[0.0, 1.0] * 5, [1.0, 0.0] * 5])  # 均值相同、组内噪声大
    assert high > low
    assert high > 1e6  # 组内方差为 0 时 SNR 极大


def test_filter_by_snr_can_drop_everything():
    kept, overall = filter_by_snr([[0.0, 1.0] * 3, [1.0, 0.0] * 3], min_snr=1.0)
    assert kept == []  # 无组间信号 → 全部丢弃
    assert 0.0 <= overall < 1.0


def test_filter_by_snr_empty_batch_returns_zero():
    kept, overall = filter_by_snr([], min_snr=0.5)
    assert kept == []
    assert overall == 0.0


# ---- P1-4：组级过滤决策 → 逐组 keep 布尔（训练侧接线的纯逻辑核心） ----

def test_group_keep_mask_off_keeps_all():
    groups = [[1.0, 0.0], [0.5, 0.5], [1.0, 1.0]]  # 含零方差组
    keep, stats = group_keep_mask(groups, mode="off")
    assert keep == [True, True, True]
    assert stats["n_groups"] == 3
    assert stats["n_kept"] == 3


def test_group_keep_mask_variance_mode_drops_zero_var():
    groups = [[1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]
    keep, stats = group_keep_mask(groups, mode="variance", min_var=1e-4)
    assert keep == [False, True, False]
    assert stats["n_kept"] == 1
    assert stats["n_groups"] == 3


def test_group_keep_mask_snr_mode_batch_below_threshold_drops_all():
    # 组间无信号（均值相同）→ 整批 SNR 低 → snr 模式全弃
    groups = [[0.0, 1.0], [1.0, 0.0]]
    keep, _stats = group_keep_mask(groups, mode="snr", min_snr=10.0)
    assert keep == [False, False]


def test_group_keep_mask_snr_mode_high_signal_keeps_discriminative():
    # 前两组判别性强（含噪声、方差达标），第三组零方差 → 仅死组被丢
    groups = [[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5, 0.5]]
    keep, stats = group_keep_mask(groups, mode="snr", min_snr=0.1)
    assert keep == [True, True, False]
    assert stats["batch_snr"] > 0.1
    assert stats["n_kept"] == 2


def test_group_keep_mask_empty_batch():
    for mode in ("off", "variance", "snr"):
        keep, stats = group_keep_mask([], mode=mode)
        assert keep == []
        assert stats == {"n_groups": 0, "n_kept": 0, "batch_snr": 0.0}


def test_group_keep_mask_unknown_mode_raises():
    with pytest.raises(ValueError, match="mode"):
        group_keep_mask([[1.0]], mode="nope")


def test_group_keep_mask_single_group_snr_mode_dropped():
    # 单组批次无从谈组间信号 → snr 模式下整批丢弃（文档化行为）
    keep, stats = group_keep_mask([[1.0, 0.0]], mode="snr", min_snr=1.0)
    assert keep == [False]
    assert stats["batch_snr"] == 0.0
