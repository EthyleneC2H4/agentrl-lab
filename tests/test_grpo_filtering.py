from agentrl.training.filtering import filter_by_snr, snr, variance_threshold_filter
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


def test_variance_threshold_keeps_discriminative_groups():
    groups = [[1.0, 1.0, 1.0], [0.0, 1.0, 0.0]]
    kept = variance_threshold_filter(groups, min_var=1e-4)
    assert kept == [1]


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
