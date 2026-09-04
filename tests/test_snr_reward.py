"""P1-4 训练侧接线测试：单列合成 reward func 的组过滤语义（离线，无 trl）。"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "train"))

from snr_reward import build_snr_reward_func  # noqa: E402


class _FakeEnv:
    """最小环境替身：只暴露 _outcome_reward（与真实 adapter 对齐）。"""

    def __init__(self, outcome: float) -> None:
        self._outcome = outcome

    def _outcome_reward(self) -> float:
        return self._outcome

    def _training_reward(self) -> float:
        return self._outcome


def _call(func, outcomes: list[float], completions: list[str] | None = None):
    comps = completions if completions is not None else ["ACTION: R"] * len(outcomes)
    envs = [_FakeEnv(o) for o in outcomes]
    return func(prompts=None, completions=comps, environments=envs)


def test_off_mode_returns_plain_sum_no_none():
    func = build_snr_reward_func(num_generations=2, mode="off")
    out = _call(func, [1.0, 1.0, 0.0, 0.0])
    assert out == [1.0, 1.0, 0.0, 0.0]
    assert all(v is not None for v in out)
    assert not any(v is None for v in out)


def test_completion_format_does_not_change_training_reward():
    """格式合规只作诊断；相同环境 outcome 必须得到相同训练奖励。"""
    func = build_snr_reward_func(num_generations=2, mode="off")
    outcomes = [1.0, 0.0, 0.5, 0.0]
    completions = ["ACTION: U", "garbage", "", "ACTION: L"]
    out = _call(func, outcomes, completions)
    assert out == outcomes


def test_variance_mode_drops_dead_group_to_none():
    # G=2；scores=[0,0]（全同死组）→ None；[1,0] 有区分 → 保留
    func = build_snr_reward_func(num_generations=2, mode="variance", min_var=1e-4)
    out = _call(func, [0.0, 0.0, 1.0, 0.0])
    assert out[:2] == [None, None]
    assert out[2:] == [1.0, 0.0]


def test_snr_mode_batch_below_threshold_drops_all():
    # 两组均值相同 → 无组间信号 → 整批丢弃
    func = build_snr_reward_func(num_generations=2, mode="snr", min_snr=10.0)
    out = _call(func, [1.0, 0.0, 0.0, 1.0])
    assert out == [None] * 4


def test_kept_groups_preserve_order_and_values():
    func = build_snr_reward_func(num_generations=3, mode="variance", min_var=1e-4)
    outcomes = [1.0, 0.0, 0.0, 0.5, 0.5, 0.5]
    # 组0 scores=[1,0,0] 有方差保留；组1 scores=[0.5,0.5,0.5] 死组
    comps = ["ACTION: A", "x", "ACTION: B", "y", "z", "w"]
    out = _call(func, outcomes, comps)
    assert out[:3] == [1.0, 0.0, 0.0]
    assert out[3:] == [None, None, None]


def test_non_divisible_batch_raises():
    func = build_snr_reward_func(num_generations=8, mode="variance")
    with pytest.raises(ValueError, match="num_generations"):
        _call(func, [1.0, 0.0, 0.0])


def test_missing_environments_raises():
    func = build_snr_reward_func(num_generations=2, mode="off")
    with pytest.raises(ValueError, match="environments"):
        func(prompts=None, completions=["ACTION: R"], environments=None)


def test_last_stats_recorded():
    func = build_snr_reward_func(num_generations=2, mode="variance", min_var=1e-4)
    assert func.last_stats == {
        "n_groups": 0,
        "n_kept": 0,
        "n_dropped": 0,
        "batch_snr": 0.0,
        "zero_variance_groups": 0,
        "advantage_std": 0.0,
        "zero_advantage_fraction": 0.0,
        "structured_call_fraction": 0.0,
    }
    _call(func, [1.0, 1.0, 1.0, 0.0])
    assert func.last_stats["n_groups"] == 2
    assert func.last_stats["n_kept"] == 1
    assert func.last_stats["n_dropped"] == 1
    assert func.last_stats["zero_variance_groups"] == 1
    assert func.last_stats["advantage_std"] > 0.0
    assert func.last_stats["zero_advantage_fraction"] == 0.5
    assert func.last_stats["structured_call_fraction"] == 0.0


def test_invalid_num_generations_rejected_at_build():
    with pytest.raises(ValueError, match="num_generations"):
        build_snr_reward_func(num_generations=0)


def test_yaml_bare_off_boolean_trap_normalized():
    """yaml 1.1 把裸 `off` 解析成 False：曾致训练期「未知 mode: False」。"""
    func = build_snr_reward_func(num_generations=2, mode=False)  # type: ignore[arg-type]
    assert _call(func, [1.0, 0.0]) == [1.0, 0.0]  # 归一化为 off 直通
    with pytest.raises(ValueError, match="无法判断"):
        build_snr_reward_func(num_generations=2, mode=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="未知 snr_filter mode"):
        build_snr_reward_func(num_generations=2, mode="bogus")


def test_empty_batch_returns_empty():
    func = build_snr_reward_func(num_generations=2, mode="snr")
    assert _call(func, []) == []


def test_off_mode_stats_coherent_in_groups():
    """off 模式埋点与过滤模式同构（n_groups/n_kept 均以组为单位）。

    曾写出 n_groups=0 / n_kept=行数 的自相矛盾值——keep-rate 据此计算会除零。
    """
    func = build_snr_reward_func(num_generations=2, mode="off")
    _call(func, [1.0, 1.0, 0.0, 0.5])
    assert func.last_stats["n_groups"] == 2
    assert func.last_stats["n_kept"] == 2
    assert func.last_stats["batch_snr"] > 0.0


def test_min_var_passthrough_non_default():
    """min_var 贯通链：非默认值必须真实生效（曾被硬编码 0.2 顶替）。"""
    # 两组方差均 0.25：min_var=0.3 时全滤（若硬编码 0.2 则组2 会被保留）
    func_strict = build_snr_reward_func(num_generations=2, mode="variance", min_var=0.3)
    assert _call(func_strict, [1.0, 0.0, 1.0, 0.0]) == [None] * 4
    # 反向：极小阈值时同样方差的组全保留
    func_loose = build_snr_reward_func(num_generations=2, mode="variance", min_var=1e-9)
    assert _call(func_loose, [1.0, 0.0, 1.0, 0.0]) == [1.0, 0.0, 1.0, 0.0]


def test_reward_func_emits_filter_metrics_through_trl_hook():
    logged: list[tuple[str, float]] = []
    func = build_snr_reward_func(num_generations=2, mode="variance")
    envs = [_FakeEnv(v) for v in (1.0, 0.0, 0.0, 0.0)]
    func(
        prompts=None,
        completions=[""] * 4,
        environments=envs,
        log_metric=lambda name, value: logged.append((name, value)),
    )
    assert {name for name, _ in logged} == {
        "snr/n_groups",
        "snr/n_kept",
        "snr/n_dropped",
        "snr/batch_snr",
        "snr/zero_variance_groups",
        "snr/advantage_std",
        "snr/zero_advantage_fraction",
        "snr/structured_call_fraction",
    }


def test_structured_tool_call_fraction_is_diagnostic_only():
    func = build_snr_reward_func(num_generations=2, mode="off")
    completions = [
        [
            {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "move", "arguments": {"action": "R"}}}
                ],
            }
        ],
        "ACTION: R",
    ]
    out = _call(func, [1.0, 1.0], completions=completions)
    assert out == [1.0, 1.0]
    assert func.last_stats["structured_call_fraction"] == 0.5
