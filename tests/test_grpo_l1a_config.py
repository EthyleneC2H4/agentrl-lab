"""grpo_l1a 配置接线测试：yaml snr_filter 三键 → reward func（离线，无 torch）。

build_trainer 需 GPU 依赖无法离线实例化；reward_func_from_config 提为纯逻辑后，
「yaml 开关 → trainer reward_funcs」这条链在此获得测试锚定（曾零锚定、静默失效无信号）。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "train"))

from grpo_l1a import load_config, reward_func_from_config  # noqa: E402

CONFIGS = Path(__file__).parents[1] / "train" / "configs"


class _FakeEnv:
    """最小环境替身：只暴露 _outcome_reward（与真实 adapter 对齐）。"""

    def __init__(self, outcome: float) -> None:
        self._outcome = outcome

    def _outcome_reward(self) -> float:
        return self._outcome


def test_both_yamls_carry_snr_keys():
    for name in ("sokoban_grpo.yaml", "countdown_grpo.yaml"):
        cfg = load_config(CONFIGS / name)
        assert {"num_generations", "snr_filter", "snr_min_var", "snr_min_snr"} <= set(cfg), name
        assert cfg["snr_filter"] == "off"  # 默认对照臂：不过滤


def test_yaml_default_off_wiring_passthrough():
    cfg = load_config(CONFIGS / "sokoban_grpo.yaml")
    func = reward_func_from_config(cfg)
    out = func(
        prompts=None,
        completions=["ACTION: R"] * int(cfg["num_generations"]),
        environments=[_FakeEnv(1.0)] * int(cfg["num_generations"]),
    )
    assert out == [2.0] * len(out)  # outcome 1.0 + 格式分 1.0
    assert all(v is not None for v in out)


def test_yaml_switch_to_variance_filters_dead_groups():
    """改 yaml 开关即改变行为：死组整组 None；非默认 min_var 真实贯通。"""
    cfg = load_config(CONFIGS / "sokoban_grpo.yaml")
    cfg["snr_filter"] = "variance"
    cfg["num_generations"] = 2
    cfg["snr_min_var"] = 0.3  # 非默认值：组方差 0.25 < 0.3 → 全滤（硬编码 0.2 则会保留）
    func = reward_func_from_config(cfg)
    envs = [_FakeEnv(1.0), _FakeEnv(0.0), _FakeEnv(1.0), _FakeEnv(0.0)]
    out = func(prompts=None, completions=["ACTION: R"] * 4, environments=envs)
    assert out == [None, None, None, None]
