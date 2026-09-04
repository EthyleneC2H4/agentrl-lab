"""grpo_l1a 配置接线测试：yaml snr_filter 三键 → reward func（离线，无 torch）。

build_trainer 需 GPU 依赖无法离线实例化；reward_func_from_config 提为纯逻辑后，
「yaml 开关 → trainer reward_funcs」这条链在此获得测试锚定（曾零锚定、静默失效无信号）。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "train"))

import pytest
from grpo_l1a import (  # noqa: E402
    apply_cli_overrides,
    load_config,
    reward_func_from_config,
    training_args_from_config,
    training_rows_from_manifest,
    validate_training_config,
)

CONFIGS = Path(__file__).parents[1] / "train" / "configs"


class _FakeEnv:
    """最小环境替身：只暴露 _outcome_reward（与真实 adapter 对齐）。"""

    def __init__(self, outcome: float) -> None:
        self._outcome = outcome

    def _outcome_reward(self) -> float:
        return self._outcome

    def _training_reward(self) -> float:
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
    assert out == [1.0] * len(out)  # 格式仅诊断，不再加入训练奖励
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


def test_training_args_use_supported_v110_contract():
    cfg = load_config(CONFIGS / "sokoban_grpo.yaml")
    args = training_args_from_config(cfg, smoke=False)
    assert "max_prompt_length" not in args
    assert args["generation_batch_size"] == 32
    assert args["num_generations"] == 8
    assert args["max_tool_calling_iterations"] == 32
    assert args["use_vllm"] is False
    assert training_args_from_config(cfg, smoke=True)["max_steps"] == 20


def test_training_config_preflight_requires_four_groups_for_snr():
    cfg = load_config(CONFIGS / "countdown_grpo.yaml")
    cfg.update(snr_filter="snr", generation_batch_size=16, num_generations=8)
    with pytest.raises(ValueError, match="至少 4 个 group"):
        validate_training_config(cfg)
    cfg["generation_batch_size"] = 32
    validate_training_config(cfg)


def test_training_config_rejects_legacy_reward_mode():
    cfg = load_config(CONFIGS / "countdown_grpo.yaml")
    cfg["reward_mode"] = "mixed"
    with pytest.raises(ValueError, match="已移除"):
        validate_training_config(cfg)


def test_training_rows_only_read_requested_manifest_split():
    manifest = Path(__file__).parents[1] / "data/tasks/v1/countdown.jsonl"
    rows = training_rows_from_manifest(manifest, split="train")
    assert len(rows) == 3_000
    assert all(row["split"] == "train" for row in rows)
    assert all(row["prompt"][0]["role"] == "user" for row in rows)
    assert {len(row["numbers"]) for row in rows} == {4, 5, 6}


def test_cli_overrides_seed_run_id_and_resume_without_mutating_input(tmp_path):
    cfg = load_config(CONFIGS / "sokoban_grpo.yaml")
    updated = apply_cli_overrides(
        cfg, seed=2, run_id="sokoban-outcome-s2", resume_from_checkpoint=tmp_path
    )
    assert cfg["seed"] == 0
    assert updated["seed"] == 2
    assert updated["run_id"] == "sokoban-outcome-s2"
    assert updated["resume_from_checkpoint"] == str(tmp_path)
