"""grpo_l1a 配置接线测试：yaml snr_filter 三键 → reward func（离线，无 torch）。

build_trainer 需 GPU 依赖无法离线实例化；reward_func_from_config 提为纯逻辑后，
「yaml 开关 → trainer reward_funcs」这条链在此获得测试锚定（曾零锚定、静默失效无信号）。
"""

import sys
import types
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parents[1] / "train"))

import pytest
from grpo_l1a import (  # noqa: E402
    LocalMetricsCallback,
    apply_cli_overrides,
    build_trainer,
    load_config,
    prepare_training_run,
    reward_func_from_config,
    training_args_from_config,
    training_rows_from_manifest,
    update_training_run,
    validate_training_config,
)

from agentrl.envs.tool_env import COUNTDOWN_INSTRUCTION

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
    assert "max_model_length" not in args
    assert args["generation_batch_size"] == 32
    assert args["num_generations"] == 8
    assert args["max_tool_calling_iterations"] == 32
    assert args["max_completion_length"] == 4096
    assert args["use_vllm"] is False
    assert args["model_init_kwargs"]["revision"] == cfg["model_revision"]
    assert training_args_from_config(cfg, smoke=True)["max_steps"] == 20
    assert training_args_from_config(cfg, smoke=True)["save_steps"] == 10
    countdown = training_args_from_config(
        load_config(CONFIGS / "countdown_grpo.yaml"), smoke=False
    )
    assert countdown["max_completion_length"] == 1024


def test_training_config_preflight_requires_four_groups_for_snr():
    cfg = load_config(CONFIGS / "countdown_grpo.yaml")
    cfg.update(snr_filter="snr", generation_batch_size=16, num_generations=8)
    with pytest.raises(ValueError, match="固定 num_generations=8"):
        validate_training_config(cfg)
    cfg["generation_batch_size"] = 32
    validate_training_config(cfg)


def test_training_config_rejects_legacy_reward_mode():
    cfg = load_config(CONFIGS / "countdown_grpo.yaml")
    cfg["reward_mode"] = "mixed"
    with pytest.raises(ValueError, match="已移除"):
        validate_training_config(cfg)


def test_training_config_rejects_model_or_revision_drift():
    cfg = load_config(CONFIGS / "countdown_grpo.yaml")
    with pytest.raises(ValueError, match="固定 model_name"):
        validate_training_config(dict(cfg, model_name="another/model"))
    with pytest.raises(ValueError, match="固定 model/tokenizer revision"):
        validate_training_config(
            dict(cfg, model_revision="floating", tokenizer_revision="floating")
        )


def test_training_config_rejects_completion_budget_too_short_for_agent_horizon():
    sokoban = load_config(CONFIGS / "sokoban_grpo.yaml")
    with pytest.raises(ValueError, match="最深固定任务"):
        validate_training_config(dict(sokoban, max_completion_length=32))
    countdown = load_config(CONFIGS / "countdown_grpo.yaml")
    with pytest.raises(ValueError, match="最深固定任务"):
        validate_training_config(dict(countdown, max_completion_length=512))


def test_training_rows_only_read_requested_manifest_split():
    manifest = Path(__file__).parents[1] / "data/tasks/v1/countdown.jsonl"
    rows = training_rows_from_manifest(manifest, split="train", expected_env="countdown")
    assert len(rows) == 3_000
    assert all(row["split"] == "train" for row in rows)
    assert all(
        row["prompt"] == [
            {
                "role": "system",
                "content": COUNTDOWN_INSTRUCTION,
            },
            {"role": "user", "content": ""},
        ]
        for row in rows
    )
    assert {len(row["numbers"]) for row in rows} == {4, 5, 6}


def test_training_rows_reject_manifest_for_wrong_environment():
    manifest = Path(__file__).parents[1] / "data/tasks/v1/countdown.jsonl"
    with pytest.raises(ValueError, match="manifest 与训练 env 不匹配"):
        training_rows_from_manifest(manifest, split="train", expected_env="sokoban")


def test_cli_overrides_seed_run_id_and_resume_without_mutating_input(tmp_path):
    cfg = load_config(CONFIGS / "sokoban_grpo.yaml")
    updated = apply_cli_overrides(
        cfg, seed=2, run_id="sokoban-outcome-s2", resume_from_checkpoint=tmp_path
    )
    assert cfg["seed"] == 0
    assert updated["seed"] == 2
    assert updated["run_id"] == "sokoban-outcome-s2"
    assert updated["resume_from_checkpoint"] == str(tmp_path)


def test_trainer_constructor_contract_without_model_download(monkeypatch):
    captured = {}

    class FakeDataset:
        @classmethod
        def from_list(cls, rows):
            captured["rows"] = rows
            return rows

    class FakeConfig:
        def __init__(self, **kwargs):
            assert "max_prompt_length" not in kwargs
            assert "max_model_length" not in kwargs
            captured["args"] = kwargs

    class FakeTrainer:
        def __init__(self, **kwargs):
            captured["trainer"] = kwargs
            self.callbacks = []

        def add_callback(self, callback):
            self.callbacks.append(callback)

    class FakeTrainerCallback:
        def on_train_begin(self, *args, **kwargs):
            del args, kwargs

    class FakeTokenizer:
        pad_token_id = None
        eos_token_id = 7

    class FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, model_name, revision):
            captured["tokenizer_load"] = (model_name, revision)
            return FakeTokenizer()

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(Dataset=FakeDataset))
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(LoraConfig=lambda **kw: kw))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoTokenizer=FakeAutoTokenizer,
            TrainerCallback=FakeTrainerCallback,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "trl",
        types.SimpleNamespace(GRPOConfig=FakeConfig, GRPOTrainer=FakeTrainer),
    )
    cfg = load_config(CONFIGS / "sokoban_grpo.yaml")
    trainer = build_trainer(cfg, smoke=True)
    assert captured["trainer"]["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert captured["trainer"]["processing_class"].pad_token_id == 7
    assert captured["tokenizer_load"] == (
        cfg["model_name"],
        cfg["tokenizer_revision"],
    )
    assert len(captured["rows"]) == 3_000
    assert captured["args"]["max_steps"] == 20
    assert len(trainer.callbacks) == 1
    assert trainer.callbacks[0].on_train_begin(None, None, None) is None


def test_training_run_manifest_is_immutable_and_resume_is_manifest_bound(tmp_path):
    cfg = load_config(CONFIGS / "sokoban_grpo.yaml")
    task_copy = tmp_path / "tasks.jsonl"
    task_copy.write_text(
        Path(cfg["task_manifest"]).read_text(encoding="utf-8"), encoding="utf-8"
    )
    cfg["task_manifest"] = str(task_copy)
    cfg["output_dir"] = str(tmp_path / "run")
    manifest_path = prepare_training_run(cfg, smoke=True)
    assert manifest_path.is_file()
    manifest_payload = manifest_path.read_text(encoding="utf-8")
    assert '"status": "running"' in manifest_payload
    assert '"dependency_lock_sha256"' in manifest_payload
    with pytest.raises(ValueError, match="不可覆盖"):
        prepare_training_run(cfg, smoke=True)

    checkpoint = tmp_path / "run" / "checkpoint-20"
    checkpoint.mkdir()
    resumed = dict(cfg, resume_from_checkpoint=str(checkpoint))
    assert prepare_training_run(resumed, smoke=True) == manifest_path
    update_training_run(manifest_path, "complete", {"checkpoint": str(checkpoint)})
    assert '"status": "complete"' in manifest_path.read_text(encoding="utf-8")

    task_copy.write_text(task_copy.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="task manifest 内容"):
        prepare_training_run(resumed, smoke=True)

    outside = tmp_path / "other-checkpoint"
    outside.mkdir()
    with pytest.raises(ValueError, match="同一 run"):
        prepare_training_run(dict(cfg, resume_from_checkpoint=str(outside)), smoke=True)


def test_local_metrics_callback_persists_snr_diagnostics_incrementally(tmp_path):
    reward = SimpleNamespace(
        last_stats={
            "n_groups": 4,
            "n_kept": 3,
            "n_dropped": 1,
            "batch_snr": 2.5,
            "zero_variance_groups": 1,
            "advantage_std": 0.4,
        }
    )
    state = SimpleNamespace(log_history=[{"step": 5, "loss": 0.1}])
    callback = LocalMetricsCallback(reward, tmp_path / "metrics.csv")
    callback.on_log(None, state, "control", logs={"step": 5, "loss": 0.1})
    text = (tmp_path / "metrics.csv").read_text(encoding="utf-8")
    assert "snr/n_kept" in text and ",3," in text
    assert (tmp_path / "metrics.jsonl").is_file()
