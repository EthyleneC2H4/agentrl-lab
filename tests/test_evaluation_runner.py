from pathlib import Path

import pytest

from agentrl.envs.compact_env import BOUNDED_ARMS, SCAN_ARMS
from agentrl.envs.sokoban_mini import SOLUTION, SokobanMini
from agentrl.envs.tasks import SokobanTask, save_task_manifest
from agentrl.evaluation.runner import (
    EvaluationConfig,
    EvaluationRunInvalid,
    EvaluationRunner,
)
from agentrl.llm.local import GenerationUsage
from agentrl.llm.provider import ProviderError
from agentrl.llm.types import AssistantMessage, ToolCall
from agentrl.rollout.schema import load_trajectories


class _SolvingBackend:
    model_revision = "model-rev"
    tokenizer_revision = "tokenizer-rev"

    def __init__(self, arm: str) -> None:
        self.arm = arm
        self.turn = 0
        self.last_usage = GenerationUsage(0, 0, 0)

    def complete_message(self, messages, tools=None, **kwargs):
        del messages, tools, kwargs
        action = SOLUTION[self.turn]
        self.turn += 1
        tensor_tokens = 100 if self.arm == "off" else 512
        self.last_usage = GenerationUsage(90 + self.turn, tensor_tokens, 6)
        return AssistantMessage(
            tool_calls=(
                ToolCall(id=f"{self.arm}-{self.turn}", name="move", arguments={"action": action}),
            )
        )


class _MalformedBackend:
    model_revision = "model-rev"
    tokenizer_revision = "tokenizer-rev"
    last_usage = GenerationUsage(50, 512, 4)

    def complete_message(self, messages, tools=None, **kwargs):
        del messages, tools, kwargs
        return AssistantMessage(content="ACTION: R")


class _BrokenBackend:
    model_revision = "model-rev"
    tokenizer_revision = "tokenizer-rev"

    def complete_message(self, messages, tools=None, **kwargs):
        del messages, tools, kwargs
        raise ProviderError("offline")


def _config(tmp_path: Path, *, arms=SCAN_ARMS) -> EvaluationConfig:
    tmp_path.mkdir(parents=True, exist_ok=True)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    manifest = tmp_path / "tasks.jsonl"
    task = SokobanTask(
        task_id="sokoban-easy-test-0000",
        layout=SokobanMini().layout,
        difficulty="easy",
        optimal_depth=6,
        split="test",
    )
    save_task_manifest([task], manifest)
    return EvaluationConfig(
        env="sokoban",
        checkpoint=checkpoint,
        model_revision="model-rev",
        tokenizer_revision="tokenizer-rev",
        task_manifest=manifest,
        output_dir=tmp_path / "run",
        train_seed=2,
        arms=tuple(arms),
        budget_tokens=512,
        max_tool_iterations=10,
        require_complete_test_set=False,
    )


def test_five_arm_runner_is_paired_rotated_and_writes_auditable_artifacts(tmp_path):
    config = _config(tmp_path)
    result = EvaluationRunner(config, backend_factory=_SolvingBackend).run()
    assert result.manifest["status"] == "complete"
    assert result.manifest["task_manifest_sha256"]
    assert result.manifest["dependency_lock_sha256"]
    assert result.manifest["arm_orders"] == [
        ["naive_truncate", "head_only", "oracle", "off", "structured"]
    ]
    assert len(result.records) == 5
    assert all(record["success"] for record in result.records)
    assert all(
        record["tensor_tokens_min"] == record["tensor_tokens_max"] == 512
        for record in result.records
        if record["arm"] in BOUNDED_ARMS
    )
    assert all("state_fact_survival_rate" in record for record in result.records)
    assert all("compression_rate_vs_off" in record for record in result.records)
    assert (config.output_dir / "run_manifest.json").is_file()
    assert (config.output_dir / "records.csv").is_file()
    assert (config.output_dir / "aggregate.json").is_file()
    trajectories = load_trajectories(config.output_dir / "trajectories.jsonl")
    assert {trajectory.task_id for trajectory in trajectories} == {"sokoban-easy-test-0000"}
    assert {trajectory.metadata["arm"] for trajectory in trajectories} == set(SCAN_ARMS)


def test_format_error_is_model_failure_and_never_gets_default_action(tmp_path):
    config = _config(tmp_path, arms=("structured",))
    result = EvaluationRunner(config, backend_factory=lambda _arm: _MalformedBackend()).run()
    assert len(result.records) == 1
    assert result.records[0]["success"] is False
    assert result.records[0]["steps"] == 0
    assert result.records[0]["terminal_reason"] == "no_tool_call"


def test_repeated_provider_error_invalidates_entire_run(tmp_path):
    config = _config(tmp_path, arms=("structured",))
    with pytest.raises(EvaluationRunInvalid, match="基础设施"):
        EvaluationRunner(config, backend_factory=lambda _arm: _BrokenBackend()).run()
    manifest = (config.output_dir / "run_manifest.json").read_text(encoding="utf-8")
    assert '"status": "invalid"' in manifest
    assert not (config.output_dir / "aggregate.json").exists()


def test_config_rejects_existing_output_and_incomplete_formal_test_set(tmp_path):
    config = _config(tmp_path)
    config.output_dir.mkdir()
    (config.output_dir / "old.txt").write_text("do not overwrite", encoding="utf-8")
    with pytest.raises(ValueError, match="不可覆盖"):
        config.validate()

    fresh = _config(tmp_path / "other")
    fresh.require_complete_test_set = True
    with pytest.raises(ValueError, match="每个难度恰好 100"):
        fresh.load_tasks()


def test_formal_config_requires_all_five_arms(tmp_path):
    config = _config(tmp_path, arms=("structured", "naive_truncate"))
    config.require_complete_test_set = True
    config.condition = "formal"
    with pytest.raises(ValueError, match="五臂"):
        config.validate()


def test_validation_split_can_use_one_frozen_arm_without_opening_test(tmp_path):
    config = _config(tmp_path, arms=("structured",))
    config.split = "validation"
    config.condition = "reward-selection"
    config.validate()
