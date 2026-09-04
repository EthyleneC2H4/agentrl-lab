import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "train"))

from evaluate_checkpoint import load_evaluation_config, main  # noqa: E402

from agentrl.envs.sokoban_mini import SokobanMini
from agentrl.envs.tasks import SokobanTask, save_task_manifest


def _write_config(tmp_path: Path, *, make_checkpoint: bool = True) -> Path:
    checkpoint = tmp_path / "checkpoint"
    if make_checkpoint:
        checkpoint.mkdir()
    manifest = tmp_path / "tasks.jsonl"
    save_task_manifest(
        [
            SokobanTask(
                task_id="one",
                layout=SokobanMini().layout,
                difficulty="easy",
                optimal_depth=6,
                split="test",
            )
        ],
        manifest,
    )
    config_path = tmp_path / "eval.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "env": "sokoban",
                "checkpoint": str(checkpoint),
                "model_revision": "model-rev",
                "tokenizer_revision": "tokenizer-rev",
                "task_manifest": str(manifest),
                "output_dir": str(tmp_path / "output"),
                "train_seed": 0,
                "arms": ["off", "structured"],
                "budget_tokens": 512,
                "max_tool_iterations": 10,
                "require_complete_test_set": False,
            }
        ),
        encoding="utf-8",
    )
    return config_path


def test_eval_config_loads_paths_and_arms(tmp_path):
    config = load_evaluation_config(_write_config(tmp_path))
    assert config.checkpoint == tmp_path / "checkpoint"
    assert config.arms == ("off", "structured")


def test_validate_only_never_loads_model(tmp_path, monkeypatch, capsys):
    path = _write_config(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate_checkpoint.py", "--config", str(path), "--validate-only"],
    )
    assert main() == 0
    assert "未加载模型" in capsys.readouterr().out


def test_validate_only_accepts_future_checkpoint_path(tmp_path, monkeypatch, capsys):
    path = _write_config(tmp_path, make_checkpoint=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate_checkpoint.py", "--config", str(path), "--validate-only"],
    )
    assert main() == 0
    assert "未检查 checkpoint" in capsys.readouterr().out


def test_runtime_validation_requires_local_checkpoint(tmp_path):
    config = load_evaluation_config(_write_config(tmp_path, make_checkpoint=False))
    try:
        config.validate()
    except ValueError as error:
        assert "checkpoint 不存在" in str(error)
    else:
        raise AssertionError("正式运行必须拒绝不存在的 checkpoint")


def test_repository_eval_configs_preserve_off_as_string():
    root = Path(__file__).parents[1]
    for filename in ("eval_sokoban_v1.yaml", "eval_countdown_v1.yaml"):
        config = load_evaluation_config(root / "train" / "configs" / filename)
        assert config.arms[0] == "off"
