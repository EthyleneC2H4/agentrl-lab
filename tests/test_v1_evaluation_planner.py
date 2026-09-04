import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "train"))

import pytest
from run_v1_evaluation import plan_evaluations, validate_evaluation_matrix  # noqa: E402


def _training_manifests(tmp_path: Path, seeds=(0, 1, 2)) -> list[Path]:
    manifests = []
    for seed in seeds:
        run = tmp_path / f"train-s{seed}"
        checkpoint = run / "final-checkpoint"
        checkpoint.mkdir(parents=True)
        manifest = run / "run_manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "status": "complete",
                    "smoke": False,
                    "final_checkpoint": str(checkpoint),
                    "task_manifest_sha256": "task-hash",
                    "tokenizer_hash": "tokenizer-hash",
                    "config": {
                        "run_id": f"countdown_outcome_snr_off_s{seed}",
                        "env": "countdown",
                        "reward_mode": "outcome",
                        "snr_filter": "off",
                        "seed": seed,
                        "model_revision": "model-rev",
                        "tokenizer_revision": "tokenizer-rev",
                        "max_steps": 1500,
                    },
                }
            ),
            encoding="utf-8",
        )
        manifests.append(manifest)
    return manifests


def test_planner_expands_each_explicit_checkpoint_across_both_environments(tmp_path):
    plans = plan_evaluations(
        _training_manifests(tmp_path),
        sokoban_tasks=Path("data/tasks/v1/sokoban.jsonl"),
        countdown_tasks=Path("data/tasks/v1/countdown.jsonl"),
        output_root=tmp_path / "eval",
    )
    validate_evaluation_matrix(plans)
    assert len(plans) == 6
    assert {config.env for _name, config in plans} == {"sokoban", "countdown"}
    assert {config.train_seed for _name, config in plans} == {0, 1, 2}
    expected_arms = ("off", "structured", "naive_truncate", "head_only", "oracle")
    assert all(config.arms == expected_arms for _name, config in plans)


def test_planner_can_evaluate_reward_candidates_on_validation_only(tmp_path):
    plans = plan_evaluations(
        _training_manifests(tmp_path),
        sokoban_tasks=Path("data/tasks/v1/sokoban.jsonl"),
        countdown_tasks=Path("data/tasks/v1/countdown.jsonl"),
        output_root=tmp_path / "validation",
        environments=("countdown",),
        split="validation",
        arms=("structured",),
    )
    validate_evaluation_matrix(plans)
    assert len(plans) == 3
    assert all(config.split == "validation" for _name, config in plans)
    assert all(config.arms == ("structured",) for _name, config in plans)


def test_planner_rejects_incomplete_or_non_three_seed_conditions(tmp_path):
    manifests = _training_manifests(tmp_path, seeds=(0, 1))
    plans = plan_evaluations(
        manifests,
        Path("data/tasks/v1/sokoban.jsonl"),
        Path("data/tasks/v1/countdown.jsonl"),
        tmp_path / "eval",
    )
    with pytest.raises(ValueError, match="seed 0/1/2"):
        validate_evaluation_matrix(plans)
    payload = json.loads(manifests[0].read_text(encoding="utf-8"))
    payload["status"] = "failed"
    manifests[0].write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="complete"):
        plan_evaluations(
            manifests,
            Path("data/tasks/v1/sokoban.jsonl"),
            Path("data/tasks/v1/countdown.jsonl"),
            tmp_path / "eval2",
        )


def test_planner_rejects_smoke_manifest_even_if_marked_complete(tmp_path):
    manifests = _training_manifests(tmp_path)
    payload = json.loads(manifests[0].read_text(encoding="utf-8"))
    payload["smoke"] = True
    manifests[0].write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="拒绝 smoke"):
        plan_evaluations(
            manifests,
            Path("data/tasks/v1/sokoban.jsonl"),
            Path("data/tasks/v1/countdown.jsonl"),
            tmp_path / "eval",
        )


def test_matrix_rejects_duplicate_seed_within_condition(tmp_path):
    manifests = _training_manifests(tmp_path)
    duplicate_dir = tmp_path / "duplicate-s0"
    checkpoint = duplicate_dir / "final-checkpoint"
    checkpoint.mkdir(parents=True)
    payload = json.loads(manifests[0].read_text(encoding="utf-8"))
    payload["final_checkpoint"] = str(checkpoint)
    payload["config"]["run_id"] = "duplicate-s0"
    duplicate = duplicate_dir / "run_manifest.json"
    duplicate.write_text(json.dumps(payload), encoding="utf-8")
    plans = plan_evaluations(
        [*manifests, duplicate],
        Path("data/tasks/v1/sokoban.jsonl"),
        Path("data/tasks/v1/countdown.jsonl"),
        tmp_path / "eval",
    )
    with pytest.raises(ValueError, match="恰好一次"):
        validate_evaluation_matrix(plans)
