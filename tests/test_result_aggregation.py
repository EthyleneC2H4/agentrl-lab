import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from aggregate_v1_results import (  # noqa: E402
    _validate_complete_test_matrix,
    aggregate_manifests,
)
from plot_curves import load_metric_runs  # noqa: E402


def _write_eval_run(root: Path, seed: int) -> Path:
    run = root / f"eval-s{seed}"
    run.mkdir(parents=True)
    records = []
    for task in ("a", "b"):
        for arm in ("structured", "naive_truncate", "head_only"):
            records.append(
                {
                    "env": "sokoban-mini",
                    "task_id": task,
                    "difficulty": "easy",
                    "train_seed": seed,
                    "condition": "sokoban_outcome",
                    "arm": arm,
                    "success": int(arm == "structured" or (seed == 0 and task == "a")),
                }
            )
    with (run / "records.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    manifest = run / "run_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "status": "complete",
                "config": {
                    "train_seed": seed,
                    "env": "sokoban",
                    "condition": "sokoban_outcome",
                    "split": "test",
                    "arms": ["off", "structured", "naive_truncate", "head_only", "oracle"],
                },
                "task_manifest_sha256": "task-hash",
                "dependency_lock_sha256": "lock-hash",
                "git_sha": "git-sha",
                "tokenizer_hashes": ["tokenizer-hash"],
            }
        ),
        encoding="utf-8",
    )
    return manifest


def test_aggregate_consumes_only_explicit_complete_manifests_and_checks_three_seeds(tmp_path):
    manifests = [_write_eval_run(tmp_path, seed) for seed in (0, 1, 2)]
    summary = aggregate_manifests(
        manifests,
        tmp_path / "release",
        n_resamples=200,
        require_three_seeds=True,
        require_complete_test_matrix=False,
    )
    assert summary["manifest_paths"] == [str(path) for path in manifests]
    assert summary["conditions"]["sokoban_outcome/sokoban-mini/easy"]["seeds"] == [0, 1, 2]
    assert (tmp_path / "release" / "combined_records.csv").is_file()
    assert (tmp_path / "release" / "summary.json").is_file()
    assert (tmp_path / "release" / "success_intervals.csv").is_file()
    assert (tmp_path / "release" / "paired_comparisons.csv").is_file()


def test_aggregate_rejects_missing_seed_and_incomplete_run(tmp_path):
    manifests = [_write_eval_run(tmp_path, seed) for seed in (0, 1)]
    with pytest.raises(ValueError, match="三个完整 seed"):
        aggregate_manifests(
            manifests,
            tmp_path / "out",
            n_resamples=20,
            require_complete_test_matrix=False,
        )
    payload = json.loads(manifests[0].read_text(encoding="utf-8"))
    payload["status"] = "invalid"
    manifests[0].write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="complete"):
        aggregate_manifests(
            manifests,
            tmp_path / "out2",
            n_resamples=20,
            require_three_seeds=False,
            require_complete_test_matrix=False,
        )


def test_release_aggregation_rejects_non_test_or_incomplete_five_arm_matrix(tmp_path):
    manifests = [_write_eval_run(tmp_path, seed) for seed in (0, 1, 2)]
    with pytest.raises(ValueError, match="test split"):
        aggregate_manifests(manifests, tmp_path / "formal", n_resamples=5)


def test_release_aggregation_rejects_manifest_without_tokenizer_provenance(tmp_path):
    manifests = [_write_eval_run(tmp_path, seed) for seed in (0, 1, 2)]
    payload = json.loads(manifests[0].read_text(encoding="utf-8"))
    payload["tokenizer_hashes"] = []
    manifests[0].write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="tokenizer"):
        aggregate_manifests(manifests, tmp_path / "formal", n_resamples=5)


def test_release_matrix_gate_requires_100_strictly_paired_tasks_per_difficulty():
    records = [
        {
            "split": "test",
            "condition": "condition",
            "env": "sokoban-mini",
            "train_seed": seed,
            "difficulty": difficulty,
            "arm": arm,
            "task_id": f"{difficulty}-{task_index:03d}",
        }
        for seed in (0, 1, 2)
        for difficulty in ("easy", "medium", "hard")
        for task_index in range(100)
        for arm in ("off", "structured", "naive_truncate", "head_only", "oracle")
    ]
    _validate_complete_test_matrix(records)
    with pytest.raises(ValueError, match="100 个唯一任务"):
        _validate_complete_test_matrix(records[:-1])


def test_plot_loader_uses_manifest_metric_path_and_rejects_running_run(tmp_path):
    metrics = tmp_path / "metrics.csv"
    metrics.write_text("step,reward\n1,0.1\n2,0.5\n3,\n", encoding="utf-8")
    manifest = tmp_path / "run_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "status": "complete",
                "metrics": str(metrics),
                "config": {"run_id": "sokoban-s0", "seed": 0},
            }
        ),
        encoding="utf-8",
    )
    assert load_metric_runs([manifest]) == [("sokoban-s0", [1, 2], [0.1, 0.5])]
    manifest.write_text(json.dumps({"status": "running"}), encoding="utf-8")
    with pytest.raises(ValueError, match="complete"):
        load_metric_runs([manifest])
