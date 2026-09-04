import json
import subprocess
import sys
from pathlib import Path

import pytest

from agentrl.envs.sokoban_mini import SOLUTION, SokobanMini
from agentrl.envs.tasks import (
    COUNTDOWN_DIFFICULTY,
    SOKOBAN_DIFFICULTY,
    CountdownTask,
    generate_countdown_tasks,
    generate_sokoban_tasks,
    load_task_manifest,
    save_task_manifest,
    solve_countdown,
    solve_sokoban,
    verify_tasks,
    write_task_corpus,
)


def test_countdown_solver_returns_a_valid_shortest_witness():
    witness = solve_countdown((8, 4, 2), 16)
    assert witness is not None and len(witness) == 2
    env = __import__("agentrl.envs.countdown", fromlist=["Countdown"]).Countdown(
        [8, 4, 2], 16
    )
    env.reset()
    result = None
    for action in witness:
        result = env.step(action)
    assert result is not None and result.info["solved"] is True
    assert solve_countdown((1, 1), 3) is None


def test_sokoban_solver_matches_default_reference_depth():
    layout = SokobanMini().layout
    witness = solve_sokoban(layout)
    assert witness is not None
    assert len(witness) == len(SOLUTION) == 6


def test_task_manifest_roundtrip_and_duplicate_guard(tmp_path: Path):
    tasks = [
        CountdownTask(
            task_id="countdown-easy-train-0000",
            numbers=(8, 4, 2, 1),
            target=17,
            difficulty="easy",
            optimal_depth=3,
            split="train",
        )
    ]
    path = tmp_path / "countdown.jsonl"
    digest = save_task_manifest(tasks, path)
    assert len(digest) == 64
    assert load_task_manifest(path) == tasks
    path.write_text(path.read_text(encoding="utf-8") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="重复 task_id"):
        load_task_manifest(path)


@pytest.mark.parametrize("kind", ["countdown", "sokoban"])
def test_generated_tasks_cover_splits_without_overlap(kind: str):
    counts = {"train": 3, "validation": 2, "test": 2}
    if kind == "countdown":
        tasks = generate_countdown_tasks(counts, seed=7)
        bins = COUNTDOWN_DIFFICULTY
        for task in tasks:
            witness = solve_countdown(task.numbers, task.target)
            assert witness is not None and len(witness) == task.optimal_depth
    else:
        tasks = generate_sokoban_tasks(counts, seed=7)
        bins = SOKOBAN_DIFFICULTY
        for task in tasks:
            witness = solve_sokoban(task.layout)
            assert witness is not None and len(witness) == task.optimal_depth
    expected = sum(counts.values()) * len(bins)
    assert len(tasks) == expected
    assert len({task.task_id for task in tasks}) == expected
    assert len({task.normalized_key for task in tasks}) == expected
    for difficulty, (lo, hi) in bins.items():
        selected = [task for task in tasks if task.difficulty == difficulty]
        assert {task.split for task in selected} == set(counts)
        assert all(lo <= task.optimal_depth <= hi for task in selected)
        for split, count in counts.items():
            assert sum(task.split == split for task in selected) == count


def test_manifest_rejects_wrong_schema(tmp_path: Path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"schema_version": 99, "env": "countdown"}) + "\n")
    with pytest.raises(ValueError, match="schema_version"):
        load_task_manifest(path)


def test_sokoban_custom_layout_preserves_environment_protocol():
    tasks = generate_sokoban_tasks({"test": 1}, seed=11)
    task = next(t for t in tasks if t.difficulty == "easy")
    env = SokobanMini(layout=task.layout)
    obs = env.reset()
    assert "GRID" in obs and env.layout == task.layout
    result = None
    for action in solve_sokoban(task.layout) or []:
        result = env.step(action)
    assert result is not None and result.info["solved"] is True


def test_formal_sokoban_task_requires_a_6_by_6_layout():
    with pytest.raises(ValueError, match="6x6"):
        __import__("agentrl.envs.tasks", fromlist=["SokobanTask"]).SokobanTask(
            task_id="bad-grid",
            layout=("#####", "#@$*#", "#####"),
            difficulty="easy",
            optimal_depth=6,
            split="test",
        )


def test_write_task_corpus_records_checksums_and_counts(tmp_path: Path):
    summary = write_task_corpus(
        tmp_path / "v1", {"train": 2, "validation": 1, "test": 1}, seed=9
    )
    assert summary["schema_version"] == 1
    assert summary["generator_seed"] == 9
    for env in ("countdown", "sokoban"):
        path = tmp_path / "v1" / f"{env}.jsonl"
        assert path.exists()
        assert len(load_task_manifest(path)) == 12
        assert len(summary["files"][env]["sha256"]) == 64
        assert summary["files"][env]["tasks"] == 12
    saved = json.loads((tmp_path / "v1" / "manifest.json").read_text(encoding="utf-8"))
    assert saved == summary
    verification = json.loads(
        (tmp_path / "v1" / "verification.json").read_text(encoding="utf-8")
    )
    assert verification["solver_failures"] == 0
    assert verification["depth_mismatches"] == 0
    assert verification["verified_tasks"] == 24


def test_verify_tasks_recomputes_solver_depth_and_split_counts():
    tasks = generate_countdown_tasks({"train": 1, "validation": 1, "test": 1}, seed=4)
    report = verify_tasks(tasks)
    assert report["verified_tasks"] == 9
    assert report["solver_failures"] == 0
    assert report["depth_mismatches"] == 0
    assert report["counts"]["easy"] == {"test": 1, "train": 1, "validation": 1}


def test_generate_manifest_script_runs_offline(tmp_path: Path):
    root = Path(__file__).parents[1]
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/generate_task_manifests.py"),
            "--out",
            str(tmp_path / "corpus"),
            "--train",
            "1",
            "--validation",
            "1",
            "--test",
            "1",
            "--seed",
            "3",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "18 tasks" in result.stdout
    assert (tmp_path / "corpus/manifest.json").exists()

    verify = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/verify_task_manifests.py"),
            "--dir",
            str(tmp_path / "corpus"),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify.returncode == 0, verify.stderr
    report = json.loads(
        (tmp_path / "corpus/verification.json").read_text(encoding="utf-8")
    )
    assert report["count_matches"] == {"countdown": True, "sokoban": True}
