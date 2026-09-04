import pytest

from agentrl.evaluation.stats import (
    hierarchical_bootstrap_success,
    holm_adjust,
    paired_arm_analysis,
)


def _records():
    rows = []
    outcomes = {
        0: {"t0": (1, 0, 0), "t1": (1, 1, 0), "t2": (0, 0, 0)},
        1: {"t0": (1, 0, 0), "t1": (1, 0, 1), "t2": (1, 1, 0)},
        2: {"t0": (1, 1, 0), "t1": (0, 0, 0), "t2": (1, 0, 0)},
    }
    for train_seed, tasks in outcomes.items():
        for task_id, values in tasks.items():
            for arm, success in zip(("structured", "naive_truncate", "head_only"), values):
                rows.append(
                    {
                        "train_seed": train_seed,
                        "task_id": task_id,
                        "difficulty": "easy",
                        "arm": arm,
                        "success": success,
                    }
                )
    return rows


def test_hierarchical_bootstrap_is_deterministic_and_contains_point_estimate():
    first = hierarchical_bootstrap_success(
        _records(), "structured", n_resamples=500, seed=17
    )
    second = hierarchical_bootstrap_success(
        _records(), "structured", n_resamples=500, seed=17
    )
    assert first == second
    assert first.point == pytest.approx(7 / 9)
    assert first.low <= first.point <= first.high


def test_holm_adjust_is_monotone_in_sorted_p_values():
    adjusted = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == {
        "a": pytest.approx(0.03),
        "c": pytest.approx(0.06),
        "b": pytest.approx(0.06),
    }


def test_paired_arm_analysis_uses_only_matched_task_and_seed_pairs():
    rows = _records() + [
        {
            "train_seed": 9,
            "task_id": "unmatched",
            "difficulty": "easy",
            "arm": "structured",
            "success": 1,
        }
    ]
    report = paired_arm_analysis(rows, n_resamples=500, seed=3)
    assert set(report) == {"structured_vs_naive_truncate", "structured_vs_head_only"}
    assert report["structured_vs_naive_truncate"].pairs == 9
    assert report["structured_vs_naive_truncate"].delta == pytest.approx(4 / 9)
    assert 0 <= report["structured_vs_head_only"].holm_p_value <= 1
