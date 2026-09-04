from agentrl.analysis.budget_check import check_same_budget


def _arms_equal(n_steps: int = 5, tokens: int = 32) -> dict[str, list[int]]:
    return {a: [tokens] * n_steps for a in ("structured", "naive_truncate", "head_only", "oracle")}


def test_equal_budget_passes():
    report = check_same_budget(_arms_equal())
    assert report["ok"] is True
    assert report["max_diff"] == 0.0
    assert len(report["arms_checked"]) == 4


def test_budget_violation_detected():
    arms = _arms_equal()
    arms["head_only"][2] += 7  # 某步超预算
    report = check_same_budget(arms)
    assert report["ok"] is False
    a, b, step, diff = report["violations"][0]
    assert step == 2 and diff == 7.0
    assert report["max_diff"] == 7.0


def test_eps_tolerance():
    arms = _arms_equal()
    arms["structured"][1] += 2
    assert check_same_budget(arms, eps=0.0)["ok"] is False
    assert check_same_budget(arms, eps=2.0)["ok"] is True


def test_off_excluded_even_if_present():
    arms = _arms_equal()
    arms["off"] = [999] * 5  # 原始观测上界参照，不参与校验
    report = check_same_budget(arms)
    assert "off" not in report["arms_checked"]
    assert report["ok"] is True


def test_single_arm_trivially_ok_but_mismatched_lengths_fail():
    assert check_same_budget({"structured": [3, 4]})["ok"] is True
    arms = _arms_equal(n_steps=4)
    arms["oracle"] = [32] * 2
    report = check_same_budget(arms)
    assert report["ok"] is False
    assert report["length_mismatches"] == {"oracle": 2, "structured": 4,
                                            "naive_truncate": 4, "head_only": 4}
