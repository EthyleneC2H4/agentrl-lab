import json
from pathlib import Path

import pytest

from agentrl.analysis.scan import run_scan

BOUNDED = ["structured", "naive_truncate", "head_only", "oracle"]


def test_scan_sokoban_scripted_all_solved(tmp_path: Path):
    report = run_scan(
        env_name="sokoban", arms=BOUNDED, budget_tokens=48,
        episodes=2, seeds=[0], policy_kind="scripted", out_dir=tmp_path / "scan",
    )
    assert report["env"] == "sokoban"
    assert report["episodes"] == 2
    for arm in BOUNDED:
        assert report["per_arm"][arm]["success_rate"] == 1.0  # 参考解与压缩臂正交
    # 锚点存活率分化：知情臂全保；朴素截断把锚点埋进 token 流 → 大幅损失
    assert report["per_arm"]["structured"]["anchor_survival_rate"] == 1.0
    assert report["per_arm"]["oracle"]["anchor_survival_rate"] == 1.0
    assert report["per_arm"]["naive_truncate"]["anchor_survival_rate"] < 0.5
    assert report["per_arm"]["head_only"]["anchor_survival_rate"] < 0.5
    # ★ 同预算严格相等：精确填充后逐步 token 差为 0
    assert report["budget_gate"]["ok"] is True
    assert report["budget_gate"]["max_diff"] == 0.0


def test_scan_artifacts_written(tmp_path: Path):
    out = tmp_path / "scan"
    run_scan(
        env_name="sokoban", arms=BOUNDED, budget_tokens=48, episodes=1,
        seeds=[0, 1], policy_kind="scripted", out_dir=out,
    )
    base = out / "sokoban"
    assert (base / "report.json").exists()
    for arm in BOUNDED:
        p = base / f"{arm}.jsonl"
        assert p.exists() and len(p.read_text(encoding="utf-8").strip().splitlines()) == 2
    saved = json.loads((base / "report.json").read_text(encoding="utf-8"))
    assert set(saved["per_arm"]) == set(BOUNDED)


def test_scan_countdown_random_runs(tmp_path: Path):
    report = run_scan(
        env_name="countdown", arms=["structured", "oracle"], budget_tokens=32,
        episodes=3, seeds=[7], policy_kind="random", out_dir=tmp_path / "scan",
    )
    assert report["per_arm"]["structured"]["episodes"] == 3
    # countdown 观测很短：紧预算下压缩臂 token 数仍应相等（预算门通过）
    assert report["budget_gate"]["ok"] is True


def test_scan_off_arm_excluded_from_gate(tmp_path: Path):
    report = run_scan(
        env_name="sokoban", arms=[*BOUNDED, "off"], budget_tokens=48, episodes=1,
        seeds=[0], policy_kind="scripted", out_dir=tmp_path / "scan",
    )
    assert "off" not in report["budget_gate"]["arms_checked"]
    assert report["budget_gate"]["ok"] is True


def test_scan_invalid_inputs_raise(tmp_path: Path):
    with pytest.raises(ValueError, match="未知环境"):
        run_scan("mario", ["structured"], 48, 1, [0])
    with pytest.raises(ValueError, match="未知压缩臂"):
        run_scan("sokoban", ["magic"], 48, 1, [0], out_dir=tmp_path)
    with pytest.raises(ValueError, match="llm_factory"):
        run_scan("sokoban", ["structured"], 48, 1, [0], policy_kind="llm", out_dir=tmp_path)
    with pytest.raises(ValueError, match="参考解脚本策略"):
        run_scan("countdown", ["structured"], 48, 1, [0], policy_kind="scripted")
