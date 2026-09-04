import json
import re
from pathlib import Path

import pytest

from agentrl.analysis.scan import probe_anchor_floor, run_scan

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
    with pytest.raises(ValueError, match="未知 policy"):
        run_scan("sokoban", ["structured"], 48, 1, [0], policy_kind="mystery")


def test_llm_scan_rejects_any_default_action_fallback(tmp_path: Path):
    class FallbackPolicy:
        n_abandoned = 1

        def __call__(self, obs):
            del obs
            return "R"

    with pytest.raises(ValueError, match="默认动作"):
        run_scan(
            "sokoban",
            ["structured"],
            48,
            1,
            [0],
            policy_kind="llm",
            out_dir=tmp_path,
            llm_factory=lambda _seed: FallbackPolicy(),
        )


def test_scan_preflight_rejects_nonpositive_budget(tmp_path: Path):
    """budget<1 时 _fit_budget 产出全空观测、gate 被空洞满足——必须在参数校验即拦截。"""
    with pytest.raises(ValueError, match="budget"):
        run_scan("sokoban", ["naive_truncate", "head_only"], 0, 1, [0], out_dir=tmp_path)
    with pytest.raises(ValueError, match="budget"):
        run_scan("sokoban", BOUNDED, -3, 1, [0], out_dir=tmp_path)


def test_scan_preflight_rejects_budget_below_anchor_floor(tmp_path: Path):
    """★ P0-3：budget < 锚点下界时必须启动即拦截，而非跑完才由 gate 判违例。"""
    out = tmp_path / "scan"
    with pytest.raises(ValueError) as ei:
        run_scan(
            env_name="sokoban", arms=BOUNDED, budget_tokens=4,
            episodes=1, seeds=[0], policy_kind="scripted", out_dir=out,
        )
    suggested = int(re.search(r"最小可行 budget=(\d+)", str(ei.value)).group(1))
    assert suggested > 4
    assert not (out / "sokoban").exists()  # 早退：未产生任何扫描产物


def test_scan_preflight_countdown_boundary(tmp_path: Path):
    """countdown 同样受检；budget 恰等于下界时放行（例外路径 token 数仍等于预算）。

    臂组合必须含 naive_truncate：structured/oracle 例外路径 token 数恒相同，
    只有截断臂能把预算门钉死在 budget 上，从而在 probe 低估 floor 时暴露违例。
    """
    with pytest.raises(ValueError, match="最小可行"):
        run_scan("countdown", ["structured", "oracle", "naive_truncate"], 3, 1, [7],
                 policy_kind="random", out_dir=tmp_path / "a")
    floor = probe_anchor_floor("countdown", seeds=[7])
    report = run_scan("countdown", ["structured", "oracle", "naive_truncate"],
                      floor, 1, [7],
                      policy_kind="random", out_dir=tmp_path / "b")
    assert report["budget_gate"]["ok"] is True
    assert report["budget_gate"]["max_diff"] == 0.0
    assert report["anchor_floor_probe"] == floor


def test_scan_preflight_skipped_without_anchor_arms(tmp_path: Path):
    """naive/head 永不溢出（off 豁免同理）：无锚点臂时任意小预算合法。"""
    report = run_scan("sokoban", ["naive_truncate", "head_only"], 4, 1, [0],
                      policy_kind="scripted", out_dir=tmp_path / "scan")
    assert report["budget_gate"]["ok"] is True
    assert report["anchor_floor_probe"] is None


def test_llm_instruction_constants_pinned():
    """P1-5 指令调优成果钉死：这些短语是合规率实验的胜出成分，漂移即回归。

    背景（ROADMAP P1-5）：默认指令下免费模型合规率 ~25%，加入「禁止输出
    None/解释/思考过程」+ 示例行后升至 ~67%；两处常量内容不得静默漂移。
    """
    from agentrl.analysis.scan import (
        COUNTDOWN_LLM_INSTRUCTION,
        SOKOBAN_LLM_INSTRUCTION,
    )

    for phrase in ("禁止输出 None", "解释或思考过程", "示例:\nACTION:"):
        assert phrase in SOKOBAN_LLM_INSTRUCTION, phrase
        assert phrase in COUNTDOWN_LLM_INSTRUCTION, phrase
    assert "U/D/L/R" in SOKOBAN_LLM_INSTRUCTION
    assert "+ - * //" in COUNTDOWN_LLM_INSTRUCTION
    assert "TARGET" in COUNTDOWN_LLM_INSTRUCTION


def test_cli_shares_scan_instruction_constants():
    """单一事实源：cli 两处指令必须与 scan 常量为同一对象。"""
    from agentrl import cli
    from agentrl.analysis import scan

    assert cli.SOKOBAN_LLM_INSTRUCTION is scan.SOKOBAN_LLM_INSTRUCTION
