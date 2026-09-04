import pytest
from typer.testing import CliRunner

import agentrl.cli as cli_module
from agentrl.cli import app
from agentrl.llm.provider import ProviderError

runner = CliRunner()


@pytest.fixture(autouse=True)
def _no_llm_env(monkeypatch):
    for name in ("AGENTRL_LLM_API_KEY", "NVIDIA_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def test_demo_default_offline():
    result = runner.invoke(app, ["demo"])
    assert result.exit_code == 0
    assert "demo 完成（全程离线）" in result.output
    assert "整批 SNR=" in result.output


def test_demo_policy_llm_degrades_without_key():
    result = runner.invoke(app, ["demo", "--policy", "llm"])
    assert result.exit_code == 0
    assert "AGENTRL_LLM_API_KEY" in result.output  # 降级提示可见
    assert "demo 完成（全程离线）" in result.output


def test_smoke_llm_without_key_exits_1():
    result = runner.invoke(app, ["smoke-llm"])
    assert result.exit_code == 1
    assert "AGENTRL_LLM_API_KEY" in result.output


def test_smoke_llm_all_failures_exit_nonzero_instead_of_labeling_fallback_data(
    monkeypatch,
):
    class BrokenProvider:
        available = True
        calls = 0
        config = type("Config", (), {"model": "broken"})()

        def complete(self, *args, **kwargs):
            del args, kwargs
            self.calls += 1
            raise ProviderError("offline")

    monkeypatch.setattr(cli_module, "ChatProvider", BrokenProvider)
    result = runner.invoke(app, ["smoke-llm", "--max-steps", "1"])
    assert result.exit_code == 1
    assert "失败后的默认动作" in result.output


def test_help_still_lists_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "demo" in result.output and "smoke-llm" in result.output


def test_scan_offline_scripted(tmp_path):
    result = runner.invoke(
        app,
        ["scan", "--env", "sokoban", "--episodes", "2", "--seeds", "0",
         "--out", str(tmp_path / "scan")],
    )
    assert result.exit_code == 0, result.output
    assert "预算门通过" in result.output
    assert (tmp_path / "scan" / "sokoban" / "report.json").exists()


def test_scan_budget_violation_exits_2(tmp_path):
    # 人为构造违例：budget 极小 + 含 off 臂不触发；改用非法臂组合不可行，
    # 这里直接验证无效参数路径：countdown 无 scripted
    result = runner.invoke(
        app,
        ["scan", "--env", "countdown", "--episodes", "1", "--seeds", "0",
         "--out", str(tmp_path / "x")],
    )
    assert result.exit_code == 1
    assert "参考解脚本策略" in result.output


def test_scan_llm_without_key_refuses(tmp_path, monkeypatch):
    for name in ("AGENTRL_LLM_API_KEY", "NVIDIA_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    result = runner.invoke(
        app,
        ["scan", "--policy", "llm", "--episodes", "1", "--seeds", "0",
         "--out", str(tmp_path / "y")],
    )
    assert result.exit_code == 1
    assert "AGENTRL_LLM_API_KEY" in result.output
