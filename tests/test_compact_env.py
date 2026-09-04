from agentrl.envs.compact_env import (
    ANCHOR_PREFIXES,
    ObservationCompressionWrapper,
    compress_text,
    count_tokens,
)
from agentrl.envs.sokoban_mini import SokobanMini

TEXT = (
    "STEP 12\n"
    "URL: https://example.com/a/very/long/path/to/resource/page.html\n"
    "The retrieval tool returned   a verbose document with    lots of\n"
    "redundant whitespace and boilerplate text that wastes context.\n"
    "ERROR rate limit exceeded, retry scheduled\n"
    "POS player=(3,3) box=(4,4) target=(4,5)\n"
    "Filler line one with little information content in it here ok.\n"
    "TARGET box must reach (4,5) then call done"
)
ANCHORS = ("URL:", "ERROR", "POS ", "TARGET ")


def test_off_passthrough():
    assert compress_text(TEXT, "off", budget_tokens=10) == TEXT


def test_budget_respected_all_modes():
    for mode in ("structured", "naive_truncate", "head_only"):
        out = compress_text(TEXT, mode, budget_tokens=24)
        assert count_tokens(out) <= 30, f"{mode} 超预算: {count_tokens(out)}"


def test_bounded_arms_exact_budget():
    """★ 同预算不变量：bounded 臂输出 token 数恒等于预算（不足补 [PAD]）。"""
    for budget in (24, 48, 64):
        for mode in ("structured", "naive_truncate", "head_only", "oracle"):
            out = compress_text(TEXT, mode, budget_tokens=budget)
            assert count_tokens(out) == budget, f"{mode}@{budget}: {count_tokens(out)}"


def test_anchor_whitelist_beats_budget_exception():
    # 预算小于锚点行总量时：保锚点、宁可超预算（gate 层会标记不公平）
    out = compress_text(TEXT, "structured", budget_tokens=8)
    assert count_tokens(out) > 8
    for prefix in ANCHORS:
        assert any(ln.startswith(prefix) for ln in out.splitlines())


def test_structured_keeps_anchors_under_tight_budget():
    out = compress_text(TEXT, "structured", budget_tokens=12)
    for prefix in ANCHORS:
        assert any(ln.startswith(prefix) for ln in out.splitlines()), f"锚点 {prefix} 被丢弃"


def test_naive_truncate_drops_middle_keeps_tail():
    out = compress_text(TEXT, "naive_truncate", budget_tokens=20)
    assert "...\n" in out
    # 尾部（最后状态行）必须保留 —— 这是与 head_only 的本质区别
    assert "then call done" in out


def test_head_only_drops_tail():
    out = compress_text(TEXT, "head_only", budget_tokens=20)
    assert "...[truncated]" in out


def test_structured_relativizes_paths_and_collapses_spaces():
    out = compress_text(TEXT, "structured", budget_tokens=100)
    assert "example.com/a/very/long/path/to/resource/page.html" not in out
    assert "~/page.html" in out or "/page.html" not in out
    assert "returned   a" not in out  # 多空格已折叠


def test_wrapper_end_to_end_on_sokoban():
    env = ObservationCompressionWrapper(
        SokobanMini(verbose_obs=True), mode="structured", budget_tokens=48
    )
    obs = env.reset()
    assert count_tokens(obs) <= 60
    result = env.step("R")
    assert "POS" in result.obs
    assert env.total_original_tokens > env.total_compressed_tokens > 0
    assert 0 < env.compression_ratio() < 1


def test_wrapper_invalid_mode_raises():
    import pytest

    with pytest.raises(ValueError):
        ObservationCompressionWrapper(SokobanMini(), mode="magic")


def test_oracle_keeps_only_anchors_and_normalizes():
    out = compress_text(TEXT, "oracle", budget_tokens=16)
    lines = out.splitlines()
    assert all(
        ln.startswith(ANCHOR_PREFIXES) or set(ln.split()) == {"[PAD]"}
        for ln in lines
    )
    for prefix in ANCHORS:
        assert any(ln.startswith(prefix) for ln in lines), f"锚点 {prefix} 被丢弃"
    assert "Filler" not in out and "verbose document" not in out
    assert "returned   a" not in out  # 规范化与 structured 一致


def test_oracle_budget_semantics_match_structured():
    # oracle 只保锚点行 → token 数恒 ≤ structured（同预算下信息上界）
    for budget in (8, 16, 32, 64):
        o = compress_text(TEXT, "oracle", budget_tokens=budget)
        s = compress_text(TEXT, "structured", budget_tokens=budget)
        assert count_tokens(o) <= count_tokens(s), f"budget={budget}"


def test_anchor_token_count_is_exception_threshold():
    from agentrl.envs.compact_env import anchor_token_count

    n = anchor_token_count(TEXT)
    assert n > 0
    # n 即白名单例外阈值：budget < n 时溢出超预算；budget == n 时例外路径恰好 n
    assert count_tokens(compress_text(TEXT, "structured", n - 1)) > n - 1
    assert count_tokens(compress_text(TEXT, "structured", n)) == n


def test_scan_arms_constant_and_wrapper_accepts_oracle():
    from agentrl.envs.compact_env import BOUNDED_ARMS, SCAN_ARMS

    assert set(SCAN_ARMS) == {"off", "structured", "naive_truncate", "head_only", "oracle"}
    assert "off" not in BOUNDED_ARMS
    env = ObservationCompressionWrapper(SokobanMini(verbose_obs=True), mode="oracle")
    obs = env.reset()
    assert "POS" in obs and "GRID" in obs
    assert "You are controlling" not in obs  # 样板文本被知情丢弃
