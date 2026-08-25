import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "train"))

from env_adapter import (  # noqa: E402
    CountdownTRLAdapter,
    SokobanTRLAdapter,
    format_action_reward,
)


def test_sokoban_reset_returns_instruction():
    adapter = SokobanTRLAdapter()
    prompt = adapter.reset()
    assert "warehouse robot" in prompt or "Sokoban" in prompt or "6x6" in prompt


def test_sokoban_move_tool_and_reward():
    from agentrl.envs.sokoban_mini import SOLUTION

    adapter = SokobanTRLAdapter()
    adapter.reset()
    for action in SOLUTION:
        obs = adapter.move(action)
        assert isinstance(obs, str) and len(obs) > 0
    assert adapter.get_reward() == 1.0


def test_sokoban_illegal_action_gets_feedback_not_crash():
    adapter = SokobanTRLAdapter()
    adapter.reset()
    out = adapter.move("Z")  # 非法动作 → 工具返回错误文本，模型可自纠
    assert "Invalid action" in out
    assert adapter.get_reward() == 0.0


def test_sokoban_after_done_moves_ignored():
    from agentrl.envs.sokoban_mini import SOLUTION

    adapter = SokobanTRLAdapter()
    adapter.reset()
    for action in SOLUTION:
        adapter.move(action)
    assert adapter.get_reward() == 1.0
    adapter.move("R")  # 终局后的调用不计分也不崩
    assert adapter.get_reward() == 1.0


def test_countdown_tool_flow():
    adapter = CountdownTRLAdapter([8, 4, 2], target=16)
    adapter.reset()
    adapter.combine(0, "*", 1)   # 8*4=32
    adapter.combine(0, "//", 1)  # 32//2=16 == target
    assert adapter.get_reward() == 1.0


def test_countdown_illegal_ends_with_zero():
    adapter = CountdownTRLAdapter([8, 4, 2], target=16)
    adapter.reset()
    adapter.combine(0, "+", 0)  # i==j 非法 → 终局 0 分
    assert adapter.get_reward() == 0.0


def test_format_reward_trl_signature():
    completions = ["ACTION: R", "I will move right", "ACTION：D"]
    scores = format_action_reward(completions)
    assert scores == [1.0, 0.0, 1.0]
