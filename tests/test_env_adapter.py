import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "train"))

from env_adapter import (  # noqa: E402
    CountdownTRLAdapter,
    SokobanTRLAdapter,
    format_action_reward,
)


def test_sokoban_reset_returns_initial_grid_observation():
    adapter = SokobanTRLAdapter()
    prompt = adapter.reset()
    assert "GRID" in prompt and "POS player=" in prompt


def test_sokoban_move_tool_and_reward():
    from agentrl.envs.sokoban_mini import SOLUTION

    adapter = SokobanTRLAdapter()
    adapter.reset()
    for action in SOLUTION:
        obs = adapter.move(action)
        assert isinstance(obs, str) and len(obs) > 0
    assert adapter._outcome_reward() == 1.0


def test_sokoban_illegal_action_gets_feedback_not_crash():
    adapter = SokobanTRLAdapter()
    adapter.reset()
    out = adapter.move("Z")  # 非法动作 → 工具返回错误文本，模型可自纠
    assert "Invalid action" in out
    assert adapter._outcome_reward() == 0.0


def test_sokoban_after_done_moves_ignored():
    from agentrl.envs.sokoban_mini import SOLUTION

    adapter = SokobanTRLAdapter()
    adapter.reset()
    for action in SOLUTION:
        adapter.move(action)
    assert adapter._outcome_reward() == 1.0
    adapter.move("R")  # 终局后的调用不计分也不崩
    assert adapter._outcome_reward() == 1.0


def test_countdown_tool_flow():
    adapter = CountdownTRLAdapter([8, 4, 2], target=16)
    adapter.reset()
    adapter.combine(0, "*", 1)   # 8*4=32
    adapter.combine(0, "//", 1)  # 32//2=16 == target
    assert adapter._outcome_reward() == 1.0


def test_countdown_illegal_ends_with_zero():
    adapter = CountdownTRLAdapter([8, 4, 2], target=16)
    adapter.reset()
    adapter.combine(0, "+", 0)  # i==j 非法 → 终局 0 分
    assert adapter._outcome_reward() == 0.0


def test_format_reward_trl_signature():
    completions = [
        "ACTION: R",
        "I will move right",
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"function": {"name": "move", "arguments": '{"action":"D"}'}}
                ],
            }
        ],
    ]
    scores = format_action_reward(completions)
    assert scores == [1.0, 0.0, 1.0]


def test_countdown_reward_mode_uses_verified_progress_not_legality():
    shaped = CountdownTRLAdapter(
        [8, 4, 2], target=16, reward_mode="outcome_plus_verified_progress"
    )
    shaped.reset()
    shaped.combine(0, "*", 1)
    assert shaped._outcome_reward() == 0.0
    assert shaped._training_reward() == pytest.approx(0.1)

    wrong = CountdownTRLAdapter(
        [8, 4, 2], target=16, reward_mode="outcome_plus_verified_progress"
    )
    wrong.reset()
    wrong.combine(1, "+", 2)  # [6,8] 已无法得到 16，仅“合法”不应得分
    assert wrong._training_reward() == 0.0

    for legacy in ("turn", "mixed"):
        with pytest.raises(ValueError, match="已移除"):
            CountdownTRLAdapter([8, 4, 2], target=16, reward_mode=legacy)


def test_countdown_reset_receives_manifest_task_fields():
    adapter = CountdownTRLAdapter()
    prompt = adapter.reset(numbers=[1, 2, 3, 4], target=10, task_id="task-1")
    assert "TARGET 10" in prompt and "NUMBERS [1, 2, 3, 4]" in prompt
    assert adapter.task_id == "task-1"


def _solvable(nums: tuple[int, ...], target: int) -> bool:
    """穷举两两组合验证可解性（3 个数字空间极小）。"""
    if len(nums) == 1:
        return nums[0] == target
    n = len(nums)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            rest = [nums[k] for k in range(n) if k not in (i, j)]
            a, b = nums[i], nums[j]
            candidates = [a + b, a - b, a * b]
            if b != 0 and a % b == 0:
                candidates.append(a // b)
            if any(_solvable((v, *rest), target) for v in candidates):
                return True
    return False


def test_sokoban_adapter_wraps_compressed_env():
    from agentrl.envs.compact_env import ObservationCompressionWrapper
    from agentrl.envs.sokoban_mini import SokobanMini

    wrapped = ObservationCompressionWrapper(
        SokobanMini(verbose_obs=True), mode="oracle", budget_tokens=48
    )
    adapter = SokobanTRLAdapter(env=wrapped)
    obs = adapter.move("R")
    assert "You are controlling" not in obs  # 样板被 oracle 压缩
    assert "POS" in obs


def test_trl_adapter_public_tool_surface_is_exact():
    def public_callables(instance):
        return {
            name
            for name, value in inspect.getmembers(instance, callable)
            if not name.startswith("_")
        }

    assert public_callables(SokobanTRLAdapter()) == {"move", "reset"}
    assert public_callables(CountdownTRLAdapter()) == {"combine", "reset"}
