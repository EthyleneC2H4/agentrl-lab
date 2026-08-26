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
    completions = ["ACTION: R", "I will move right", "ACTION：D"]
    scores = format_action_reward(completions)
    assert scores == [1.0, 0.0, 1.0]


def test_countdown_reward_mode_turn_vs_outcome():
    # 全程非法：outcome=0；turn 比例=0
    bad = CountdownTRLAdapter([8, 4, 2], target=16, reward_mode="turn")
    bad.reset()
    bad.combine(0, "+", 0)  # i==j 非法 → 终局
    assert bad._outcome_reward() == 0.0

    # 两步全合法未解出：outcome 分量 0，turn 比例 1.0
    mixed = CountdownTRLAdapter([8, 4, 2], target=16, reward_mode="mixed", lam=0.5)
    mixed.reset()
    mixed.combine(1, "-", 2)   # 4-2=2 合法 → 剩 [2,8]（结果前置）
    mixed.combine(1, "//", 0)  # 8//2=4 ≠ 16 合法但终局
    assert mixed._total_moves == 2 and mixed._legal_moves == 2
    assert mixed._outcome_reward() == 0.5 * 1.0


def test_countdown_sampled_tasks_are_solvable():
    adapter = CountdownTRLAdapter(seed=42, sample_tasks=True)
    for _ in range(30):
        prompt = adapter.reset()
        assert "TARGET" in prompt
        nums = list(adapter.env.initial_numbers)
        target = adapter.env.target
        assert _solvable(tuple(nums), target), f"{nums}->{target} 无解"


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
