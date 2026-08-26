"""envs.base.Env → TRL environment_factory 适配层（Phase B 本地预备）。

TRL 约定（GRPOTrainer environment_factory，transformers>=5.2.0）：
- 环境类公开方法自动注册为模型可调用的工具（需类型注解 + Google 风格 docstring）；
- `reset()` 在每次 rollout 开始时调用，返回字符串则追加到最后一条 user 消息；
- 名为 `get_reward()` 的方法会被自动包装成独立奖励列（多列求和合成）。

P1-4 定案（见 train/README「SNR 过滤接线方案」）：奖励方法命名为
`_outcome_reward`（下划线私有）——既避开 `get_reward` 自动包装产生第二奖励列
（多列并存时组过滤返回 None 无效），又避开公开方法被注册为模型可调用工具。
outcome 由 train/snr_reward.build_snr_reward_func 构造的单列 reward func 读取。

本模块只依赖 agentrl 本体与标准库，可离线单测；trl/torch 仅在训练脚本中延迟导入。
"""

from __future__ import annotations

import random

from agentrl.envs.base import Env
from agentrl.envs.countdown import OPS, Countdown
from agentrl.envs.sokoban_mini import SOLUTION, SokobanMini

SOKOBAN_INSTRUCTION = (
    "You control a warehouse robot on a 6x6 grid. "
    "Push the box ($) onto the target (*) by calling move with one of U/D/L/R."
)

COUNTDOWN_INSTRUCTION = (
    "Combine the numbers with + - * // (integer division) to reach the target. "
    "Call combine(i, op, j) to merge numbers[i] and numbers[j]."
)


class SokobanTRLAdapter:
    """Sokoban-mini 的 TRL 环境适配：move 为工具，_outcome_reward 出 outcome。"""

    def __init__(self, env: Env | None = None) -> None:
        self.env: Env = env if env is not None else SokobanMini(verbose_obs=True)
        self._last_reward = 0.0
        self._done = False

    def reset(self, **kwargs) -> str:
        """rollout 开始：重置环境并返回任务指令（追加到 user 消息）。"""
        del kwargs
        self.env.reset()
        self._last_reward = 0.0
        self._done = False
        return SOKOBAN_INSTRUCTION

    def _outcome_reward(self) -> float:
        """outcome 奖励：解出 +1，其余 0（稀疏口径；下划线=不参与 TRL 自动包装）。"""
        return self._last_reward

    def move(self, action: str) -> str:
        """
        Move the robot one cell in the given direction.

        Args:
            action: Direction to move, one of "U", "D", "L", "R".

        Returns:
            The new grid observation after the move.
        """
        if self._done:
            return "Episode finished. No further moves are counted."
        try:
            result = self.env.step(action)
        except ValueError as e:
            return f"Invalid action. {e}"
        self._last_reward = result.reward
        self._done = result.done or bool(result.info.get("truncated", False))
        return result.obs


class CountdownTRLAdapter:
    """Countdown 的 TRL 环境适配：combine 为工具，_outcome_reward 出 outcome。

    reward_mode（Phase C 消融开关）：
    - outcome ：仅终局解出 +1（稀疏）
    - turn    ：过程信号 = 合法动作比例（可验证过程的 mini 代理）
    - mixed   ：outcome + λ·turn 均值
    """

    def __init__(
        self,
        numbers: list[int] | None = None,
        target: int = 24,
        reward_mode: str = "outcome",
        lam: float = 0.3,
        seed: int = 0,
        sample_tasks: bool = False,
    ) -> None:
        if numbers is None:
            numbers, target = [8, 4, 2], 16
        self.env: Countdown = Countdown(numbers, target)
        self.reward_mode = reward_mode
        self.lam = lam
        self._rng = random.Random(seed)
        self.sample_tasks = sample_tasks  # True 时每次 reset 自采样可解任务
        self._legal_moves = 0
        self._total_moves = 0
        self._last_reward = 0.0
        self._done = False

    def _sample_task(self) -> tuple[list[int], int]:
        """生成可解任务：从「两步可重构」的表达式集合中反推 (数字, 目标)。"""
        a, b, c = (self._rng.randint(1, 9) for _ in range(3))
        options = [a + b + c]
        if a > b:
            options.append((a - b) * c)
        if (a * b) % c == 0:
            options.append(a * b // c)
            if a * b - c > 0:
                options.append(a * b - c)
        return [a, b, c], self._rng.choice(options)

    def reset(self, **kwargs) -> str:
        """rollout 开始：重置环境并返回任务指令。"""
        del kwargs
        if self.sample_tasks:
            numbers, target = self._sample_task()
            self.env = Countdown(numbers, target)
        obs = self.env.reset()
        self._legal_moves = 0
        self._total_moves = 0
        self._last_reward = 0.0
        self._done = False
        return f"{COUNTDOWN_INSTRUCTION}\n{obs}"

    def _outcome_reward(self) -> float:
        """outcome 奖励，按 reward_mode 三档输出（下划线=不参与 TRL 自动包装）。"""
        solved_reward = self._last_reward
        turn_ratio = self._legal_moves / self._total_moves if self._total_moves else 0.0
        if self.reward_mode == "outcome":
            return solved_reward
        if self.reward_mode == "turn":
            return turn_ratio
        return solved_reward + self.lam * turn_ratio

    def combine(self, i: int, op: str, j: int) -> str:
        """
        Combine two remaining numbers with an arithmetic operation.

        Args:
            i: Index of the first number.
            op: One of "+", "-", "*", "//".
            j: Index of the second number.

        Returns:
            The observation listing remaining numbers and the step count.
        """
        if self._done:
            return "Episode finished. No further combines are counted."
        result = self.env.step(f"{i} {op} {j}")
        self._total_moves += 1
        if result.info.get("legal"):
            self._legal_moves += 1
        self._last_reward = result.reward
        self._done = result.done
        note = "" if result.info.get("legal") else "\nILLEGAL move (episode ended)."
        return result.obs + note


def sokoban_reference_actions() -> list[str]:
    """参考解（turn-level reward / 消融对照用）。"""
    return list(SOLUTION)


def countdown_legal_ops() -> tuple[str, ...]:
    """合法算子集合。"""
    return OPS


def format_action_reward(completions, **kwargs) -> list[float]:
    """辅助格式奖励分量：回复含 `ACTION: <token>` 记 1，否则 0。

    P1-4 起不再作为独立奖励列传给 GRPOTrainer（多列并存会使组过滤失效），
    改由 train/snr_reward.build_snr_reward_func 与 outcome 合成为单列。
    """
    import re

    pattern = re.compile(r"ACTION\s*[:：]\s*\S+")
    return [1.0 if pattern.search(str(c)) else 0.0 for c in completions]
