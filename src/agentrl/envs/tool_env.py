"""训练与正式评测共享的结构化工具环境。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from agentrl.llm.types import ToolSpec

from .base import Env
from .countdown import OPS, Countdown, _apply
from .sokoban_mini import ACTIONS, SokobanMini
from .tasks import solve_countdown

SOKOBAN_INSTRUCTION = (
    "You control a warehouse robot on a 6x6 grid. "
    "Push the box ($) onto the target (*) by calling move with one of U/D/L/R."
)

SOKOBAN_TOOLS = (
    ToolSpec(
        name="move",
        description="Move the robot one cell in the given direction.",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["U", "D", "L", "R"],
                    "description": 'Direction to move, one of "U", "D", "L", "R".',
                }
            },
            "required": ["action"],
        },
        returns={
            "type": "string",
            "description": "The new grid observation after the move.",
        },
    ),
)

COUNTDOWN_INSTRUCTION = (
    "Combine the numbers with + - * // (integer division) to reach the target. "
    "Call combine(i, op, j) to merge numbers[i] and numbers[j]."
)

COUNTDOWN_TOOLS = (
    ToolSpec(
        name="combine",
        description="Combine two remaining numbers with an arithmetic operation.",
        parameters={
            "type": "object",
            "properties": {
                "i": {"type": "integer", "description": "Index of the first number."},
                "op": {
                    "type": "string",
                    "enum": list(OPS),
                    "description": 'One of "+", "-", "*", "//".',
                },
                "j": {"type": "integer", "description": "Index of the second number."},
            },
            "required": ["i", "op", "j"],
        },
        returns={
            "type": "string",
            "description": "The observation listing remaining numbers and the step count.",
        },
    ),
)


class SokobanToolEnvironment:
    """Sokoban 的单工具状态机；被 TRL adapter 与 AgentLoop 共同复用。"""

    name = "sokoban-mini"
    instruction = SOKOBAN_INSTRUCTION
    tool_specs: Sequence[ToolSpec] = SOKOBAN_TOOLS

    def __init__(self, env: Env | None = None) -> None:
        self.env = env if env is not None else SokobanMini(verbose_obs=True)
        self._last_reward = 0.0
        self._done = False
        self._solved = False

    @property
    def done(self) -> bool:
        return self._done

    @property
    def solved(self) -> bool:
        return self._solved

    def reset(self, seed: int | None = None, **kwargs) -> str:
        del kwargs
        obs = self.env.reset(seed=seed)
        self._last_reward = 0.0
        self._done = False
        self._solved = False
        return obs

    def _outcome_reward(self) -> float:
        return self._last_reward

    def _oracle_state(self) -> str:
        return self.env.state_observation()  # type: ignore[attr-defined]

    def move(self, action: Literal["U", "D", "L", "R"]) -> str:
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
        except ValueError as error:
            self._done = True
            return f"Invalid action. {error}"
        self._last_reward = result.reward
        self._solved = bool(result.info.get("solved", False))
        self._done = result.done or bool(result.info.get("truncated", False))
        return result.obs

    def _call_tool(self, name: str, arguments: dict[str, object]) -> str:
        if name != "move" or set(arguments) != {"action"}:
            raise ValueError(f"invalid tool call: {name}")
        action = arguments["action"]
        if not isinstance(action, str) or action not in ACTIONS:
            raise ValueError(f"move.action 必须是 {tuple(ACTIONS)} 之一")
        return self.move(action)


class CountdownToolEnvironment:
    """Countdown 结构化工具环境；训练奖励与稀疏 outcome 分离。"""

    name = "countdown"
    instruction = COUNTDOWN_INSTRUCTION
    tool_specs: Sequence[ToolSpec] = COUNTDOWN_TOOLS
    _REWARD_MODES = ("outcome", "outcome_plus_verified_progress")

    def __init__(
        self,
        numbers: list[int] | tuple[int, ...],
        target: int,
        reward_mode: str = "outcome",
        progress_weight: float = 0.2,
    ) -> None:
        if reward_mode in ("turn", "mixed"):
            raise ValueError(
                f"reward_mode={reward_mode!r} 已移除；请用 outcome 或 "
                "outcome_plus_verified_progress"
            )
        if reward_mode not in self._REWARD_MODES:
            raise ValueError(f"未知 reward_mode: {reward_mode}")
        if not 0.0 <= progress_weight < 1.0:
            raise ValueError("progress_weight 必须位于 [0,1)")
        self.env = Countdown(list(numbers), target)
        self.reward_mode = reward_mode
        self.progress_weight = progress_weight
        self._initial_depth = len(numbers) - 1
        self._max_verified_progress = 0.0
        self._last_reward = 0.0
        self._done = False
        self._solved = False

    @property
    def done(self) -> bool:
        return self._done

    @property
    def solved(self) -> bool:
        return self._solved

    def reset(self, seed: int | None = None, **kwargs) -> str:
        del kwargs
        obs = self.env.reset(seed=seed)
        self._initial_depth = len(self.env.initial_numbers) - 1
        self._max_verified_progress = 0.0
        self._last_reward = 0.0
        self._done = False
        self._solved = False
        return obs

    def _outcome_reward(self) -> float:
        return self._last_reward

    def _oracle_state(self) -> str:
        return self.env.state_observation()

    def _training_reward(self) -> float:
        if self.reward_mode == "outcome":
            return self._last_reward
        return self._last_reward + self.progress_weight * self._max_verified_progress

    def combine(self, i: int, op: Literal["+", "-", "*", "//"], j: int) -> str:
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
        self._last_reward = result.reward
        self._solved = bool(result.info.get("solved", False))
        self._done = result.done
        if self._solved:
            self._max_verified_progress = 1.0
        elif result.info.get("legal") and len(self.env.numbers) >= 2:
            witness = solve_countdown(self.env.numbers, self.env.target)
            if witness is not None and self._initial_depth:
                progress = (self._initial_depth - len(witness)) / self._initial_depth
                self._max_verified_progress = max(self._max_verified_progress, progress)
        note = "" if result.info.get("legal") else "\nILLEGAL move (episode ended)."
        return result.obs + note

    def _call_tool(self, name: str, arguments: dict[str, object]) -> str:
        if name != "combine" or set(arguments) != {"i", "op", "j"}:
            raise ValueError(f"invalid tool call: {name}")
        i, op, j = arguments["i"], arguments["op"], arguments["j"]
        if isinstance(i, bool) or not isinstance(i, int):
            raise ValueError("combine.i 必须是整数")
        if not isinstance(op, str) or op not in OPS:
            raise ValueError("combine.op 非法")
        if isinstance(j, bool) or not isinstance(j, int):
            raise ValueError("combine.j 必须是整数")
        numbers = self.env.numbers
        if i == j or not (0 <= i < len(numbers) and 0 <= j < len(numbers)):
            raise ValueError("combine 索引越界或重复")
        if _apply(numbers[i], op, numbers[j]) is None:
            raise ValueError("combine 运算在当前整数除法规则下非法")
        return self.combine(i, op, j)
