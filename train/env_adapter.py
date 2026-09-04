"""共享工具环境到 TRL ``environment_factory`` 的薄适配层。

训练任务来自外部 manifest dataset；同一 dataset 行会被 GRPO 的 G 个 rollout
重复使用，因此 ``reset(**row)`` 可保证组内初始状态一致。模块本身无 torch/trl 依赖。
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from agentrl.envs.base import Env
from agentrl.envs.compact_env import ObservationCompressionWrapper
from agentrl.envs.countdown import OPS, Countdown
from agentrl.envs.sokoban_mini import SOLUTION, SokobanMini
from agentrl.envs.tool_env import CountdownToolEnvironment, SokobanToolEnvironment


class SokobanTRLAdapter(SokobanToolEnvironment):
    """TRL 环境：dataset prompt 给指令，reset 返回并追加初始网格。"""

    def __init__(
        self,
        env: Env | None = None,
        compress_mode: str = "off",
        budget_tokens: int = 48,
    ) -> None:
        super().__init__(env=env)
        self.compress_mode = "off" if compress_mode is False else str(compress_mode)
        self.budget_tokens = budget_tokens
        self.task_id: str | None = None
        self.difficulty: str | None = None
        self.split: str | None = None

    def reset(
        self,
        layout: Sequence[str] | None = None,
        task_id: str | None = None,
        difficulty: str | None = None,
        split: str | None = None,
        **kwargs,
    ) -> str:
        """从 dataset 行载入关卡并返回初始观测。"""
        seed = kwargs.pop("seed", None)
        if layout is not None:
            raw = SokobanMini(verbose_obs=True, layout=layout)
            self.env = (
                raw
                if self.compress_mode == "off"
                else ObservationCompressionWrapper(
                    raw, mode=self.compress_mode, budget_tokens=self.budget_tokens
                )
            )
        self.task_id = task_id
        self.difficulty = difficulty
        self.split = split
        return super().reset(seed=seed, **kwargs)


class CountdownTRLAdapter(CountdownToolEnvironment):
    """TRL 环境：reset 接收 manifest 的 numbers/target，禁止自行随机采样。"""

    def __init__(
        self,
        numbers: list[int] | tuple[int, ...] | None = None,
        target: int = 16,
        reward_mode: str = "outcome",
        progress_weight: float = 0.2,
    ) -> None:
        super().__init__(
            numbers=numbers or [8, 4, 2],
            target=target,
            reward_mode=reward_mode,
            progress_weight=progress_weight,
        )
        self.task_id: str | None = None
        self.difficulty: str | None = None
        self.split: str | None = None

    def reset(
        self,
        numbers: Sequence[int] | None = None,
        target: int | None = None,
        task_id: str | None = None,
        difficulty: str | None = None,
        split: str | None = None,
        **kwargs,
    ) -> str:
        """从 dataset 行载入任务并返回初始数字状态。"""
        seed = kwargs.pop("seed", None)
        if numbers is not None or target is not None:
            next_numbers = list(numbers) if numbers is not None else self.env.initial_numbers
            next_target = int(target) if target is not None else self.env.target
            self.env = Countdown(next_numbers, next_target)
        self.task_id = task_id
        self.difficulty = difficulty
        self.split = split
        return super().reset(seed=seed, **kwargs)


def sokoban_reference_actions() -> list[str]:
    return list(SOLUTION)


def countdown_legal_ops() -> tuple[str, ...]:
    return OPS


_ACTION_PATTERN = re.compile(r"ACTION\s*[:：]\s*\S+")


def format_action_reward(completions, **kwargs) -> list[float]:
    """格式合规诊断：兼容旧 ACTION 文本与正式 structured tool calls。

    本函数不再传入 ``reward_funcs``，返回值仅供离线合规率与 smoke 使用。
    """
    del kwargs
    return [1.0 if _has_action(completion) else 0.0 for completion in completions]


def _has_action(completion: object) -> bool:
    if isinstance(completion, str):
        return bool(_ACTION_PATTERN.search(completion))
    if isinstance(completion, list):
        return any(_has_action(item) for item in completion)
    if not isinstance(completion, dict):
        return False
    calls = completion.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1:
        return False
    function = calls[0].get("function") if isinstance(calls[0], dict) else None
    if not isinstance(function, dict) or function.get("name") not in {"move", "combine"}:
        return False
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return False
    return isinstance(arguments, dict)
