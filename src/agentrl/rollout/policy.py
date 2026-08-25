"""统一 Policy 协议 —— scripted / random / llm 三实现，接口均为 policy(obs)->action。

LLMPolicy：把文本观测交给 OpenAI-compatible provider，按严格格式要求解析动作；
解析失败→重试→超限后回退 default_action 并计入放弃埋点（供诊断）。
所有实现都是可调用对象，可直接传入 worker.collect_trajectory。
"""

from __future__ import annotations

import random
import re
from typing import Callable, Protocol, runtime_checkable

from ..llm.provider import ChatProvider, ProviderError

ACTION_RE = re.compile(r"ACTION\s*[:：]\s*(\S+)")


@runtime_checkable
class Policy(Protocol):
    """策略协议：观测文本进，动作字符串出。"""

    def __call__(self, obs: str) -> str: ...


class RandomPolicy:
    """固定种子随机策略（评测基线）。"""

    def __init__(self, actions: list[str], seed: int = 0) -> None:
        self.actions = list(actions)
        self._rng = random.Random(seed)

    def __call__(self, obs: str) -> str:
        del obs
        return self._rng.choice(self.actions)


class ScriptedPolicy:
    """按固定序列出牌的策略（Sokoban 参考解 demo / 冒烟用）。"""

    def __init__(self, sequence: list[str]) -> None:
        self.sequence = list(sequence)
        self._i = 0

    def __call__(self, obs: str) -> str:
        del obs
        action = self.sequence[min(self._i, len(self.sequence) - 1)]
        self._i += 1
        return action


def scripted_sokoban_policy() -> ScriptedPolicy:
    """Sokoban-mini 内置参考解策略。"""
    return ScriptedPolicy(["R", "R", "D", "L", "D", "R"])


def parse_action(text: str, legal: list[str] | None = None) -> str | None:
    """从 LLM 回复中提取动作：优先 ACTION: 标记，否则取最后一个词。

    legal 给定时校验合法性；无匹配或非法返回 None。
    """
    match = ACTION_RE.search(text)
    candidate = match.group(1) if match else (text.split()[-1] if text.split() else "")
    if not candidate:
        return None
    if legal is not None and candidate not in legal:
        return None
    return candidate


class LLMPolicy:
    """真实模型策略。非法/失败重试 max_retries 次，超限用 default_action 兜底。

    埋点：`n_abandoned`（重试耗尽次数）、`n_calls`（实际请求次数）、
    `last_prompt` / `last_reply`（冒烟展示）。
    """

    def __init__(
        self,
        provider: ChatProvider,
        instruction: str,
        legal_actions: list[str],
        default_action: str,
        max_retries: int = 1,
        temperature: float = 0.7,
        seed: int | None = None,
    ) -> None:
        self.provider = provider
        self.instruction = instruction
        self.legal_actions = list(legal_actions)
        self.default_action = default_action
        self.max_retries = max_retries
        self.temperature = temperature
        self.seed = seed
        self.n_calls = 0
        self.n_abandoned = 0
        self.last_prompt = ""
        self.last_reply = ""

    def _messages(self, obs: str) -> list[dict[str, str]]:
        system = (
            f"{self.instruction}\n"
            f"合法动作: {', '.join(self.legal_actions)}。\n"
            "只输出一行，格式严格为 `ACTION: <动作>`，不要输出其他内容。"
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": obs},
        ]

    def __call__(self, obs: str) -> str:
        for attempt in range(1 + self.max_retries):
            try:
                reply = self.provider.complete(
                    self._messages(obs),
                    temperature=self.temperature,
                    max_tokens=32,
                    seed=None if self.seed is None else (self.seed + attempt),
                )
            except ProviderError:
                continue
            self.n_calls += 1
            self.last_prompt = obs
            self.last_reply = reply
            action = parse_action(reply, legal=self.legal_actions)
            if action is not None:
                return action
        self.n_abandoned += 1
        return self.default_action


PolicyFactory = Callable[[], Policy]
