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
COUNTDOWN_ACTION_RE = re.compile(r"(\d+)\s*(//|\+|-|\*)\s*(\d+)")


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


_NUMBERS_RE = re.compile(r"NUMBERS\s*\[([-\d,\s]*)\]")


def countdown_random_policy(seed: int = 0):
    """Countdown 随机策略：解析当前 NUMBERS 行，从合法形态动作中采样。

    动作空间随状态变化，故每步动态生成 "i op j"；索引合法性由环境兜底。
    """
    rng = random.Random(seed)

    def policy(obs: str) -> str:
        match = _NUMBERS_RE.search(obs)
        if not match:
            return "0 + 1"
        nums = [int(x) for x in match.group(1).split(",") if x.strip()]
        if len(nums) < 2:
            return "0 + 1"
        i = rng.randrange(len(nums))
        j = rng.randrange(len(nums))
        while j == i:
            j = rng.randrange(len(nums))
        return f"{i} {rng.choice(['+', '-', '*', '//'])} {j}"

    return policy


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

    legal 非空时校验合法性；None 或空列表表示不设白名单（动态合法集环境）。
    无匹配或非法返回 None。
    """
    match = ACTION_RE.search(text)
    candidate = match.group(1) if match else (text.split()[-1] if text.split() else "")
    if not candidate:
        return None
    if legal and candidate not in legal:
        return None
    return candidate


def parse_countdown_action(text: str) -> str | None:
    """从回复中提取 Countdown 三词动作 "i op j"（多词表达式，单 token 解析器不适用）。"""
    match = COUNTDOWN_ACTION_RE.search(text)
    if not match:
        return None
    return f"{match.group(1)} {match.group(2)} {match.group(3)}"


class LLMPolicy:
    """真实模型策略。非法/失败重试 max_retries 次，超限用 default_action 兜底。

    埋点：`n_abandoned`（重试耗尽次数）、`n_calls`（实际请求次数）、
    `last_prompt` / `last_reply`（冒烟展示）、`last_abandoned`（最近一次调用
    是否以兜底动作收场——worker 据此记录 llm_abandoned_flags，失败聚类
    把兜底步与策略真实输出区分开）。
    parser 可插拔：默认 ACTION: 单 token 提取；Countdown 等多词动作
    传入 parse_countdown_action。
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
        parser: Callable[[str], str | None] | None = None,
    ) -> None:
        self.provider = provider
        self.instruction = instruction
        self.legal_actions = list(legal_actions)
        self.default_action = default_action
        self.max_retries = max_retries
        self.temperature = temperature
        self.seed = seed
        self._parser = parser or (lambda t: parse_action(t, legal=self.legal_actions))
        self.n_calls = 0
        self.n_abandoned = 0
        self.last_prompt = ""
        self.last_reply = ""
        self.last_abandoned = False

    def _messages(self, obs: str) -> list[dict[str, str]]:
        system = (
            f"{self.instruction}\n"
            + (
                f"合法动作: {', '.join(self.legal_actions)}。\n"
                if self.legal_actions
                else ""
            )
            + "只输出一行，格式严格为 `ACTION: <动作>`，不要输出其他内容。"
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": obs},
        ]

    def __call__(self, obs: str) -> str:
        for attempt in range(1 + self.max_retries):
            self.n_calls += 1
            try:
                reply = self.provider.complete(
                    self._messages(obs),
                    temperature=self.temperature,
                    max_tokens=32,
                    seed=None if self.seed is None else (self.seed + attempt),
                )
            except ProviderError:
                continue
            self.last_prompt = obs
            self.last_reply = reply
            action = self._parser(reply)
            if action is not None:
                self.last_abandoned = False
                return action
        self.n_abandoned += 1
        self.last_abandoned = True
        return self.default_action


PolicyFactory = Callable[[], Policy]
