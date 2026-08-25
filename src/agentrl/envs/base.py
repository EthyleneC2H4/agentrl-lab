"""最小环境协议 —— 与 Gymnasium 接口同构，但不引入重依赖。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class StepResult:
    obs: str
    reward: float
    done: bool
    info: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Env(Protocol):
    """reset()/step() 协议；观测为字符串（面向 LLM agent 的文本接口）。"""

    name: str

    def reset(self, seed: int | None = None) -> str: ...

    def step(self, action: str) -> StepResult: ...
