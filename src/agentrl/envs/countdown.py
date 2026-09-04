"""L1b: Countdown 数字游戏 mini 版 —— 长 horizon 规划环境（turn-level 假设检验场）。

状态 = 剩余数字列表。动作 (i, op, j)：用第 i、j 个数字做一次运算，
结果替换第 i 个，删除第 j 个。只剩一个数时：等于目标 → reward +1，否则 0。
除法仅允许整除且分母非零；减法固定为 numbers[i] - numbers[j] 方向，
反向请交换索引。非法动作按 no-op 处理（reward 0，不改变状态）。
"""

from __future__ import annotations

from .base import StepResult

OPS = ("+", "-", "*", "//")
MAX_STEPS = 20


def _apply(a: int, op: str, b: int) -> int | None:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "//":
        if b == 0 or a % b != 0:
            return None
        return a // b
    raise ValueError(f"未知算子 {op!r}")


class Countdown:
    """给定数字与目标，通过若干次四则运算组合出目标值。"""

    def __init__(self, numbers: list[int], target: int) -> None:
        if len(numbers) < 2:
            raise ValueError("至少需要两个数字")
        self.initial_numbers = list(numbers)
        self.target = target
        self.name = "countdown"
        self._numbers: list[int] = []
        self._steps = 0
        self._terminal = False

    def reset(self, seed: int | None = None) -> str:
        del seed
        self._numbers = list(self.initial_numbers)
        self._steps = 0
        self._terminal = False
        return self._render()

    @property
    def numbers(self) -> tuple[int, ...]:
        """当前剩余数字的只读快照，供求解验证与诊断使用。"""
        return tuple(self._numbers)

    def step(self, action: str) -> StepResult:
        if self._terminal:
            raise RuntimeError("episode 已终局；请先调用 reset()")
        # 动作格式: "i op j"，如 "0 * 1"
        parts = action.split()
        legal = False
        if len(parts) == 3 and parts[1] in OPS:
            try:
                i, j = int(parts[0]), int(parts[2])
                if i != j and 0 <= i < len(self._numbers) and 0 <= j < len(self._numbers):
                    val = _apply(self._numbers[i], parts[1], self._numbers[j])
                    if val is not None:
                        remaining = [n for k, n in enumerate(self._numbers) if k not in (i, j)]
                        self._numbers = [val, *remaining]
                        legal = True
            except ValueError:
                pass
        self._steps += 1
        finished = len(self._numbers) == 1 or not legal or self._steps >= MAX_STEPS
        solved = len(self._numbers) == 1 and self._numbers[0] == self.target
        if not legal:
            finished = True  # 非法动作直接终局（reward 0），避免无效长轨迹
        done = finished
        self._terminal = done
        reward = 1.0 if solved else 0.0
        return StepResult(
            obs=self._render(),
            reward=reward,
            done=done,
            info={"solved": solved, "legal": legal, "steps": self._steps},
        )

    def _render(self) -> str:
        return (
            f"TARGET {self.target}\nNUMBERS {self._numbers}\n"
            f"STEP {self._steps}\nACTION_FORMAT 'i op j' with op in {list(OPS)}"
        )

    def state_observation(self) -> str:
        """当前环境状态真值，供 oracle 与事实存活率使用。"""
        return self._render()
