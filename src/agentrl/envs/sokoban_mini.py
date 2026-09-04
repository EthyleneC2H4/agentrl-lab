"""L1a: Sokoban-mini —— 6x6 固定布局、单箱、确定性、可解的稀疏奖励规划环境。

布局（'#'=墙, ' '=地板, '@'=玩家, '$'=箱子, '*'=目标）：

    ######
    #    #
    #@   #
    #  $ #
    #   *#
    ######

参考解（6 步）：R R D L D R —— 玩家先把箱子下推一格，再右推入目标。
"""

from __future__ import annotations

from collections.abc import Sequence

from .base import StepResult

ACTIONS: dict[str, tuple[int, int]] = {
    "U": (-1, 0),
    "D": (1, 0),
    "L": (0, -1),
    "R": (0, 1),
}
MAX_STEPS = 50

_LAYOUT = (
    "######",
    "#    #",
    "#@   #",
    "#  $ #",
    "#   *#",
    "######",
)

BOILERPLATE = (
    "You are controlling a warehouse robot. Valid actions: U, D, L, R. "
    "Push the box ($) onto the target (*). Walls (#) block movement. "
    "Moving into the box pushes it one cell; you cannot pull. "
)


class SokobanMini:
    """单箱推箱子。outcome 奖励：箱子入目标 +1，其余步 0；步数超限截断。"""

    def __init__(
        self, verbose_obs: bool = False, layout: Sequence[str] | None = None
    ) -> None:
        self.verbose_obs = verbose_obs
        self.layout = tuple(layout) if layout is not None else _LAYOUT
        if not self.layout or len({len(row) for row in self.layout}) != 1:
            raise ValueError("Sokoban layout 必须是非空等宽网格")
        self._walls: set[tuple[int, int]] = set()
        self._player = (0, 0)
        self._box = (0, 0)
        self._target = (0, 0)
        self._steps = 0
        self._terminal = False
        self.name = "sokoban-mini"
        self._parse()

    def _parse(self) -> None:
        players = boxes = targets = 0
        for y, row in enumerate(self.layout):
            for x, ch in enumerate(row):
                pos = (y, x)
                if ch == "#":
                    self._walls.add(pos)
                elif ch == "@":
                    self._player = pos
                    players += 1
                elif ch == "$":
                    self._box = pos
                    boxes += 1
                elif ch == "*":
                    self._target = pos
                    targets += 1
                elif ch != " ":
                    raise ValueError(f"Sokoban layout 含未知字符 {ch!r}")
        if (players, boxes, targets) != (1, 1, 1):
            raise ValueError("Sokoban layout 必须恰含一个 @、$、*")
        self._initial = (self._player, self._box)

    def reset(self, seed: int | None = None) -> str:
        del seed  # 确定性环境：种子仅为接口兼容保留
        self._player, self._box = self._initial
        self._steps = 0
        self._terminal = False
        return self._render()

    def _blocked(self, pos: tuple[int, int]) -> bool:
        return pos in self._walls

    def step(self, action: str) -> StepResult:
        if self._terminal:
            raise RuntimeError("episode 已终局；请先调用 reset()")
        if action not in ACTIONS:
            raise ValueError(f"非法动作: {action!r}，可选 {sorted(ACTIONS)}")
        dy, dx = ACTIONS[action]
        nxt = (self._player[0] + dy, self._player[1] + dx)
        moved_box = False
        if not self._blocked(nxt):
            if nxt == self._box:
                box_nxt = (nxt[0] + dy, nxt[1] + dx)
                if not self._blocked(box_nxt):
                    self._box = box_nxt
                    self._player = nxt
                    moved_box = True
            else:
                self._player = nxt
        self._steps += 1
        solved = self._box == self._target
        done = solved
        truncated = (not done) and self._steps >= MAX_STEPS
        self._terminal = done or truncated
        reward = 1.0 if solved else 0.0
        return StepResult(
            obs=self._render(last_action=action, moved_box=moved_box),
            reward=reward,
            done=done,
            info={"truncated": truncated, "solved": solved, "steps": self._steps},
        )

    def state_observation(self) -> str:
        """无样板文本的环境状态真值，供 oracle 与事实存活率使用。"""
        return self._render(include_boilerplate=False)

    def _render(
        self,
        last_action: str | None = None,
        moved_box: bool = False,
        include_boilerplate: bool | None = None,
    ) -> str:
        rows = []
        for y in range(len(self.layout)):
            row = []
            for x in range(len(self.layout[y])):
                pos = (y, x)
                if pos == self._player:
                    row.append("@")
                elif pos == self._box:
                    row.append("$")
                elif pos == self._target:
                    row.append("*")
                elif pos in self._walls:
                    row.append("#")
                else:
                    row.append(" ")
            rows.append("".join(row))
        parts = ["GRID", *rows,
                 f"POS player={self._player} box={self._box} target={self._target}",
                 f"STEP {self._steps}"]
        if last_action:
            parts.append(f"LAST_ACTION {last_action} moved_box={moved_box}")
        body = "\n".join(parts)
        if include_boilerplate if include_boilerplate is not None else self.verbose_obs:
            # 模拟真实 LLM 工具输出中的冗余样板文本，供压缩消融使用
            body = BOILERPLATE + BOILERPLATE + "\n" + body + "\n" + BOILERPLATE
        return body


SOLUTION = ["R", "R", "D", "L", "D", "R"]


def run_scripted_solution(env: SokobanMini | None = None) -> list[tuple[float, bool]]:
    """用内置参考解跑一遍，返回 [(reward, done), ...]，用于冒烟与测试。"""
    env = env or SokobanMini()
    env.reset()
    out = []
    for a in SOLUTION:
        r = env.step(a)
        out.append((r.reward, r.done))
        if r.done:
            break
    return out
