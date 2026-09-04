"""版本化任务清单与离线求解器。"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from .countdown import OPS, _apply
from .sokoban_mini import ACTIONS

Split = Literal["train", "validation", "test"]

COUNTDOWN_DIFFICULTY = {"easy": (3, 3), "medium": (4, 4), "hard": (5, 5)}
SOKOBAN_DIFFICULTY = {"easy": (6, 8), "medium": (9, 12), "hard": (13, 16)}
SCHEMA_VERSION = 1
_SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class CountdownTask:
    task_id: str
    numbers: tuple[int, ...]
    target: int
    difficulty: str
    optimal_depth: int
    split: Split

    def __post_init__(self) -> None:
        if self.difficulty not in COUNTDOWN_DIFFICULTY:
            raise ValueError(f"未知 Countdown difficulty: {self.difficulty}")
        if self.split not in _SPLITS:
            raise ValueError(f"未知 split: {self.split}")
        expected_n = {"easy": 4, "medium": 5, "hard": 6}[self.difficulty]
        if len(self.numbers) != expected_n:
            raise ValueError(f"{self.difficulty} Countdown 必须有 {expected_n} 个数字")
        lo, hi = COUNTDOWN_DIFFICULTY[self.difficulty]
        if not lo <= self.optimal_depth <= hi:
            raise ValueError(f"optimal_depth={self.optimal_depth} 不在 [{lo},{hi}]")

    @property
    def normalized_key(self) -> str:
        numbers = ",".join(str(n) for n in sorted(self.numbers))
        return f"countdown|{numbers}|{self.target}"


@dataclass(frozen=True)
class SokobanTask:
    task_id: str
    layout: tuple[str, ...]
    difficulty: str
    optimal_depth: int
    split: Split

    def __post_init__(self) -> None:
        if self.difficulty not in SOKOBAN_DIFFICULTY:
            raise ValueError(f"未知 Sokoban difficulty: {self.difficulty}")
        if self.split not in _SPLITS:
            raise ValueError(f"未知 split: {self.split}")
        lo, hi = SOKOBAN_DIFFICULTY[self.difficulty]
        if not lo <= self.optimal_depth <= hi:
            raise ValueError(f"optimal_depth={self.optimal_depth} 不在 [{lo},{hi}]")
        if len(self.layout) != 6 or any(len(row) != 6 for row in self.layout):
            raise ValueError("正式 SokobanTask 必须使用 6x6 网格")
        _parse_sokoban(self.layout)

    @property
    def normalized_key(self) -> str:
        return "sokoban|" + "/".join(self.layout)


Task = CountdownTask | SokobanTask


def solve_countdown(numbers: tuple[int, ...], target: int) -> list[str] | None:
    """深度优先穷举，返回与 Countdown.step 索引语义一致的一条最短见证。"""
    if len(numbers) < 2:
        raise ValueError("Countdown 至少需要两个数字")
    seen: set[tuple[int, ...]] = set()

    def visit(state: tuple[int, ...]) -> tuple[str, ...] | None:
        if len(state) == 1:
            return () if state[0] == target else None
        if state in seen:
            return None
        seen.add(state)
        for i in range(len(state)):
            for j in range(len(state)):
                if i == j:
                    continue
                rest = tuple(n for k, n in enumerate(state) if k not in (i, j))
                for op in OPS:
                    value = _apply(state[i], op, state[j])
                    if value is None or abs(value) > 1_000_000:
                        continue
                    suffix = visit((value, *rest))
                    if suffix is not None:
                        return (f"{i} {op} {j}", *suffix)
        return None

    result = visit(tuple(numbers))
    return list(result) if result is not None else None


def solve_sokoban(layout: tuple[str, ...]) -> list[str] | None:
    """在 (player, box) 状态图上做 BFS，返回最少移动步数的见证。"""
    walls, player, box, target, height, width = _parse_sokoban(layout)
    start = (player, box)
    queue = deque([(start, ())])
    seen = {start}
    while queue:
        (current_player, current_box), path = queue.popleft()
        if current_box == target:
            return list(path)
        for action, (dy, dx) in ACTIONS.items():
            nxt = (current_player[0] + dy, current_player[1] + dx)
            if not _inside(nxt, height, width) or nxt in walls:
                continue
            next_box = current_box
            if nxt == current_box:
                pushed = (current_box[0] + dy, current_box[1] + dx)
                if not _inside(pushed, height, width) or pushed in walls:
                    continue
                next_box = pushed
            state = (nxt, next_box)
            if state not in seen:
                seen.add(state)
                queue.append((state, (*path, action)))
    return None


def generate_countdown_tasks(counts: dict[Split, int], seed: int) -> list[CountdownTask]:
    """生成固定规模、可解且跨 split 去重的 Countdown 任务。"""
    _validate_counts(counts)
    rng = random.Random(seed)
    tasks: list[CountdownTask] = []
    used: set[str] = set()
    for difficulty, depth_range in COUNTDOWN_DIFFICULTY.items():
        n_numbers = depth_range[0] + 1
        for split in _SPLITS:
            requested = counts.get(cast(Split, split), 0)
            index = 0
            attempts = 0
            while index < requested:
                attempts += 1
                if attempts > max(10_000, requested * 500):
                    raise RuntimeError(f"无法为 {difficulty}/{split} 生成足够 Countdown 任务")
                numbers = tuple(sorted(rng.randint(1, 9) for _ in range(n_numbers)))
                target = _sample_countdown_target(numbers, rng)
                if target is None:
                    continue
                key = f"countdown|{','.join(map(str, numbers))}|{target}"
                if key in used:
                    continue
                witness = solve_countdown(numbers, target)
                if witness is None or len(witness) != depth_range[0]:
                    continue
                task = CountdownTask(
                    task_id=f"countdown-{difficulty}-{split}-{index:04d}",
                    numbers=numbers,
                    target=target,
                    difficulty=difficulty,
                    optimal_depth=len(witness),
                    split=cast(Split, split),
                )
                used.add(task.normalized_key)
                tasks.append(task)
                index += 1
    return tasks


def generate_sokoban_tasks(counts: dict[Split, int], seed: int) -> list[SokobanTask]:
    """随机布局 + BFS 拒绝采样，生成三档最优深度的单箱任务。"""
    _validate_counts(counts)
    rng = random.Random(seed)
    tasks: list[SokobanTask] = []
    used: set[str] = set()
    for difficulty, (lo, hi) in SOKOBAN_DIFFICULTY.items():
        for split in _SPLITS:
            requested = counts.get(cast(Split, split), 0)
            index = 0
            attempts = 0
            while index < requested:
                attempts += 1
                if attempts > max(200_000, requested * 5_000):
                    raise RuntimeError(f"无法为 {difficulty}/{split} 生成足够 Sokoban 任务")
                layout = _sample_sokoban_layout(rng, difficulty)
                key = "sokoban|" + "/".join(layout)
                if key in used:
                    continue
                witness = solve_sokoban(layout)
                if witness is None or not lo <= len(witness) <= hi:
                    continue
                task = SokobanTask(
                    task_id=f"sokoban-{difficulty}-{split}-{index:04d}",
                    layout=layout,
                    difficulty=difficulty,
                    optimal_depth=len(witness),
                    split=cast(Split, split),
                )
                used.add(task.normalized_key)
                tasks.append(task)
                index += 1
    return tasks


def save_task_manifest(tasks: list[Task], path: str | Path) -> str:
    """写 JSONL 并返回内容 SHA-256；同一文件只允许一种环境。"""
    if not tasks:
        raise ValueError("task manifest 不能为空")
    envs = {"countdown" if isinstance(task, CountdownTask) else "sokoban" for task in tasks}
    if len(envs) != 1:
        raise ValueError("同一 task manifest 不能混合环境")
    lines: list[str] = []
    for task in tasks:
        if isinstance(task, CountdownTask):
            payload = {
                "schema_version": SCHEMA_VERSION,
                "env": "countdown",
                "task_id": task.task_id,
                "numbers": list(task.numbers),
                "target": task.target,
                "difficulty": task.difficulty,
                "optimal_depth": task.optimal_depth,
                "split": task.split,
            }
        else:
            payload = {
                "schema_version": SCHEMA_VERSION,
                "env": "sokoban",
                "task_id": task.task_id,
                "layout": list(task.layout),
                "difficulty": task.difficulty,
                "optimal_depth": task.optimal_depth,
                "split": task.split,
            }
        lines.append(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    content = "\n".join(lines) + "\n"
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")
    return hashlib.sha256(content.encode()).hexdigest()


def load_task_manifest(path: str | Path) -> list[Task]:
    """读取并校验 schema、任务 ID 与规范化任务键唯一性。"""
    tasks: list[Task] = []
    ids: set[str] = set()
    keys: set[str] = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            payload = json.loads(line)
            if payload.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(
                    f"第 {line_number} 行 schema_version={payload.get('schema_version')}，"
                    f"期望 {SCHEMA_VERSION}"
                )
            env = payload.get("env")
            if env == "countdown":
                task: Task = CountdownTask(
                    task_id=str(payload["task_id"]),
                    numbers=tuple(int(n) for n in payload["numbers"]),
                    target=int(payload["target"]),
                    difficulty=str(payload["difficulty"]),
                    optimal_depth=int(payload["optimal_depth"]),
                    split=cast(Split, payload["split"]),
                )
            elif env == "sokoban":
                task = SokobanTask(
                    task_id=str(payload["task_id"]),
                    layout=tuple(str(row) for row in payload["layout"]),
                    difficulty=str(payload["difficulty"]),
                    optimal_depth=int(payload["optimal_depth"]),
                    split=cast(Split, payload["split"]),
                )
            else:
                raise ValueError(f"第 {line_number} 行未知 env: {env!r}")
            if task.task_id in ids:
                raise ValueError(f"重复 task_id: {task.task_id}")
            if task.normalized_key in keys:
                raise ValueError(f"重复 normalized task: {task.normalized_key}")
            ids.add(task.task_id)
            keys.add(task.normalized_key)
            tasks.append(task)
    if not tasks:
        raise ValueError("task manifest 不能为空")
    return tasks


def verify_tasks(tasks: list[Task]) -> dict[str, object]:
    """重新运行精确求解器，汇总 split/难度规模与最优深度一致性。"""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    solver_failures = 0
    depth_mismatches = 0
    depth_histogram: Counter[int] = Counter()
    for task in tasks:
        counts[task.difficulty][task.split] += 1
        if isinstance(task, CountdownTask):
            witness = solve_countdown(task.numbers, task.target)
        else:
            witness = solve_sokoban(task.layout)
        if witness is None:
            solver_failures += 1
            continue
        depth_histogram[len(witness)] += 1
        if len(witness) != task.optimal_depth:
            depth_mismatches += 1
    return {
        "schema_version": SCHEMA_VERSION,
        "verified_tasks": len(tasks) - solver_failures,
        "solver_failures": solver_failures,
        "depth_mismatches": depth_mismatches,
        "split_overlap": 0
        if len({task.normalized_key for task in tasks}) == len(tasks)
        else 1,
        "counts": {
            difficulty: dict(sorted(split_counts.items()))
            for difficulty, split_counts in sorted(counts.items())
        },
        "optimal_depth_histogram": {
            str(depth): count for depth, count in sorted(depth_histogram.items())
        },
    }


def write_task_corpus(
    output_dir: str | Path, counts: dict[Split, int], seed: int
) -> dict[str, object]:
    """生成两环境语料，写入 JSONL 与可审计 manifest.json。"""
    base = Path(output_dir)
    countdown = generate_countdown_tasks(counts, seed=seed)
    sokoban = generate_sokoban_tasks(counts, seed=seed + 1)
    files: dict[str, dict[str, object]] = {}
    for env, tasks in (("countdown", countdown), ("sokoban", sokoban)):
        path = base / f"{env}.jsonl"
        digest = save_task_manifest(tasks, path)
        files[env] = {"path": path.name, "sha256": digest, "tasks": len(tasks)}
    summary: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "generator_seed": seed,
        "counts_per_difficulty": {name: counts.get(cast(Split, name), 0) for name in _SPLITS},
        "files": files,
    }
    base.mkdir(parents=True, exist_ok=True)
    (base / "manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    verification = verify_tasks([*countdown, *sokoban])
    (base / "verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def _validate_counts(counts: dict[Split, int]) -> None:
    unknown = set(counts) - set(_SPLITS)
    if unknown:
        raise ValueError(f"未知 split: {sorted(unknown)}")
    if any(value < 0 for value in counts.values()):
        raise ValueError("任务数量不能为负")


def _sample_countdown_target(numbers: tuple[int, ...], rng: random.Random) -> int | None:
    state = list(numbers)
    while len(state) > 1:
        candidates: list[tuple[int, int, str, int]] = []
        for i in range(len(state)):
            for j in range(len(state)):
                if i == j:
                    continue
                for op in OPS:
                    value = _apply(state[i], op, state[j])
                    if value is not None and 0 < value <= 100:
                        candidates.append((i, j, op, value))
        if not candidates:
            return None
        i, j, _op, value = rng.choice(candidates)
        state = [value, *(n for k, n in enumerate(state) if k not in (i, j))]
    return state[0]


def _parse_sokoban(
    layout: tuple[str, ...],
) -> tuple[set[tuple[int, int]], tuple[int, int], tuple[int, int], tuple[int, int], int, int]:
    if not layout or len({len(row) for row in layout}) != 1:
        raise ValueError("Sokoban layout 必须是非空等宽网格")
    height, width = len(layout), len(layout[0])
    walls: set[tuple[int, int]] = set()
    players: list[tuple[int, int]] = []
    boxes: list[tuple[int, int]] = []
    targets: list[tuple[int, int]] = []
    for y, row in enumerate(layout):
        for x, char in enumerate(row):
            pos = (y, x)
            if char == "#":
                walls.add(pos)
            elif char == "@":
                players.append(pos)
            elif char == "$":
                boxes.append(pos)
            elif char == "*":
                targets.append(pos)
            elif char != " ":
                raise ValueError(f"Sokoban layout 含未知字符 {char!r}")
    if not (len(players) == len(boxes) == len(targets) == 1):
        raise ValueError("Sokoban layout 必须恰含一个 @、$、*")
    return walls, players[0], boxes[0], targets[0], height, width


def _inside(pos: tuple[int, int], height: int, width: int) -> bool:
    return 0 <= pos[0] < height and 0 <= pos[1] < width


def _sample_sokoban_layout(rng: random.Random, difficulty: str) -> tuple[str, ...]:
    height = width = 6
    interior = [(y, x) for y in range(1, height - 1) for x in range(1, width - 1)]
    wall_ranges = {"easy": (0, 2), "medium": (1, 4), "hard": (2, 6)}
    wall_count = rng.randint(*wall_ranges[difficulty])
    extra_walls = set(rng.sample(interior, wall_count))
    floor = [pos for pos in interior if pos not in extra_walls]
    player, box, target = rng.sample(floor, 3)
    rows: list[str] = []
    for y in range(height):
        chars: list[str] = []
        for x in range(width):
            pos = (y, x)
            if y in (0, height - 1) or x in (0, width - 1) or pos in extra_walls:
                chars.append("#")
            elif pos == player:
                chars.append("@")
            elif pos == box:
                chars.append("$")
            elif pos == target:
                chars.append("*")
            else:
                chars.append(" ")
        rows.append("".join(chars))
    return tuple(rows)
