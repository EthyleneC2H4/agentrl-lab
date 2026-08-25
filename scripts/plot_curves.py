"""训练曲线绘制 —— 消费 grpo_l1a 落盘的 metrics.csv，输出 PNG 至 docs/。

matplotlib 为可选依赖：仅 GPU 产出回填阶段需要（uv run --with matplotlib ...）。
用法：
    uv run --with matplotlib python scripts/plot_curves.py runs/sokoban_grpo_s0/metrics.csv
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path


def read_metrics(path: str | Path) -> tuple[list[int], list[float]]:
    steps: list[int] = []
    rewards: list[float] = []
    with Path(path).open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("step"):
                steps.append(int(row["step"]))
                rewards.append(float(row["reward"] or 0.0))
    return steps, rewards


def plot(steps: list[int], rewards: list[float], out: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(steps, rewards, marker="o", ms=2)
    ax.set_xlabel("step")
    ax.set_ylabel("mean reward")
    ax.set_title("GRPO reward curve")
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"saved -> {out}")


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    src = Path(sys.argv[1])
    steps, rewards = read_metrics(src)
    if not steps:
        print(f"[plot] {src} 无可绘数据")
        return 1
    plot(steps, rewards, src.with_suffix(".png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
