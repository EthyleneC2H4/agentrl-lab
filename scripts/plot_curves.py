"""只从显式 run manifest 读取训练指标并绘制多 seed 曲线。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_metrics(path: str | Path) -> tuple[list[int], list[float]]:
    steps: list[int] = []
    rewards: list[float] = []
    with Path(path).open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("step") and row.get("reward"):
                steps.append(int(float(row["step"])))
                rewards.append(float(row["reward"]))
    return steps, rewards


def load_metric_runs(
    manifest_paths: list[Path],
) -> list[tuple[str, list[int], list[float]]]:
    if not manifest_paths or len(set(manifest_paths)) != len(manifest_paths):
        raise ValueError("必须显式提供非空且不重复的 run manifests")
    runs: list[tuple[str, list[int], list[float]]] = []
    for path in manifest_paths:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("status") != "complete":
            raise ValueError(f"run manifest 必须为 complete: {path}")
        metrics_value = manifest.get("metrics")
        if not isinstance(metrics_value, str):
            raise ValueError(f"run manifest 缺少 metrics 路径: {path}")
        metrics_path = Path(metrics_value)
        if not metrics_path.is_file():
            candidate = path.parent / metrics_path.name
            metrics_path = candidate if candidate.is_file() else metrics_path
        steps, rewards = read_metrics(metrics_path)
        if not steps:
            raise ValueError(f"metrics 无可绘 reward 数据: {metrics_path}")
        config = manifest.get("config", {})
        label = str(config.get("run_id") or f"seed-{config.get('seed', 'unknown')}")
        runs.append((label, steps, rewards))
    return runs


def plot_runs(runs: list[tuple[str, list[int], list[float]]], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4.5))
    for label, steps, rewards in runs:
        axis.plot(steps, rewards, label=label, alpha=0.85)
    axis.set_xlabel("optimizer step")
    axis.set_ylabel("mean reward")
    axis.set_title("GRPO reward curves")
    axis.legend()
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot explicit completed training runs")
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        runs = load_metric_runs(args.manifests)
        plot_runs(runs, args.out)
    except (OSError, ValueError) as error:
        print(f"[plot] {error}")
        return 2
    print(f"[plot] {len(runs)} runs -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
