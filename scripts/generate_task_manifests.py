#!/usr/bin/env python3
"""生成 v1 固定任务语料；全程 CPU、无网络。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentrl.envs.tasks import write_task_corpus


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate verified AgentRL task manifests")
    parser.add_argument("--out", default="data/tasks/v1")
    parser.add_argument("--train", type=int, default=1_000)
    parser.add_argument("--validation", type=int, default=100)
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260905)
    args = parser.parse_args()
    summary = write_task_corpus(
        Path(args.out),
        {"train": args.train, "validation": args.validation, "test": args.test},
        seed=args.seed,
    )
    total = sum(int(meta["tasks"]) for meta in summary["files"].values())
    print(f"[agentrl] wrote {total} tasks to {args.out}")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
