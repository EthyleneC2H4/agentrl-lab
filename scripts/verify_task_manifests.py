#!/usr/bin/env python3
"""重新求解已提交任务语料并刷新验证报告；CPU-only。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from agentrl.envs.tasks import load_task_manifest, verify_tasks


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify versioned AgentRL task manifests")
    parser.add_argument("--dir", type=Path, default=Path("data/tasks/v1"))
    args = parser.parse_args()
    corpus = json.loads((args.dir / "manifest.json").read_text(encoding="utf-8"))
    tasks = []
    checksum_matches: dict[str, bool] = {}
    count_matches: dict[str, bool] = {}
    counts_by_env: dict[str, dict[str, dict[str, int]]] = {}
    expected = corpus["counts_per_difficulty"]
    for env in ("countdown", "sokoban"):
        metadata = corpus["files"][env]
        path = args.dir / metadata["path"]
        checksum_matches[env] = _sha256(path) == metadata["sha256"]
        env_tasks = load_task_manifest(path)
        tasks.extend(env_tasks)
        actual = Counter((task.difficulty, task.split) for task in env_tasks)
        counts_by_env[env] = {
            difficulty: {
                split: actual[(difficulty, split)]
                for split in ("train", "validation", "test")
            }
            for difficulty in ("easy", "medium", "hard")
        }
        count_matches[env] = (
            len(env_tasks) == int(metadata["tasks"])
            and all(
                actual[(difficulty, split)] == int(expected[split])
                for difficulty in ("easy", "medium", "hard")
                for split in ("train", "validation", "test")
            )
        )
    report = verify_tasks(tasks)
    report["checksum_matches"] = checksum_matches
    report["count_matches"] = count_matches
    report["counts_by_env"] = counts_by_env
    output = args.dir / "verification.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    ok = (
        report["solver_failures"] == 0
        and report["depth_mismatches"] == 0
        and report["split_overlap"] == 0
        and all(checksum_matches.values())
        and all(count_matches.values())
    )
    print(f"[agentrl] verified {report['verified_tasks']} tasks -> {output}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
