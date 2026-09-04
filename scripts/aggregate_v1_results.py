"""从显式列出的正式 run manifests 生成 v1.0 聚合表与配对统计。"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agentrl.envs.compact_env import SCAN_ARMS
from agentrl.evaluation.stats import hierarchical_bootstrap_success, paired_arm_analysis


def _success(value: object) -> int:
    if isinstance(value, bool):
        return int(value)
    text = str(value).strip().lower()
    if text in {"1", "true"}:
        return 1
    if text in {"0", "false"}:
        return 0
    raise ValueError(f"非法 success 值: {value!r}")


def _load_records(
    manifest_paths: list[Path], *, require_formal_provenance: bool = False
) -> list[dict[str, Any]]:
    if not manifest_paths or len(set(manifest_paths)) != len(manifest_paths):
        raise ValueError("必须显式提供非空且不重复的 run manifests")
    combined: list[dict[str, Any]] = []
    for manifest_path in manifest_paths:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "complete":
            raise ValueError(f"run manifest 必须为 complete: {manifest_path}")
        formal_config: dict[str, Any] | None = None
        if require_formal_provenance:
            _validate_formal_manifest(manifest, manifest_path)
            formal_config = manifest["config"]
        records_path = manifest_path.parent / "records.csv"
        if not records_path.is_file():
            raise ValueError(f"run 缺少 records.csv: {manifest_path.parent}")
        with records_path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                row["train_seed"] = int(row["train_seed"])
                row["success"] = _success(row["success"])
                if formal_config is not None:
                    expected_env = (
                        "sokoban-mini"
                        if formal_config["env"] == "sokoban"
                        else formal_config["env"]
                    )
                    expected = {
                        "env": str(expected_env),
                        "condition": str(formal_config["condition"]),
                        "split": "test",
                        "train_seed": int(formal_config["train_seed"]),
                    }
                    actual = {key: row.get(key) for key in expected}
                    actual["train_seed"] = row["train_seed"]
                    if actual != expected:
                        raise ValueError(
                            f"records.csv 的 test split/provenance 与正式评测 manifest 不一致: "
                            f"expected={expected}, actual={actual}"
                        )
                combined.append(row)
    if not combined:
        raise ValueError("run manifests 没有记录")
    return combined


def _validate_formal_manifest(manifest: dict[str, Any], path: Path) -> None:
    config = manifest.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"正式评测 manifest 缺少 config: {path}")
    if config.get("split") != "test" or tuple(config.get("arms", ())) != SCAN_ARMS:
        raise ValueError(f"正式评测 manifest 必须声明 test split 与固定五臂: {path}")
    for key in ("env", "condition", "train_seed"):
        if key not in config:
            raise ValueError(f"正式评测 manifest config 缺少 {key}: {path}")
    for key in ("task_manifest_sha256", "dependency_lock_sha256", "git_sha"):
        if not manifest.get(key):
            raise ValueError(f"正式评测 manifest 缺少 {key}: {path}")
    tokenizer_hashes = manifest.get("tokenizer_hashes")
    if not isinstance(tokenizer_hashes, list) or not tokenizer_hashes:
        raise ValueError(f"正式评测 manifest 缺少 tokenizer hashes: {path}")


def aggregate_manifests(
    manifest_paths: list[Path],
    output_dir: Path,
    n_resamples: int = 10_000,
    require_three_seeds: bool = True,
    require_complete_test_matrix: bool = True,
) -> dict[str, object]:
    records = _load_records(
        manifest_paths, require_formal_provenance=require_complete_test_matrix
    )
    if require_complete_test_matrix:
        _validate_complete_test_matrix(records)
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        groups[(str(row["condition"]), str(row["env"]), str(row["difficulty"]))].append(row)
    conditions: dict[str, object] = {}
    success_rows: list[dict[str, object]] = []
    paired_rows: list[dict[str, object]] = []
    for key, rows in sorted(groups.items()):
        label = "/".join(key)
        seeds = sorted({int(row["train_seed"]) for row in rows})
        if require_three_seeds and seeds != [0, 1, 2]:
            raise ValueError(f"{label} 必须有三个完整 seed 0/1/2；当前 {seeds}")
        arms: dict[str, object] = {}
        for arm in sorted({str(row["arm"]) for row in rows}):
            interval = hierarchical_bootstrap_success(
                rows, arm, n_resamples=n_resamples, seed=0
            )
            arms[arm] = asdict(interval)
            success_rows.append(
                {
                    "condition": key[0],
                    "env": key[1],
                    "difficulty": key[2],
                    "arm": arm,
                    **asdict(interval),
                }
            )
        comparisons = {
            name: asdict(result)
            for name, result in paired_arm_analysis(
                rows, n_resamples=n_resamples, seed=0
            ).items()
        }
        for name, values in comparisons.items():
            paired_rows.append(
                {
                    "condition": key[0],
                    "env": key[1],
                    "difficulty": key[2],
                    "comparison": name,
                    **values,
                }
            )
        conditions[label] = {"seeds": seeds, "arms": arms, "paired": comparisons}
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"聚合输出目录不可覆盖: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_path = output_dir / "combined_records.csv"
    with combined_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    _write_csv(output_dir / "success_intervals.csv", success_rows)
    _write_csv(output_dir / "paired_comparisons.csv", paired_rows)
    summary: dict[str, object] = {
        "schema_version": 1,
        "manifest_paths": [str(path) for path in manifest_paths],
        "records": len(records),
        "bootstrap_resamples": n_resamples,
        "conditions": conditions,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _validate_complete_test_matrix(records: list[dict[str, Any]]) -> None:
    """发布闸门：每条件/环境/seed 必须覆盖三难度、每档 100 个五臂配对任务。"""
    groups: dict[tuple[str, str, int, str], list[dict[str, Any]]] = defaultdict(list)
    difficulties: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    for row in records:
        if str(row.get("split")) != "test":
            raise ValueError("正式发布聚合只接受 test split")
        condition = str(row["condition"])
        env = str(row["env"])
        train_seed = int(row["train_seed"])
        difficulty = str(row["difficulty"])
        key = (condition, env, train_seed, difficulty)
        groups[key].append(row)
        difficulties[(condition, env, train_seed)].add(difficulty)
    for key, values in difficulties.items():
        if values != {"easy", "medium", "hard"}:
            raise ValueError(f"正式发布 {key} 必须覆盖 easy/medium/hard；当前 {sorted(values)}")
    for key, rows in groups.items():
        by_arm: dict[str, list[str]] = defaultdict(list)
        for row in rows:
            by_arm[str(row["arm"])].append(str(row["task_id"]))
        if set(by_arm) != set(SCAN_ARMS):
            raise ValueError(f"正式发布 {key} 缺少固定五臂: {sorted(by_arm)}")
        task_sets: list[set[str]] = []
        for arm in SCAN_ARMS:
            task_ids = by_arm[arm]
            if len(task_ids) != 100 or len(set(task_ids)) != 100:
                raise ValueError(f"正式发布 {key}/{arm} 必须恰有 100 个唯一任务")
            task_sets.append(set(task_ids))
        if any(task_ids != task_sets[0] for task_ids in task_sets[1:]):
            raise ValueError(f"正式发布 {key} 五臂任务未严格配对")


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate explicit AgentRL v1 run manifests")
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--allow-incomplete-seeds", action="store_true")
    parser.add_argument("--allow-incomplete-matrix", action="store_true")
    args = parser.parse_args()
    try:
        summary = aggregate_manifests(
            args.manifests,
            args.out,
            n_resamples=args.bootstrap_resamples,
            require_three_seeds=not args.allow_incomplete_seeds,
            require_complete_test_matrix=not args.allow_incomplete_matrix,
        )
    except (OSError, ValueError) as error:
        print(f"[agentrl] 聚合失败：{error}")
        return 2
    print(f"[agentrl] 聚合完成：{summary['records']} records -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
