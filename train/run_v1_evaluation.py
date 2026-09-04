"""从显式训练 manifests 规划跨两环境的正式五臂评测。"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from run_phase_c_ablation import write_config

from agentrl.envs.compact_env import SCAN_ARMS
from agentrl.evaluation.runner import EvaluationConfig


def _condition(config: dict[str, object]) -> str:
    env = str(config["env"])
    reward = str(config.get("reward_mode", "outcome"))
    snr_mode = str(config.get("snr_filter", "off"))
    return f"{env}_{reward}_snr_{snr_mode}"


def plan_evaluations(
    training_manifests: list[Path],
    sokoban_tasks: Path,
    countdown_tasks: Path,
    output_root: Path,
    environments: tuple[str, ...] = ("sokoban", "countdown"),
    split: str = "test",
    arms: tuple[str, ...] = SCAN_ARMS,
) -> list[tuple[str, EvaluationConfig]]:
    if not training_manifests or len(set(training_manifests)) != len(training_manifests):
        raise ValueError("必须显式提供非空且不重复的训练 manifests")
    plans: list[tuple[str, EvaluationConfig]] = []
    for manifest_path in training_manifests:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if payload.get("status") != "complete":
            raise ValueError(f"训练 run 必须为 complete: {manifest_path}")
        if payload.get("smoke") is not False:
            raise ValueError(f"正式评测拒绝 smoke/旧版训练 manifest: {manifest_path}")
        if not payload.get("task_manifest_sha256") or not payload.get("tokenizer_hash"):
            raise ValueError(f"训练 manifest 缺少任务/tokenizer 完整性证据: {manifest_path}")
        config = payload.get("config")
        if not isinstance(config, dict):
            raise ValueError(f"训练 manifest 缺少 config: {manifest_path}")
        if int(config.get("max_steps", 0)) != 1_500:
            raise ValueError(f"正式评测只接受 1500-step 训练 run: {manifest_path}")
        checkpoint = Path(str(payload.get("final_checkpoint", "")))
        if not checkpoint.is_dir():
            candidate = manifest_path.parent / "final-checkpoint"
            checkpoint = candidate if candidate.is_dir() else checkpoint
        if not checkpoint.is_dir():
            raise ValueError(f"训练 manifest 的 final_checkpoint 不存在: {manifest_path}")
        train_seed = int(config["seed"])
        run_id = str(config.get("run_id") or manifest_path.parent.name)
        condition = _condition(config)
        environment_settings = {
            "sokoban": (sokoban_tasks, 32),
            "countdown": (countdown_tasks, 6),
        }
        unknown = set(environments) - set(environment_settings)
        if unknown:
            raise ValueError(f"未知评测环境: {sorted(unknown)}")
        for env in environments:
            task_manifest, turns = environment_settings[env]
            name = f"{run_id}_{split}_{env}"
            plans.append(
                (
                    name,
                    EvaluationConfig(
                        env=env,
                        checkpoint=checkpoint,
                        model_revision=str(config["model_revision"]),
                        tokenizer_revision=str(config["tokenizer_revision"]),
                        task_manifest=task_manifest,
                        output_dir=output_root / name,
                        train_seed=train_seed,
                        condition=condition,
                        arms=arms,
                        split=split,
                        budget_tokens=512,
                        max_tool_iterations=turns,
                    ),
                )
            )
    return plans


def validate_evaluation_matrix(plans: list[tuple[str, EvaluationConfig]]) -> None:
    names = [name for name, _config in plans]
    outputs = [config.output_dir for _name, config in plans]
    if len(set(names)) != len(names) or len(set(outputs)) != len(outputs):
        raise ValueError("评测 run name/output_dir 必须唯一")
    groups: dict[tuple[str, str], set[int]] = defaultdict(set)
    run_counts: dict[tuple[str, str, int], int] = defaultdict(int)
    for _name, config in plans:
        groups[(config.condition, config.env)].add(config.train_seed)
        run_counts[(config.condition, config.env, config.train_seed)] += 1
    duplicates = [key for key, count in run_counts.items() if count != 1]
    if duplicates:
        raise ValueError(f"每个 condition/environment/seed 必须恰好一次；重复 {duplicates}")
    for key, seeds in groups.items():
        if seeds != {0, 1, 2}:
            raise ValueError(f"条件 {key} 必须恰有 seed 0/1/2；当前 {sorted(seeds)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Plan formal paired v1 checkpoint evaluation")
    parser.add_argument("training_manifests", nargs="+", type=Path)
    parser.add_argument("--sokoban-tasks", type=Path, default=Path("data/tasks/v1/sokoban.jsonl"))
    parser.add_argument(
        "--countdown-tasks", type=Path, default=Path("data/tasks/v1/countdown.jsonl")
    )
    parser.add_argument("--out-root", type=Path, default=Path("runs/v1/eval"))
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--envs", default="sokoban,countdown")
    parser.add_argument(
        "--arms", default=",".join(SCAN_ARMS), help="validation 可固定为 structured"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        plans = plan_evaluations(
            args.training_manifests,
            args.sokoban_tasks,
            args.countdown_tasks,
            args.out_root,
            environments=tuple(item.strip() for item in args.envs.split(",") if item.strip()),
            split=args.split,
            arms=tuple(item.strip() for item in args.arms.split(",") if item.strip()),
        )
        validate_evaluation_matrix(plans)
    except (OSError, TypeError, ValueError) as error:
        print(f"[agentrl] 评测矩阵预检失败：{error}")
        return 2
    config_dir = args.out_root / "configs"
    evaluate_script = Path(__file__).parent / "evaluate_checkpoint.py"
    for name, config in plans:
        config_path = config_dir / f"{name}.yaml"
        write_config(config.as_json(), config_path)
        print(f"[plan] {name} -> {config.output_dir}")
        if not args.dry_run:
            result = subprocess.run(
                [sys.executable, str(evaluate_script), "--config", str(config_path)],
                check=False,
            )
            if result.returncode:
                print(f"[agentrl] {name} 失败，立即中止评测矩阵")
                return result.returncode
    print(f"[agentrl] {'dry-run' if args.dry_run else 'evaluation'}：{len(plans)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
