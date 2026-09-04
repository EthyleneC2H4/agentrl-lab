"""v1.0 固定 12-run 训练矩阵的串行规划与安全启动器。"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from grpo_l1a import load_config, validate_training_config
from run_phase_c_ablation import write_config

REWARD_MODES = ("outcome", "outcome_plus_verified_progress")


def plan_v1_runs(
    sokoban_base: dict,
    countdown_base: dict,
    seeds: list[int],
    out_root: Path,
    snr_reward_mode: str,
) -> list[tuple[str, dict]]:
    return [
        *plan_v1_base_runs(sokoban_base, countdown_base, seeds, out_root),
        *plan_v1_snr_runs(countdown_base, seeds, out_root, snr_reward_mode),
    ]


def plan_v1_base_runs(
    sokoban_base: dict,
    countdown_base: dict,
    seeds: list[int],
    out_root: Path,
) -> list[tuple[str, dict]]:
    """先运行不依赖 reward 选择的 9 个 SNR-off 条件。"""
    plans: list[tuple[str, dict]] = []
    for seed in seeds:
        name = f"sokoban_outcome_s{seed}"
        config = dict(sokoban_base, seed=seed, reward_mode="outcome", snr_filter="off")
        config.update(run_id=name, output_dir=str(out_root / name))
        plans.append((name, config))
    for reward_mode in REWARD_MODES:
        for seed in seeds:
            name = f"countdown_{reward_mode}_snr_off_s{seed}"
            config = dict(
                countdown_base,
                seed=seed,
                reward_mode=reward_mode,
                snr_filter="off",
            )
            config.update(run_id=name, output_dir=str(out_root / name))
            plans.append((name, config))
    return plans


def plan_v1_snr_runs(
    countdown_base: dict,
    seeds: list[int],
    out_root: Path,
    snr_reward_mode: str,
) -> list[tuple[str, dict]]:
    """validation 冻结 reward mode 后追加 3 个 SNR-on 条件。"""
    if snr_reward_mode not in REWARD_MODES:
        raise ValueError(f"snr_reward_mode 必须是 {REWARD_MODES}")
    plans: list[tuple[str, dict]] = []
    for seed in seeds:
        name = f"countdown_{snr_reward_mode}_snr_on_s{seed}"
        config = dict(
            countdown_base,
            seed=seed,
            reward_mode=snr_reward_mode,
            snr_filter="snr",
        )
        config.update(run_id=name, output_dir=str(out_root / name))
        plans.append((name, config))
    return plans


def validate_v1_matrix(plans: list[tuple[str, dict]], seeds: list[int]) -> None:
    if sorted(seeds) != [0, 1, 2] or len(seeds) != 3:
        raise ValueError("v1.0 seeds 必须恰好为 0,1,2")
    if len(plans) != 12:
        raise ValueError(f"v1.0 训练矩阵必须恰好 12 runs；当前 {len(plans)}")
    names = [name for name, _config in plans]
    outputs = [str(config["output_dir"]) for _name, config in plans]
    if len(set(names)) != len(names) or len(set(outputs)) != len(outputs):
        raise ValueError("run name/output_dir 必须唯一")
    for _name, config in plans:
        validate_training_config(config)


def validate_stage(plans: list[tuple[str, dict]], seeds: list[int], stage: str) -> None:
    if sorted(seeds) != [0, 1, 2] or len(seeds) != 3:
        raise ValueError("v1.0 seeds 必须恰好为 0,1,2")
    expected = {"base": 9, "snr": 3}[stage]
    if len(plans) != expected:
        raise ValueError(f"stage={stage} 必须恰好 {expected} runs")
    names = [name for name, _config in plans]
    outputs = [str(config["output_dir"]) for _name, config in plans]
    if len(set(names)) != len(names) or len(set(outputs)) != len(outputs):
        raise ValueError("run name/output_dir 必须唯一")
    for _name, config in plans:
        validate_training_config(config)


def main() -> int:
    parser = argparse.ArgumentParser(description="AgentRL-Lab v1.0 fixed training matrix")
    parser.add_argument("--sokoban", default="train/configs/sokoban_grpo.yaml")
    parser.add_argument("--countdown", default="train/configs/countdown_grpo.yaml")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--out-root", default="runs/v1/train")
    parser.add_argument("--stage", choices=("base", "snr", "all"), default="base")
    parser.add_argument("--snr-reward-mode", choices=REWARD_MODES)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    try:
        sokoban = load_config(args.sokoban)
        countdown = load_config(args.countdown)
        if args.stage == "base":
            plans = plan_v1_base_runs(sokoban, countdown, seeds, Path(args.out_root))
            validate_stage(plans, seeds, "base")
        elif args.stage == "snr":
            if args.snr_reward_mode is None:
                raise ValueError("stage=snr 必须提供 validation 选定的 --snr-reward-mode")
            plans = plan_v1_snr_runs(
                countdown, seeds, Path(args.out_root), args.snr_reward_mode
            )
            validate_stage(plans, seeds, "snr")
        else:
            if args.snr_reward_mode is None:
                raise ValueError("stage=all 必须提供 --snr-reward-mode")
            plans = plan_v1_runs(
                sokoban, countdown, seeds, Path(args.out_root), args.snr_reward_mode
            )
            validate_v1_matrix(plans, seeds)
    except ValueError as error:
        print(f"[agentrl] 矩阵预检失败：{error}")
        return 2
    config_dir = Path(args.out_root) / "configs"
    trainer_script = Path(__file__).parent / "grpo_l1a.py"
    for name, config in plans:
        config_path = config_dir / f"{name}.yaml"
        write_config(config, config_path)
        print(f"[plan] {name} -> {config['output_dir']}")
        if not args.dry_run:
            result = subprocess.run(
                [sys.executable, str(trainer_script), "--config", str(config_path)],
                check=False,
            )
            if result.returncode:
                print(f"[agentrl] {name} 失败，立即中止矩阵 (exit={result.returncode})")
                return result.returncode
    print(
        f"[agentrl] {'dry-run' if args.dry_run else 'matrix'} "
        f"stage={args.stage} 完成：{len(plans)} runs"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
