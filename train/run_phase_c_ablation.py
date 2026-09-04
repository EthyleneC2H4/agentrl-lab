"""Phase C 串行消融启动器 —— reward 三配置 × 多种子，串行消费 GPU 避免空转计费。

用法（GPU 机上）：
    uv run python train/run_phase_c_ablation.py --base train/configs/countdown_grpo.yaml --dry-run
    uv run python train/run_phase_c_ablation.py --base train/configs/countdown_grpo.yaml

--dry-run 只生成派生 config 并打印执行计划，可离线验证（无 torch 依赖路径）。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from grpo_l1a import load_config  # noqa: E402

REWARD_MODES = ("outcome", "outcome_plus_verified_progress")


def plan_runs(base: dict, seeds: list[int], out_root: Path) -> list[tuple[str, dict]]:
    """派生全部 (run_name, config) 组合：2 reward 模式 × seeds。"""
    plans: list[tuple[str, dict]] = []
    for mode in REWARD_MODES:
        for seed in seeds:
            cfg = dict(base)
            cfg["reward_mode"] = mode
            cfg["seed"] = seed
            cfg["output_dir"] = str(out_root / f"countdown_{mode}_s{seed}")
            plans.append((f"countdown_{mode}_s{seed}", cfg))
    return plans


def write_config(cfg: dict, path: Path) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase C: reward ablation launcher")
    parser.add_argument(
        "--base", default=str(Path(__file__).parent / "configs/countdown_grpo.yaml")
    )
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument(
        "--out-root", default=str(Path(__file__).parents[1] / "runs/phase_c")
    )
    parser.add_argument("--dry-run", action="store_true", help="只写 config 不执行")
    args = parser.parse_args()

    base = load_config(args.base)
    if base.get("env") != "countdown":
        print("[agentrl] Phase C 基座配置必须是 env: countdown")
        return 1
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_root = Path(args.out_root)
    plans = plan_runs(base, seeds, out_root)

    derived_dir = out_root / "configs"
    script = str(Path(__file__).parent / "grpo_l1a.py")
    for name, cfg in plans:
        cfg_path = derived_dir / f"{name}.yaml"
        write_config(cfg, cfg_path)
        print(f"[plan] {name}: mode={cfg['reward_mode']} seed={cfg['seed']} -> {cfg['output_dir']}")
        if not args.dry_run:
            ret = subprocess.run(  # noqa: S603 串行消费 GPU 时间，逐个跑完再起下一个
                [sys.executable, script, "--config", str(cfg_path)], check=False
            )
            if ret.returncode != 0:
                print(f"[agentrl] {name} 失败 (exit={ret.returncode})，中止后续避免烧卡")
                return ret.returncode
    print(f"[agentrl] {'dry-run' if args.dry_run else 'Phase C'} 完成：{len(plans)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
