"""L1a Sokoban-mini GRPO 训练入口（Phase B，需 GPU；本地仅做参数校验）。

用法：
    uv run python train/grpo_l1a.py --config train/configs/sokoban_grpo.yaml --smoke
    uv run python train/grpo_l1a.py --config train/configs/sokoban_grpo.yaml

trl/torch/peft 全部延迟到 main() 内导入：库本体与测试保持零 torch 依赖。
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from snr_reward import build_snr_reward_func, normalize_mode  # noqa: E402  纯逻辑，无重依赖

SOKOBAN_ACTIONS = ["U", "D", "L", "R"]


def load_config(path: str | Path) -> dict:
    """读取 yaml 训练配置。"""
    import yaml

    with Path(path).open(encoding="utf-8") as f:
        return dict(yaml.safe_load(f))


def set_seed(seed: int) -> None:
    """固定 python/hashing 随机源；torch/numpy 种子在 main 内补齐。"""
    random.seed(seed)


def apply_cli_overrides(
    config: dict,
    seed: int | None = None,
    run_id: str | None = None,
    resume_from_checkpoint: str | Path | None = None,
) -> dict:
    updated = dict(config)
    if seed is not None:
        updated["seed"] = seed
    if run_id is not None:
        updated["run_id"] = run_id
        updated["output_dir"] = str(Path(str(config["output_dir"])).parent / run_id)
    if resume_from_checkpoint is not None:
        updated["resume_from_checkpoint"] = str(resume_from_checkpoint)
    return updated


def validate_training_config(config: dict) -> None:
    required = {
        "model_name",
        "output_dir",
        "env",
        "learning_rate",
        "max_steps",
        "per_device_train_batch_size",
        "num_generations",
        "generation_batch_size",
        "max_completion_length",
        "max_tool_calling_iterations",
        "task_manifest",
        "seed",
    }
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"训练配置缺少字段: {missing}")
    if config["env"] not in {"sokoban", "countdown"}:
        raise ValueError(f"未知 env: {config['env']}")
    generations = int(config["num_generations"])
    batch = int(config["generation_batch_size"])
    if generations < 1 or batch < 1 or batch % generations:
        raise ValueError("generation_batch_size 必须为 num_generations 的正整数倍")
    mode = normalize_mode(config.get("snr_filter", "off"))
    if mode == "snr" and batch // generations < 4:
        raise ValueError("snr_filter=snr 每批至少 4 个 group")
    reward_mode = str(config.get("reward_mode", "outcome"))
    if reward_mode in {"turn", "mixed"}:
        raise ValueError(f"reward_mode={reward_mode!r} 已移除")
    if reward_mode not in {"outcome", "outcome_plus_verified_progress"}:
        raise ValueError(f"未知 reward_mode: {reward_mode}")
    if int(config["max_tool_calling_iterations"]) < 1:
        raise ValueError("max_tool_calling_iterations 必须 >=1")
    if bool(config.get("use_vllm", False)):
        raise ValueError("v1.0 正式配置固定 use_vllm: false")
    manifest = Path(str(config["task_manifest"]))
    if not manifest.is_file():
        raise ValueError(f"task_manifest 不存在: {manifest}")


def training_args_from_config(config: dict, smoke: bool) -> dict[str, object]:
    validate_training_config(config)
    return {
        "output_dir": config["output_dir"],
        "learning_rate": float(config["learning_rate"]),
        "per_device_train_batch_size": int(config["per_device_train_batch_size"]),
        "num_generations": int(config["num_generations"]),
        "generation_batch_size": int(config["generation_batch_size"]),
        "max_completion_length": int(config["max_completion_length"]),
        "max_tool_calling_iterations": int(config["max_tool_calling_iterations"]),
        "max_model_length": int(config.get("max_model_length", 2048)),
        "temperature": float(config["temperature"]),
        "max_steps": 20 if smoke else int(config["max_steps"]),
        "logging_steps": int(config.get("logging_steps", 1)),
        "save_strategy": "steps",
        "save_steps": int(config.get("save_steps", 100)),
        "save_total_limit": int(config.get("save_total_limit", 3)),
        "report_to": config.get("report_to", "none"),
        "seed": int(config["seed"]),
        "bf16": True,
        "gradient_checkpointing": True,
        "use_vllm": False,
        "remove_unused_columns": False,
        "log_completions": True,
    }


def training_rows_from_manifest(path: str | Path, split: str) -> list[dict[str, object]]:
    from agentrl.envs.tasks import CountdownTask, SokobanTask, load_task_manifest
    from agentrl.envs.tool_env import COUNTDOWN_INSTRUCTION, SOKOBAN_INSTRUCTION

    if split not in {"train", "validation", "test"}:
        raise ValueError(f"未知 split: {split}")
    rows: list[dict[str, object]] = []
    for task in load_task_manifest(path):
        if task.split != split:
            continue
        common: dict[str, object] = {
            "task_id": task.task_id,
            "difficulty": task.difficulty,
            "optimal_depth": task.optimal_depth,
            "split": task.split,
        }
        if isinstance(task, CountdownTask):
            rows.append(
                {
                    "prompt": [{"role": "user", "content": COUNTDOWN_INSTRUCTION}],
                    "numbers": list(task.numbers),
                    "target": task.target,
                    **common,
                }
            )
        elif isinstance(task, SokobanTask):
            rows.append(
                {
                    "prompt": [{"role": "user", "content": SOKOBAN_INSTRUCTION}],
                    "layout": list(task.layout),
                    **common,
                }
            )
    if not rows:
        raise ValueError(f"manifest 中没有 split={split!r} 的任务")
    return rows


def write_metrics_csv(log_history: list[dict], path: str | Path) -> None:
    """本地 CSV 落盘（wandb 免费 tier 的离线备份，双写口径）。

    log_history 各行键不齐，只挑训练曲线必需列，缺失记空。
    """
    keys = ("step", "loss", "reward", "kl", "entropy")
    rows = [{k: entry.get(k, "") for k in keys} for entry in log_history if "step" in entry]
    if not rows:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(keys))
        writer.writeheader()
        writer.writerows(rows)


def reward_func_from_config(config: dict):
    """yaml snr_filter 三键 → 单列合成 reward func（P1-4；纯逻辑、离线可测）。

    独立成函数是为了让「yaml 开关 → trainer reward_funcs」这条链在无 torch
    环境下也有测试锚定——build_trainer 需 GPU 依赖，无法离线实例化。
    """
    return build_snr_reward_func(
        num_generations=int(config["num_generations"]),
        # yaml 1.1 把裸 off 解析成布尔 False → normalize_mode 归一化，构造期早失败
        mode=normalize_mode(config.get("snr_filter", "off")),
        min_var=float(config.get("snr_min_var", 1e-4)),
        min_snr=float(config.get("snr_min_snr", 1.0)),
    )


def build_trainer(config: dict, smoke: bool):
    """构造 TRL GRPOTrainer + PEFT LoRA。仅在装有 GPU 依赖的环境可调用。"""
    from datasets import Dataset
    from env_adapter import CountdownTRLAdapter, SokobanTRLAdapter
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    env_name = config.get("env", "sokoban")

    def environment_factory() -> SokobanTRLAdapter | CountdownTRLAdapter:
        if env_name == "countdown":
            return CountdownTRLAdapter(
                reward_mode=config.get("reward_mode", "outcome"),
                progress_weight=float(config.get("progress_weight", 0.2)),
            )
        return SokobanTRLAdapter(
            compress_mode=config.get("compress_mode", "off"),
            budget_tokens=int(config.get("budget_tokens", 48)),
        )

    training_args = GRPOConfig(**training_args_from_config(config, smoke=smoke))
    peft_config = None
    if config.get("use_peft", True):
        peft_config = LoraConfig(
            r=int(config.get("lora_r", 16)),
            lora_alpha=int(config.get("lora_alpha", 32)),
            lora_dropout=float(config.get("lora_dropout", 0.05)),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        )
    reward_func = reward_func_from_config(config)
    rows = training_rows_from_manifest(
        config["task_manifest"], split=str(config.get("task_split", "train"))
    )
    return GRPOTrainer(
        model=config["model_name"],
        args=training_args,
        train_dataset=Dataset.from_list(rows),
        reward_funcs=[reward_func],
        environment_factory=environment_factory,
        peft_config=peft_config,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="L1a Sokoban-mini GRPO (TRL)")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).parent / "configs/sokoban_grpo.yaml"),
    )
    parser.add_argument("--smoke", action="store_true", help="20 step 冒烟：先验梯度流动")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run-id")
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--validate-only", action="store_true", help="只做 CPU 配置/任务预检")
    args = parser.parse_args()

    config = apply_cli_overrides(
        load_config(args.config),
        seed=args.seed,
        run_id=args.run_id,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )
    try:
        validate_training_config(config)
        training_rows_from_manifest(
            config["task_manifest"], split=str(config.get("task_split", "train"))
        )
    except (OSError, ValueError) as error:
        print(f"[agentrl] 配置预检失败：{error}")
        return 2
    if args.validate_only:
        print("[agentrl] 配置与任务 manifest 预检通过（未加载模型）")
        return 0
    set_seed(int(config["seed"]))

    try:
        import datasets  # noqa: F401
        import jmespath  # noqa: F401
        import peft  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import trl  # noqa: F401
    except ImportError as e:
        print(f"[agentrl] 缺少训练依赖（{e}）。GPU 路径需安装 trl/peft/transformers/vllm。")
        return 1

    trainer = build_trainer(config, smoke=args.smoke)
    trainer.train(resume_from_checkpoint=config.get("resume_from_checkpoint"))
    metrics_name = "metrics_smoke.csv" if args.smoke else "metrics.csv"
    metrics_path = Path(config["output_dir"]) / metrics_name
    write_metrics_csv(trainer.state.log_history, metrics_path)
    print(f"[agentrl] 完成，指标已写入 {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
