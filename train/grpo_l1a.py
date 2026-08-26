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
    import torch
    from env_adapter import CountdownTRLAdapter, SokobanTRLAdapter
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from agentrl.envs.compact_env import ObservationCompressionWrapper
    from agentrl.envs.sokoban_mini import SokobanMini

    env_name = config.get("env", "sokoban")

    def environment_factory() -> SokobanTRLAdapter | CountdownTRLAdapter:
        if env_name == "countdown":
            # countdown 任务由适配层自采样（可解任务分布），wrapper 不适用其内部状态
            return CountdownTRLAdapter(
                reward_mode=config.get("reward_mode", "outcome"),
                seed=int(config["seed"]),
                sample_tasks=bool(config.get("sample_tasks", True)),
            )
        raw = SokobanMini(verbose_obs=True)
        return SokobanTRLAdapter(
            env=ObservationCompressionWrapper(
                raw,
                mode=config.get("compress_mode", "off"),
                budget_tokens=int(config.get("budget_tokens", 48)),
            )
        )

    max_steps = 100 if smoke else int(config["max_steps"])
    training_args = GRPOConfig(
        output_dir=config["output_dir"],
        learning_rate=float(config["learning_rate"]),
        per_device_train_batch_size=int(config["per_device_train_batch_size"]),
        num_generations=int(config["num_generations"]),
        max_completion_length=int(config["max_completion_length"]),
        max_prompt_length=int(config["max_prompt_length"]),
        temperature=float(config["temperature"]),
        max_steps=max_steps,
        logging_steps=int(config.get("logging_steps", 1)),
        save_strategy="no" if smoke else "steps",
        report_to=config.get("report_to", "none"),
        seed=int(config["seed"]),
        bf16=True,
        gradient_checkpointing=True,
        use_vllm=bool(config.get("use_vllm", False)),
    )
    peft_config = None
    if config.get("use_peft", True):
        peft_config = LoraConfig(
            r=int(config.get("lora_r", 16)),
            lora_alpha=int(config.get("lora_alpha", 32)),
            lora_dropout=float(config.get("lora_dropout", 0.05)),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        )
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    del tokenizer, torch  # 仅验证环境可用性；trainer 自行加载模型
    # P1-4：单列合成 reward func（outcome+格式分），snr_filter != off 时按组过滤死组。
    reward_func = reward_func_from_config(config)
    return GRPOTrainer(
        model=config["model_name"],
        args=training_args,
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
    parser.add_argument("--smoke", action="store_true", help="≤100 step 冒烟：先验梯度流动")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(int(config["seed"]))

    try:
        import torch  # noqa: F401
        import trl  # noqa: F401
    except ImportError as e:
        print(f"[agentrl] 缺少训练依赖（{e}）。GPU 路径需安装 trl/peft/transformers/vllm。")
        return 1

    trainer = build_trainer(config, smoke=args.smoke)
    trainer.train()
    metrics_name = "metrics_smoke.csv" if args.smoke else "metrics.csv"
    metrics_path = Path(config["output_dir"]) / metrics_name
    write_metrics_csv(trainer.state.log_history, metrics_path)
    print(f"[agentrl] 完成，指标已写入 {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
