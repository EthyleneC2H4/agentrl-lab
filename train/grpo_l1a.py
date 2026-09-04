"""L1a Sokoban-mini GRPO 训练入口（Phase B，需 GPU；本地仅做参数校验）。

用法：
    uv run python train/grpo_l1a.py --config train/configs/sokoban_grpo.yaml --smoke
    uv run python train/grpo_l1a.py --config train/configs/sokoban_grpo.yaml

trl/torch/peft 全部延迟到 main() 内导入：库本体与测试保持零 torch 依赖。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from snr_reward import build_snr_reward_func, normalize_mode  # noqa: E402  纯逻辑，无重依赖

from agentrl.runtime import runtime_snapshot

SOKOBAN_ACTIONS = ["U", "D", "L", "R"]
V1_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
V1_MODEL_REVISION = "c89bee90d9f811437d9735454613c35b4a3c4dc8"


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
        "model_revision",
        "tokenizer_revision",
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
    if not str(config["model_name"]).strip():
        raise ValueError("model_name 不能为空")
    if not str(config["model_revision"]).strip() or not str(
        config["tokenizer_revision"]
    ).strip():
        raise ValueError("model_revision/tokenizer_revision 不能为空")
    if str(config["tokenizer_revision"]) != str(config["model_revision"]):
        raise ValueError("v1.0 要求 tokenizer_revision 与 model_revision 使用同一固定 revision")
    if str(config["model_name"]) != V1_MODEL_NAME:
        raise ValueError(f"v1.0 固定 model_name={V1_MODEL_NAME}")
    if str(config["model_revision"]) != V1_MODEL_REVISION:
        raise ValueError(f"v1.0 固定 model/tokenizer revision={V1_MODEL_REVISION}")
    generations = int(config["num_generations"])
    batch = int(config["generation_batch_size"])
    if generations < 1 or batch < 1 or batch % generations:
        raise ValueError("generation_batch_size 必须为 num_generations 的正整数倍")
    if generations != 8 or batch != 32:
        raise ValueError("v1.0 固定 num_generations=8 且 generation_batch_size=32（恰好 4 groups）")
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
    positive_fields = (
        "learning_rate",
        "max_steps",
        "per_device_train_batch_size",
        "max_completion_length",
    )
    if any(float(config[name]) <= 0 for name in positive_fields):
        raise ValueError(f"{positive_fields} 必须全为正数")
    if int(config.get("budget_tokens", 1)) < 1:
        raise ValueError("budget_tokens 必须 >=1")
    minimum_completion = {"sokoban": 4_096, "countdown": 1_024}[str(config["env"])]
    if int(config["max_completion_length"]) < minimum_completion:
        raise ValueError(
            f"{config['env']} max_completion_length 至少为 {minimum_completion}，"
            "否则无法容纳最深固定任务的多轮工具轨迹"
        )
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
        "temperature": float(config["temperature"]),
        "max_steps": 20 if smoke else int(config["max_steps"]),
        "logging_steps": int(config.get("logging_steps", 1)),
        "save_strategy": "steps",
        "save_steps": 10 if smoke else int(config.get("save_steps", 100)),
        "save_total_limit": int(config.get("save_total_limit", 3)),
        "report_to": config.get("report_to", "none"),
        "seed": int(config["seed"]),
        "bf16": True,
        "gradient_checkpointing": True,
        "use_vllm": False,
        "model_init_kwargs": {"revision": str(config["model_revision"])},
        "remove_unused_columns": False,
        "log_completions": True,
    }


def training_rows_from_manifest(
    path: str | Path, split: str, expected_env: str | None = None
) -> list[dict[str, object]]:
    from agentrl.envs.tasks import CountdownTask, SokobanTask, load_task_manifest
    from agentrl.envs.tool_env import COUNTDOWN_INSTRUCTION, SOKOBAN_INSTRUCTION

    if split not in {"train", "validation", "test"}:
        raise ValueError(f"未知 split: {split}")
    rows: list[dict[str, object]] = []
    for task in load_task_manifest(path):
        if task.split != split:
            continue
        task_env = "countdown" if isinstance(task, CountdownTask) else "sokoban"
        if expected_env is not None and task_env != expected_env:
            raise ValueError(
                f"task manifest 与训练 env 不匹配: expected={expected_env}, actual={task_env}"
            )
        common: dict[str, object] = {
            "task_id": task.task_id,
            "difficulty": task.difficulty,
            "optimal_depth": task.optimal_depth,
            "split": task.split,
        }
        if isinstance(task, CountdownTask):
            rows.append(
                {
                    "prompt": [
                        {"role": "system", "content": COUNTDOWN_INSTRUCTION},
                        {"role": "user", "content": ""},
                    ],
                    "numbers": list(task.numbers),
                    "target": task.target,
                    **common,
                }
            )
        elif isinstance(task, SokobanTask):
            rows.append(
                {
                    "prompt": [
                        {"role": "system", "content": SOKOBAN_INSTRUCTION},
                        {"role": "user", "content": ""},
                    ],
                    "layout": list(task.layout),
                    **common,
                }
            )
    if not rows:
        raise ValueError(f"manifest 中没有 split={split!r} 的任务")
    return rows


_METRIC_KEYS = (
    "step",
    "loss",
    "reward",
    "kl",
    "entropy",
    "snr/n_groups",
    "snr/n_kept",
    "snr/n_dropped",
    "snr/batch_snr",
    "snr/zero_variance_groups",
    "snr/advantage_std",
    "snr/zero_advantage_fraction",
    "snr/structured_call_fraction",
)


def write_metrics_csv(log_history: list[dict], path: str | Path) -> None:
    """本地 CSV 落盘（wandb 免费 tier 的离线备份，双写口径）。

    log_history 各行键不齐，只挑训练曲线必需列，缺失记空。
    """
    rows = [
        {key: entry.get(key, "") for key in _METRIC_KEYS}
        for entry in log_history
        if "step" in entry
    ]
    if not rows:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(_METRIC_KEYS))
        writer.writeheader()
        writer.writerows(rows)


class LocalMetricsCallback:
    """每次 on_log 增量落 JSONL，并刷新含 SNR 诊断的 CSV。"""

    def __init__(self, reward_func, csv_path: str | Path) -> None:
        self.reward_func = reward_func
        self.csv_path = Path(csv_path)
        self.jsonl_path = self.csv_path.with_suffix(".jsonl")

    def on_log(self, args, state, control, logs=None, **kwargs):
        del args, kwargs
        row = dict(logs or {})
        for name, value in getattr(self.reward_func, "last_stats", {}).items():
            row[f"snr/{name}"] = value
        if getattr(state, "log_history", None):
            state.log_history[-1].update(row)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with self.jsonl_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        write_metrics_csv(list(getattr(state, "log_history", [])), self.csv_path)
        return control


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _training_config_hash(config: dict, smoke: bool) -> str:
    stable = {key: value for key, value in config.items() if key != "resume_from_checkpoint"}
    stable["effective_max_steps"] = 20 if smoke else int(config["max_steps"])
    wire = json.dumps(stable, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(wire.encode()).hexdigest()


def _git_sha() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() or None if result.returncode == 0 else None


def _write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def prepare_training_run(config: dict, smoke: bool) -> Path:
    """创建不可覆盖 run manifest；resume 只能绑定同目录、同配置、同任务清单。"""
    validate_training_config(config)
    output_dir = Path(str(config["output_dir"]))
    manifest_path = output_dir / "run_manifest.json"
    config_hash = _training_config_hash(config, smoke)
    resume = config.get("resume_from_checkpoint")
    if resume:
        checkpoint = Path(str(resume))
        if not checkpoint.is_dir():
            raise ValueError(f"resume checkpoint 不存在: {checkpoint}")
        try:
            checkpoint.resolve().relative_to(output_dir.resolve())
        except ValueError as error:
            raise ValueError("resume checkpoint 必须属于同一 run 输出目录") from error
        if not manifest_path.is_file():
            raise ValueError("resume 缺少同一 run 的 run_manifest.json")
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if payload.get("config_hash") != config_hash:
            raise ValueError("resume 配置或任务 manifest 与原 run 不一致")
        if payload.get("task_manifest_sha256") != _file_sha256(config["task_manifest"]):
            raise ValueError("resume 时 task manifest 内容已改变")
        payload.update(
            {
                "status": "running",
                "resumed_at": datetime.now(UTC).isoformat(),
                "resume_from_checkpoint": str(checkpoint),
            }
        )
        _write_json_atomic(manifest_path, payload)
        return manifest_path
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"输出目录不可覆盖: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "status": "running",
        "started_at": datetime.now(UTC).isoformat(),
        "smoke": smoke,
        "config": {key: value for key, value in config.items() if key != "resume_from_checkpoint"},
        "config_hash": config_hash,
        "task_manifest_sha256": _file_sha256(config["task_manifest"]),
        "dependency_lock_sha256": _file_sha256(Path(__file__).parents[1] / "uv.lock"),
        "git_sha": _git_sha(),
        "runtime": runtime_snapshot(),
    }
    _write_json_atomic(manifest_path, payload)
    return manifest_path


def update_training_run(manifest_path: str | Path, status: str, extra: dict | None = None) -> None:
    if status not in {"running", "complete", "failed", "interrupted"}:
        raise ValueError(f"未知 run status: {status}")
    path = Path(manifest_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["status"] = status
    payload["updated_at"] = datetime.now(UTC).isoformat()
    if status in {"complete", "failed", "interrupted"}:
        payload["finished_at"] = payload["updated_at"]
    payload.update(extra or {})
    _write_json_atomic(path, payload)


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
    from transformers import AutoTokenizer, TrainerCallback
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
        config["task_manifest"],
        split=str(config.get("task_split", "train")),
        expected_env=str(config["env"]),
    )
    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name"], revision=str(config["tokenizer_revision"])
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer 同时缺少 pad_token_id 与 eos_token_id")
        tokenizer.pad_token_id = tokenizer.eos_token_id
    trainer = GRPOTrainer(
        model=config["model_name"],
        args=training_args,
        train_dataset=Dataset.from_list(rows),
        reward_funcs=[reward_func],
        environment_factory=environment_factory,
        peft_config=peft_config,
        processing_class=tokenizer,
    )
    metrics_name = "metrics_smoke.csv" if smoke else "metrics.csv"

    class _HFLocalMetricsCallback(LocalMetricsCallback, TrainerCallback):
        pass

    trainer.add_callback(
        _HFLocalMetricsCallback(reward_func, Path(config["output_dir"]) / metrics_name)
    )
    return trainer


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
            config["task_manifest"],
            split=str(config.get("task_split", "train")),
            expected_env=str(config["env"]),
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
        print(f"[agentrl] 缺少训练依赖（{e}）。请运行 uv sync --locked --group train。")
        return 1

    try:
        manifest_path = prepare_training_run(config, smoke=args.smoke)
    except (OSError, ValueError) as error:
        print(f"[agentrl] run 初始化失败：{error}")
        return 2
    try:
        update_training_run(
            manifest_path,
            "running",
            {"runtime": runtime_snapshot(include_accelerator=True)},
        )
        trainer = build_trainer(config, smoke=args.smoke)
        processing_class = getattr(trainer, "processing_class", None)
        if processing_class is not None:
            from agentrl.llm.local import tokenizer_fingerprint

            update_training_run(
                manifest_path,
                "running",
                {"tokenizer_hash": tokenizer_fingerprint(processing_class)},
            )
        trainer.train(resume_from_checkpoint=config.get("resume_from_checkpoint"))
        metrics_name = "metrics_smoke.csv" if args.smoke else "metrics.csv"
        metrics_path = Path(config["output_dir"]) / metrics_name
        write_metrics_csv(trainer.state.log_history, metrics_path)
        final_checkpoint = Path(config["output_dir"]) / "final-checkpoint"
        trainer.save_model(str(final_checkpoint))
        processing_class = getattr(trainer, "processing_class", None)
        if processing_class is not None and callable(
            getattr(processing_class, "save_pretrained", None)
        ):
            processing_class.save_pretrained(final_checkpoint)
        update_training_run(
            manifest_path,
            "complete",
            {"metrics": str(metrics_path), "final_checkpoint": str(final_checkpoint)},
        )
    except KeyboardInterrupt:
        update_training_run(manifest_path, "interrupted")
        print("[agentrl] 训练被中断；run 已标记 interrupted，可从同一 manifest 恢复")
        return 130
    except Exception as error:
        update_training_run(manifest_path, "failed", {"error": repr(error)})
        print(f"[agentrl] 训练失败，run 已标记 failed：{error}")
        return 1
    print(f"[agentrl] 完成，指标已写入 {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
