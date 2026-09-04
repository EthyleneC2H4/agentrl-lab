"""本地 checkpoint 正式五臂评测入口；validate-only 不加载模型。"""

from __future__ import annotations

import argparse
from pathlib import Path

from agentrl.evaluation.runner import EvaluationConfig, EvaluationRunInvalid, EvaluationRunner


def load_evaluation_config(path: str | Path) -> EvaluationConfig:
    import yaml

    with Path(path).open(encoding="utf-8") as stream:
        payload = dict(yaml.safe_load(stream))
    for key in ("checkpoint", "task_manifest", "output_dir"):
        if key in payload:
            payload[key] = Path(str(payload[key]))
    if "arms" in payload:
        payload["arms"] = tuple(str(arm) for arm in payload["arms"])
    return EvaluationConfig(**payload)


def main() -> int:
    parser = argparse.ArgumentParser(description="AgentRL-Lab local checkpoint evaluation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    try:
        config = load_evaluation_config(args.config)
        config.validate(require_checkpoint=not args.validate_only)
        tasks = config.load_tasks()
    except (OSError, TypeError, ValueError) as error:
        print(f"[agentrl] 评测预检失败：{error}")
        return 2
    if args.validate_only:
        print(
            f"[agentrl] 评测配置与 {len(tasks)} 个 {config.split} 任务通过"
            "（未检查 checkpoint，未加载模型）"
        )
        return 0
    try:
        result = EvaluationRunner(config).run()
    except EvaluationRunInvalid as error:
        print(f"[agentrl] 评测失效：{error}")
        return 1
    print(
        f"[agentrl] 评测完成：{len(result.records)} 条配对记录，"
        f"产物位于 {config.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
