"""验证 20-step GPU smoke 的梯度、四组、checkpoint 与 resume 证据。"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def _resolve_artifact(manifest_path: Path, value: object) -> Path:
    path = Path(str(value or ""))
    if path.exists():
        return path
    candidate = manifest_path.parent / path.name
    return candidate if candidate.exists() else path


def _number(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "").strip()
    return float(value) if value else None


def validate_smoke_manifest(manifest_path: Path) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest.get("smoke") is not True:
        raise ValueError("smoke run manifest 必须为 complete 且 smoke=true")
    if not manifest.get("resumed_at") or not manifest.get("resume_from_checkpoint"):
        raise ValueError("缺少同一 run 的 resume 验证证据")
    resume_checkpoint = _resolve_artifact(manifest_path, manifest["resume_from_checkpoint"])
    if not resume_checkpoint.is_dir():
        raise ValueError("resume checkpoint 不存在")
    final_checkpoint = _resolve_artifact(manifest_path, manifest.get("final_checkpoint"))
    if not final_checkpoint.is_dir():
        raise ValueError("final checkpoint 不存在")
    metrics_path = _resolve_artifact(manifest_path, manifest.get("metrics"))
    if not metrics_path.is_file():
        raise ValueError("smoke metrics.csv 不存在")
    with metrics_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("smoke metrics 为空")
    steps = [int(float(row["step"])) for row in rows if row.get("step")]
    losses = [value for row in rows if (value := _number(row, "loss")) is not None]
    finite_loss = bool(losses) and all(math.isfinite(value) for value in losses)
    four_groups = any((_number(row, "snr/n_groups") or 0) >= 4 for row in rows)
    kept_groups = any((_number(row, "snr/n_kept") or 0) > 0 for row in rows)
    nonzero_advantage = any(
        (_number(row, "snr/advantage_std") or 0) > 0 for row in rows
    )
    structured_calls = any(
        (_number(row, "snr/structured_call_fraction") or 0) > 0 for row in rows
    )
    reward_variance = any(
        (_number(row, "snr/zero_variance_groups") or 0)
        < (_number(row, "snr/n_groups") or 0)
        for row in rows
    )
    report = {
        "last_step": max(steps) if steps else 0,
        "finite_loss": finite_loss,
        "four_groups": four_groups,
        "reward_variance": reward_variance,
        "nonzero_advantage": nonzero_advantage,
        "structured_calls": structured_calls,
        "kept_groups": kept_groups,
        "checkpoint": True,
        "resume": True,
    }
    failures = [
        name
        for name, passed in report.items()
        if name != "last_step" and passed is not True
    ]
    if report["last_step"] < 20:
        failures.append("20 optimizer steps")
    if failures:
        raise ValueError(f"smoke gate 未通过: {', '.join(failures)}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a completed AgentRL GPU smoke run")
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        report = validate_smoke_manifest(args.manifest)
    except (OSError, TypeError, ValueError) as error:
        print(f"[agentrl] smoke 验收失败：{error}")
        return 2
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
