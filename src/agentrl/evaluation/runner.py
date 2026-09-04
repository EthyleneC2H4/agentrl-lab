"""本地 checkpoint 的严格五臂、逐任务配对评测运行器。"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

from agentrl.analysis.diagnostics import echo_trap_ratio
from agentrl.envs.compact_env import BOUNDED_ARMS, SCAN_ARMS
from agentrl.envs.sokoban_mini import SokobanMini
from agentrl.envs.tasks import CountdownTask, SokobanTask, Task, load_task_manifest
from agentrl.envs.tool_env import CountdownToolEnvironment, SokobanToolEnvironment
from agentrl.llm.local import LocalHFBackend
from agentrl.rollout.agent_loop import AgentLoop, AgentLoopError, StructuredBackend
from agentrl.rollout.schema import Trajectory
from agentrl.runtime import runtime_snapshot


class EvaluationRunInvalid(RuntimeError):
    """基础设施失败使整次正式评测不可进入结果。"""


@dataclass
class EvaluationConfig:
    env: str
    checkpoint: Path
    model_revision: str
    tokenizer_revision: str
    task_manifest: Path
    output_dir: Path
    train_seed: int
    condition: str = "unspecified"
    arms: tuple[str, ...] = SCAN_ARMS
    split: str = "test"
    budget_tokens: int = 512
    max_tool_iterations: int = 32
    infrastructure_retries: int = 1
    require_complete_test_set: bool = True

    def validate(self, *, require_checkpoint: bool = True) -> None:
        if self.env not in {"sokoban", "countdown"}:
            raise ValueError("env 必须是 sokoban 或 countdown")
        if self.split not in {"validation", "test"}:
            raise ValueError("评测 split 只允许 validation 或 test")
        if require_checkpoint and not self.checkpoint.is_dir():
            raise ValueError(f"本地 checkpoint 不存在: {self.checkpoint}")
        if not self.task_manifest.is_file():
            raise ValueError(f"task manifest 不存在: {self.task_manifest}")
        if not self.model_revision or not self.tokenizer_revision:
            raise ValueError("必须记录 model_revision 与 tokenizer_revision")
        if not self.arms or len(set(self.arms)) != len(self.arms):
            raise ValueError("arms 不能为空或重复")
        unknown = set(self.arms) - set(SCAN_ARMS)
        if unknown:
            raise ValueError(f"未知 arm: {sorted(unknown)}")
        if self.budget_tokens < 1 or self.max_tool_iterations < 1:
            raise ValueError("budget_tokens/max_tool_iterations 必须 >=1")
        if self.infrastructure_retries != 1:
            raise ValueError("v1.0 正式评测固定基础设施重试一次")
        if self.require_complete_test_set and self.condition == "unspecified":
            raise ValueError("正式评测必须提供 condition")
        if self.require_complete_test_set and self.split == "test" and self.arms != SCAN_ARMS:
            raise ValueError(f"正式评测必须包含固定五臂且顺序为 {SCAN_ARMS}")
        if self.output_dir.exists() and any(self.output_dir.iterdir()):
            raise ValueError(f"输出目录不可覆盖: {self.output_dir}")

    def load_tasks(self) -> list[Task]:
        tasks = [
            task
            for task in load_task_manifest(self.task_manifest)
            if task.split == self.split
        ]
        expected_type = SokobanTask if self.env == "sokoban" else CountdownTask
        if any(not isinstance(task, expected_type) for task in tasks):
            raise ValueError("task manifest 与 env 不匹配")
        if not tasks:
            raise ValueError(f"manifest 没有 {self.split} 任务")
        if self.require_complete_test_set:
            counts = Counter(task.difficulty for task in tasks)
            if counts != {"easy": 100, "medium": 100, "hard": 100}:
                raise ValueError(f"正式评测要求每个难度恰好 100 个任务；当前 {dict(counts)}")
        return tasks

    def as_json(self) -> dict[str, object]:
        payload = asdict(self)
        for key in ("checkpoint", "task_manifest", "output_dir"):
            payload[key] = str(payload[key])
        payload["arms"] = list(self.arms)
        return payload


@dataclass(frozen=True)
class EvaluationResult:
    manifest: dict[str, object]
    records: list[dict[str, object]]


BackendFactory = Callable[[str], StructuredBackend]


class _SharedLocalBackendFactory:
    def __init__(self, config: EvaluationConfig) -> None:
        self.config = config
        self._model: object | None = None
        self._tokenizer: object | None = None

    def __call__(self, arm: str) -> LocalHFBackend:
        if self._model is None or self._tokenizer is None:
            loaded = LocalHFBackend.from_checkpoint(
                str(self.config.checkpoint),
                arm=arm,
                budget_tokens=self.config.budget_tokens,
                model_revision=self.config.model_revision,
                tokenizer_revision=self.config.tokenizer_revision,
            )
            self._model, self._tokenizer = loaded.model, loaded.tokenizer
            return loaded
        return LocalHFBackend(
            model=self._model,
            tokenizer=self._tokenizer,  # type: ignore[arg-type]
            arm=arm,
            budget_tokens=self.config.budget_tokens,
            model_revision=self.config.model_revision,
            tokenizer_revision=self.config.tokenizer_revision,
        )


class EvaluationRunner:
    def __init__(
        self,
        config: EvaluationConfig,
        backend_factory: BackendFactory | None = None,
    ) -> None:
        self.config = config
        self.backend_factory = backend_factory or _SharedLocalBackendFactory(config)

    def run(self) -> EvaluationResult:
        self.config.validate()
        tasks = self.config.load_tasks()
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        trajectory_path = self.config.output_dir / "trajectories.jsonl"
        config_payload = self.config.as_json()
        config_hash = _canonical_hash(config_payload)
        git_sha = _git_sha()
        lock_path = Path(__file__).parents[3] / "uv.lock"
        manifest: dict[str, object] = {
            "schema_version": 1,
            "status": "running",
            "started_at": _now(),
            "config": config_payload,
            "config_hash": config_hash,
            "git_sha": git_sha,
            "task_manifest_sha256": _file_sha256(self.config.task_manifest),
            "dependency_lock_sha256": (
                _file_sha256(lock_path) if lock_path.is_file() else None
            ),
            "runtime": runtime_snapshot(include_accelerator=True),
            "arm_orders": [],
            "records": 0,
        }
        _write_json_atomic(self.config.output_dir / "run_manifest.json", manifest)
        records: list[dict[str, object]] = []
        trajectories: list[Trajectory] = []
        try:
            for task_index, task in enumerate(tasks):
                arm_order = _rotated_arms(self.config.arms, task_index + self.config.train_seed)
                arm_orders = manifest["arm_orders"]
                if isinstance(arm_orders, list):
                    arm_orders.append(list(arm_order))
                for arm in arm_order:
                    backend = self.backend_factory(arm)
                    environment = _environment_for_task(task)
                    try:
                        trajectory = AgentLoop(
                            environment,
                            backend,
                            max_tool_iterations=self.config.max_tool_iterations,
                            infrastructure_retries=self.config.infrastructure_retries,
                        ).run(seed=self.config.train_seed).trajectory
                    except AgentLoopError as error:
                        raise EvaluationRunInvalid(
                            f"基础设施错误使 run 失效: task={task.task_id}, arm={arm}: {error}"
                        ) from error
                    trajectory.task_id = task.task_id
                    trajectory.difficulty = task.difficulty
                    trajectory.split = task.split
                    trajectory.config_hash = config_hash
                    trajectory.git_sha = git_sha
                    trajectory.metadata.update(
                        {"arm": arm, "optimal_depth": task.optimal_depth, "task_index": task_index}
                    )
                    record = _trajectory_record(
                        trajectory, arm, self.config.train_seed, self.config.condition
                    )
                    if arm in BOUNDED_ARMS and (
                        record["tensor_tokens_min"] != self.config.budget_tokens
                        or record["tensor_tokens_max"] != self.config.budget_tokens
                    ):
                        raise EvaluationRunInvalid(
                            f"bounded arm 未满足固定 {self.config.budget_tokens} tensor tokens: "
                            f"task={task.task_id}, arm={arm}"
                        )
                    trajectories.append(trajectory)
                    records.append(record)
                    with trajectory_path.open("a", encoding="utf-8") as stream:
                        stream.write(trajectory.model_dump_json() + "\n")
                    manifest["records"] = len(records)
                    _write_json_atomic(self.config.output_dir / "run_manifest.json", manifest)
        except Exception as error:
            invalid = (
                error
                if isinstance(error, EvaluationRunInvalid)
                else EvaluationRunInvalid(f"评测运行时错误: {error}")
            )
            manifest.update(
                {"status": "invalid", "finished_at": _now(), "error": str(invalid)}
            )
            _write_json_atomic(self.config.output_dir / "run_manifest.json", manifest)
            if invalid is error:
                raise
            raise invalid from error

        _add_cost_comparisons(records)
        aggregate = _aggregate(records, trajectories)
        _write_records_csv(self.config.output_dir / "records.csv", records)
        _write_json_atomic(self.config.output_dir / "aggregate.json", aggregate)
        tokenizer_hashes = sorted(
            {trajectory.tokenizer_hash for trajectory in trajectories if trajectory.tokenizer_hash}
        )
        manifest.update(
            {
                "status": "complete",
                "finished_at": _now(),
                "records": len(records),
                "tokenizer_hashes": tokenizer_hashes,
            }
        )
        _write_json_atomic(self.config.output_dir / "run_manifest.json", manifest)
        return EvaluationResult(manifest=manifest, records=records)


def _environment_for_task(task: Task):
    if isinstance(task, SokobanTask):
        return SokobanToolEnvironment(SokobanMini(verbose_obs=True, layout=task.layout))
    return CountdownToolEnvironment(list(task.numbers), task.target, reward_mode="outcome")


def _rotated_arms(arms: tuple[str, ...], offset: int) -> tuple[str, ...]:
    shift = offset % len(arms)
    return (*arms[shift:], *arms[:shift])


def _trajectory_record(
    trajectory: Trajectory, arm: str, train_seed: int, condition: str
) -> dict[str, object]:
    tensor_tokens = trajectory.metadata.get("tensor_prompt_tokens", [])
    tensor_values = (
        [int(value) for value in tensor_tokens]
        if isinstance(tensor_tokens, list)
        else []
    )
    prompt_values = trajectory.metadata.get("prompt_tokens", [])
    prompts = [int(value) for value in prompt_values] if isinstance(prompt_values, list) else []
    completion_values = trajectory.metadata.get("completion_tokens", [])
    completions = (
        [int(value) for value in completion_values]
        if isinstance(completion_values, list)
        else []
    )
    facts_total = int(trajectory.metadata.get("state_facts_total", 0))
    facts_kept = int(trajectory.metadata.get("state_facts_kept", 0))
    return {
        "env": trajectory.env_name,
        "task_id": trajectory.task_id,
        "difficulty": trajectory.difficulty,
        "split": trajectory.split,
        "train_seed": train_seed,
        "condition": condition,
        "arm": arm,
        "success": bool(trajectory.metadata.get("solved", False)),
        "steps": len(trajectory.transitions),
        "prompt_tokens": sum(prompts),
        "completion_tokens": sum(completions),
        "tensor_tokens_min": min(tensor_values) if tensor_values else 0,
        "tensor_tokens_max": max(tensor_values) if tensor_values else 0,
        "terminal_reason": trajectory.metadata.get("terminal_reason", "unknown"),
        "state_fact_survival_rate": facts_kept / facts_total if facts_total else 0.0,
        "compression_rate_vs_off": 0.0,
    }


def _add_cost_comparisons(records: list[dict[str, object]]) -> None:
    off_costs = {
        (record["train_seed"], record["task_id"]): int(record["prompt_tokens"])
        for record in records
        if record["arm"] == "off"
    }
    for record in records:
        off = off_costs.get((record["train_seed"], record["task_id"]), 0)
        current = int(record["prompt_tokens"])
        record["compression_rate_vs_off"] = 1.0 - current / off if off else 0.0


def _aggregate(
    records: list[dict[str, object]], trajectories: list[Trajectory]
) -> dict[str, object]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    by_arm_trajectories: dict[str, list[Trajectory]] = defaultdict(list)
    for record, trajectory in zip(records, trajectories):
        grouped[(str(record["arm"]), str(record["difficulty"]))].append(record)
        by_arm_trajectories[str(record["arm"])].append(trajectory)
    arms: dict[str, object] = {}
    for (arm, difficulty), rows in sorted(grouped.items()):
        arm_payload = arms.setdefault(arm, {"by_difficulty": {}})
        assert isinstance(arm_payload, dict)
        by_difficulty = arm_payload["by_difficulty"]
        assert isinstance(by_difficulty, dict)
        by_difficulty[difficulty] = {
            "episodes": len(rows),
            "success_rate": fmean(float(row["success"]) for row in rows),
            "mean_steps": fmean(float(row["steps"]) for row in rows),
            "mean_prompt_tokens": fmean(float(row["prompt_tokens"]) for row in rows),
        }
    for arm, payload in arms.items():
        assert isinstance(payload, dict)
        rows = [record for record in records if record["arm"] == arm]
        payload.update(
            {
                "episodes": len(rows),
                "success_rate": fmean(float(row["success"]) for row in rows),
                "echo_trap_ratio": echo_trap_ratio(by_arm_trajectories[arm]),
                "mean_state_fact_survival_rate": fmean(
                    float(row["state_fact_survival_rate"]) for row in rows
                ),
                "mean_compression_rate_vs_off": fmean(
                    float(row["compression_rate_vs_off"]) for row in rows
                ),
            }
        )
    bounded_tensors = [
        int(record["tensor_tokens_max"])
        for record in records
        if record["arm"] in BOUNDED_ARMS and int(record["tensor_tokens_max"]) > 0
    ]
    return {
        "schema_version": 1,
        "arms": arms,
        "bounded_tensor_budget": {
            "min": min(bounded_tensors) if bounded_tensors else 0,
            "max": max(bounded_tensors) if bounded_tensors else 0,
            "max_diff": (max(bounded_tensors) - min(bounded_tensors)) if bounded_tensors else 0,
        },
        "semantics": {
            "oracle": "upper_bound_only",
            "off": "unbounded_cost_reference_only",
        },
    }


def _write_records_csv(path: Path, records: list[dict[str, object]]) -> None:
    if not records:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _canonical_hash(payload: dict[str, object]) -> str:
    wire = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(wire.encode()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_sha() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() or None if result.returncode == 0 else None


def _now() -> str:
    return datetime.now(UTC).isoformat()
