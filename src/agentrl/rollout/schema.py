"""轨迹 JSONL 数据模型 —— 字段设计兼容未来 SFT 冷启动回流（一份两用）。"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class Transition(BaseModel):
    """单步转移。obs 存压缩后观测原文；tokens 记该步观测 token 数。"""

    obs: str
    action: str
    reward: float
    done: bool
    tokens: int = 0
    tool_name: str | None = None
    tool_arguments: dict[str, object] = Field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    valid_action: bool | None = None


class Trajectory(BaseModel):
    """一条完整轨迹。metadata 可携带 env 配置、压缩档位、策略版本等。"""

    schema_version: int = 2
    env_name: str
    task_id: str | None = None
    difficulty: str | None = None
    split: str | None = None
    seed: int | None = None
    transitions: list[Transition] = Field(default_factory=list)
    total_reward: float = 0.0
    total_obs_tokens: int = 0
    messages: list[dict[str, object]] = Field(default_factory=list)
    model_revision: str | None = None
    tokenizer_revision: str | None = None
    tokenizer_hash: str | None = None
    config_hash: str | None = None
    git_sha: str | None = None
    infrastructure_error: str | None = None
    metadata: dict[str, object] = Field(default_factory=dict)

    def actions(self) -> list[str]:
        return [t.action for t in self.transitions]

    def rewards(self) -> list[float]:
        return [t.reward for t in self.transitions]


def save_trajectories(trajs: list[Trajectory], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for t in trajs:
            f.write(t.model_dump_json() + "\n")


def load_trajectories(path: str | Path) -> list[Trajectory]:
    with Path(path).open(encoding="utf-8") as f:
        return [Trajectory.model_validate_json(line) for line in f if line.strip()]
