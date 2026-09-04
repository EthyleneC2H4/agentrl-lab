"""结构化多轮工具调用运行时。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol

from agentrl.llm.provider import ProviderError
from agentrl.llm.types import AssistantMessage, ToolSpec

from .schema import Trajectory, Transition


class StructuredBackend(Protocol):
    def complete_message(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]] | None = None,
        **kwargs,
    ) -> AssistantMessage: ...


class StructuredEnvironment(Protocol):
    name: str
    instruction: str
    tool_specs: tuple[ToolSpec, ...]

    @property
    def done(self) -> bool: ...

    @property
    def solved(self) -> bool: ...

    def reset(self, seed: int | None = None, **kwargs) -> str: ...

    def _call_tool(self, name: str, arguments: dict[str, object]) -> str: ...

    def _outcome_reward(self) -> float: ...

    def _oracle_state(self) -> str: ...


class AgentLoopError(RuntimeError):
    """正式 rollout 的基础设施错误；该 run 不得计入实验。"""


@dataclass(frozen=True)
class AgentLoopResult:
    trajectory: Trajectory


class AgentLoop:
    def __init__(
        self,
        environment: StructuredEnvironment,
        backend: StructuredBackend,
        max_tool_iterations: int = 32,
        infrastructure_retries: int = 1,
    ) -> None:
        self.environment = environment
        self.backend = backend
        self.max_tool_iterations = max_tool_iterations
        self.infrastructure_retries = infrastructure_retries
        if max_tool_iterations < 1:
            raise ValueError("max_tool_iterations 必须 >=1")
        if infrastructure_retries < 0:
            raise ValueError("infrastructure_retries 必须 >=0")

    def run(self, seed: int | None = None) -> AgentLoopResult:
        obs = self.environment.reset(seed=seed)
        messages: list[dict[str, object]] = [
            {"role": "system", "content": self.environment.instruction},
            {"role": "user", "content": obs},
        ]
        tools = [spec.as_openai_tool() for spec in self.environment.tool_specs]
        trajectory = Trajectory(env_name=self.environment.name, seed=seed)
        trajectory.model_revision = getattr(self.backend, "model_revision", None)
        trajectory.tokenizer_revision = getattr(self.backend, "tokenizer_revision", None)
        trajectory.tokenizer_hash = getattr(self.backend, "tokenizer_hash", None)
        trajectory.metadata["tensor_prompt_tokens"] = []
        trajectory.metadata["prompt_tokens"] = []
        trajectory.metadata["completion_tokens"] = []
        trajectory.metadata["state_facts_total"] = 0
        trajectory.metadata["state_facts_kept"] = 0

        for turn in range(self.max_tool_iterations):
            set_oracle_state = getattr(self.backend, "set_oracle_state", None)
            if callable(set_oracle_state):
                set_oracle_state(self.environment._oracle_state())
            assistant = self._complete(messages, tools, seed)
            usage = getattr(self.backend, "last_usage", None)
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0))
            tensor_tokens = int(getattr(usage, "tensor_tokens", prompt_tokens))
            completion_tokens = int(getattr(usage, "completion_tokens", 0))
            facts_total = int(getattr(usage, "state_facts_total", 0))
            facts_kept = int(getattr(usage, "state_facts_kept", 0))
            trajectory.metadata["state_facts_total"] = (
                int(trajectory.metadata["state_facts_total"]) + facts_total
            )
            trajectory.metadata["state_facts_kept"] = (
                int(trajectory.metadata["state_facts_kept"]) + facts_kept
            )
            tensor_history = trajectory.metadata["tensor_prompt_tokens"]
            if isinstance(tensor_history, list):
                tensor_history.append(tensor_tokens)
            prompt_history = trajectory.metadata["prompt_tokens"]
            if isinstance(prompt_history, list):
                prompt_history.append(prompt_tokens)
            completion_history = trajectory.metadata["completion_tokens"]
            if isinstance(completion_history, list):
                completion_history.append(completion_tokens)
            messages.append(assistant.as_chat_message())
            calls = assistant.tool_calls
            if not calls:
                trajectory.metadata["terminal_reason"] = "no_tool_call"
                break
            if len(calls) != 1:
                trajectory.metadata["terminal_reason"] = "multiple_tool_calls"
                break
            call = calls[0]
            try:
                tool_obs = self.environment._call_tool(call.name, call.arguments)
            except (TypeError, ValueError) as error:
                trajectory.transitions.append(
                    Transition(
                        obs=obs,
                        action=self._action_text(call.name, call.arguments),
                        reward=0.0,
                        done=True,
                        tool_name=call.name,
                        tool_arguments=call.arguments,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        valid_action=False,
                    )
                )
                trajectory.metadata["terminal_reason"] = "invalid_tool_call"
                trajectory.metadata["tool_error"] = str(error)
                break
            reward = self.environment._outcome_reward()
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": tool_obs,
                }
            )
            trajectory.transitions.append(
                Transition(
                    obs=obs,
                    action=self._action_text(call.name, call.arguments),
                    reward=reward,
                    done=self.environment.done,
                    tool_name=call.name,
                    tool_arguments=call.arguments,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    valid_action=True,
                )
            )
            trajectory.total_reward += reward
            obs = tool_obs
            if self.environment.done:
                trajectory.metadata["terminal_reason"] = (
                    "solved" if self.environment.solved else "environment_done"
                )
                break
        else:
            trajectory.metadata["terminal_reason"] = "tool_limit"
            trajectory.metadata["truncated"] = True

        trajectory.metadata["steps"] = len(trajectory.transitions)
        trajectory.metadata["solved"] = self.environment.solved
        trajectory.messages = messages
        return AgentLoopResult(trajectory=trajectory)

    def _complete(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]],
        seed: int | None,
    ) -> AssistantMessage:
        last_error: ProviderError | None = None
        for _attempt in range(self.infrastructure_retries + 1):
            try:
                return self.backend.complete_message(
                    messages,
                    tools=tools,
                    temperature=0.0,
                    max_tokens=32,
                    seed=seed,
                )
            except ProviderError as error:
                last_error = error
        raise AgentLoopError(f"infrastructure failure: {last_error}") from last_error

    @staticmethod
    def _action_text(name: str, arguments: dict[str, object]) -> str:
        if name == "move" and isinstance(arguments.get("action"), str):
            return str(arguments["action"])
        if name == "combine" and set(arguments) >= {"i", "op", "j"}:
            return f"{arguments['i']} {arguments['op']} {arguments['j']}"
        return f"{name}({json.dumps(arguments, ensure_ascii=False, sort_keys=True)})"
