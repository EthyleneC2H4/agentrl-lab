from collections.abc import Sequence

import pytest

from agentrl.envs.sokoban_mini import SOLUTION
from agentrl.envs.tool_env import CountdownToolEnvironment, SokobanToolEnvironment
from agentrl.llm.local import GenerationUsage
from agentrl.llm.provider import ProviderError
from agentrl.llm.types import AssistantMessage, ToolCall
from agentrl.rollout.agent_loop import AgentLoop, AgentLoopError


class _SequenceBackend:
    def __init__(self, replies: Sequence[AssistantMessage | Exception]) -> None:
        self.replies = list(replies)
        self.message_snapshots: list[list[dict[str, object]]] = []
        self.tool_snapshots: list[list[dict[str, object]]] = []
        self.last_usage = GenerationUsage(0, 0, 0)

    def complete_message(self, messages, tools=None, **kwargs):
        del kwargs
        self.message_snapshots.append([dict(message) for message in messages])
        self.tool_snapshots.append(list(tools or []))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        self.last_usage = GenerationUsage(120 + len(self.message_snapshots), 512, 7)
        return reply


class _OracleAwareBackend(_SequenceBackend):
    def __init__(self, replies):
        super().__init__(replies)
        self.oracle_states = []

    def set_oracle_state(self, state):
        self.oracle_states.append(state)


def _move(action: str, call_id: str) -> AssistantMessage:
    return AssistantMessage(
        content=None,
        tool_calls=(ToolCall(id=call_id, name="move", arguments={"action": action}),),
    )


def test_agent_loop_keeps_full_tool_history_and_solves():
    backend = _SequenceBackend([_move(action, f"c{i}") for i, action in enumerate(SOLUTION)])
    result = AgentLoop(
        SokobanToolEnvironment(), backend, max_tool_iterations=10, infrastructure_retries=1
    ).run(seed=4)
    assert result.trajectory.total_reward == 1.0
    assert result.trajectory.metadata["solved"] is True
    assert result.trajectory.metadata["terminal_reason"] == "solved"
    assert len(result.trajectory.transitions) == len(SOLUTION)
    assert len(backend.message_snapshots[1]) == 4  # system,user,assistant tool-call,tool result
    assert backend.message_snapshots[1][-1]["role"] == "tool"
    assert backend.tool_snapshots[0][0]["function"]["name"] == "move"
    assert backend.tool_snapshots[0][0]["function"]["parameters"]["properties"]["action"][
        "enum"
    ] == ["U", "D", "L", "R"]
    assert backend.tool_snapshots[0][0]["function"]["return"]["type"] == "string"
    assert len(result.trajectory.messages) == 2 + 2 * len(SOLUTION)
    assert result.trajectory.messages[-2]["tool_calls"][0]["function"]["name"] == "move"
    assert result.trajectory.messages[-1]["role"] == "tool"
    assert [step.prompt_tokens for step in result.trajectory.transitions] == [
        121 + index for index in range(len(SOLUTION))
    ]
    assert all(step.completion_tokens == 7 for step in result.trajectory.transitions)
    assert result.trajectory.metadata["tensor_prompt_tokens"] == [512] * len(SOLUTION)


def test_agent_loop_refreshes_environment_truth_before_each_completion():
    backend = _OracleAwareBackend([_move("R", "a"), _move("R", "b")])
    AgentLoop(SokobanToolEnvironment(), backend, max_tool_iterations=2).run()
    assert len(backend.oracle_states) == 2
    assert all(
        "GRID" in state and "You are controlling" not in state
        for state in backend.oracle_states
    )
    assert backend.oracle_states[0] != backend.oracle_states[1]


def test_agent_loop_no_tool_call_is_model_failure_without_fallback():
    backend = _SequenceBackend([AssistantMessage(content="I cannot solve this.")])
    result = AgentLoop(SokobanToolEnvironment(), backend, max_tool_iterations=3).run()
    assert result.trajectory.total_reward == 0.0
    assert result.trajectory.transitions == []
    assert result.trajectory.metadata["terminal_reason"] == "no_tool_call"


def test_agent_loop_retries_infrastructure_once_with_identical_history():
    backend = _SequenceBackend([ProviderError("temporary"), _move("R", "c0")])
    result = AgentLoop(
        SokobanToolEnvironment(), backend, max_tool_iterations=1, infrastructure_retries=1
    ).run(seed=1)
    assert len(result.trajectory.transitions) == 1
    assert backend.message_snapshots[0] == backend.message_snapshots[1]


def test_agent_loop_repeated_infrastructure_error_invalidates_run():
    backend = _SequenceBackend([ProviderError("a"), ProviderError("b")])
    with pytest.raises(AgentLoopError, match="infrastructure"):
        AgentLoop(
            SokobanToolEnvironment(), backend, max_tool_iterations=2, infrastructure_retries=1
        ).run()


def test_agent_loop_rejects_unknown_or_multiple_tool_calls():
    unknown = AssistantMessage(
        tool_calls=(ToolCall(id="x", name="delete_all", arguments={}),)
    )
    result = AgentLoop(SokobanToolEnvironment(), _SequenceBackend([unknown])).run()
    assert result.trajectory.metadata["terminal_reason"] == "invalid_tool_call"

    multiple = AssistantMessage(
        tool_calls=(
            ToolCall(id="a", name="move", arguments={"action": "R"}),
            ToolCall(id="b", name="move", arguments={"action": "R"}),
        )
    )
    result = AgentLoop(SokobanToolEnvironment(), _SequenceBackend([multiple])).run()
    assert result.trajectory.metadata["terminal_reason"] == "multiple_tool_calls"


def test_agent_loop_marks_schema_valid_but_environment_invalid_arguments_as_model_failure():
    bad_move = AssistantMessage(
        tool_calls=(ToolCall(id="x", name="move", arguments={"action": "X"}),)
    )
    result = AgentLoop(SokobanToolEnvironment(), _SequenceBackend([bad_move])).run()
    assert result.trajectory.metadata["terminal_reason"] == "invalid_tool_call"
    assert result.trajectory.transitions[0].valid_action is False

    bad_math = AssistantMessage(
        tool_calls=(
            ToolCall(id="y", name="combine", arguments={"i": 0, "op": "//", "j": 1}),
        )
    )
    result = AgentLoop(
        CountdownToolEnvironment([8, 3], 5), _SequenceBackend([bad_math])
    ).run()
    assert result.trajectory.metadata["terminal_reason"] == "invalid_tool_call"
    assert result.trajectory.transitions[0].valid_action is False


def test_countdown_structured_loop_uses_same_agent_protocol():
    replies = [
        AssistantMessage(
            tool_calls=(
                ToolCall(id="a", name="combine", arguments={"i": 0, "op": "*", "j": 1}),
            )
        ),
        AssistantMessage(
            tool_calls=(
                ToolCall(id="b", name="combine", arguments={"i": 0, "op": "//", "j": 1}),
            )
        ),
    ]
    env = CountdownToolEnvironment([8, 4, 2], 16, reward_mode="outcome")
    result = AgentLoop(env, _SequenceBackend(replies), max_tool_iterations=3).run()
    assert result.trajectory.actions() == ["0 * 1", "0 // 1"]
    assert result.trajectory.total_reward == 1.0
    assert result.trajectory.metadata["solved"] is True


def test_verified_progress_is_bounded_and_rejects_legacy_reward_modes():
    env = CountdownToolEnvironment(
        [8, 4, 2], 16, reward_mode="outcome_plus_verified_progress"
    )
    env.reset()
    env.combine(0, "*", 1)
    assert env._outcome_reward() == 0.0
    assert env._training_reward() == pytest.approx(0.1)
    env.combine(0, "//", 1)
    assert env._training_reward() == pytest.approx(1.2)
    for legacy in ("turn", "mixed"):
        with pytest.raises(ValueError, match="已移除"):
            CountdownToolEnvironment([8, 4, 2], 16, reward_mode=legacy)
