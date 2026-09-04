#!/usr/bin/env python3
"""用固定 Qwen tokenizer 验证长历史下的 512-token bounded 预算。

只下载/读取 tokenizer，不加载模型、不使用 GPU。
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

from agentrl.envs.compact_env import BOUNDED_ARMS
from agentrl.envs.sokoban_mini import SokobanMini
from agentrl.envs.tasks import (
    CountdownTask,
    SokobanTask,
    load_task_manifest,
    solve_countdown,
    solve_sokoban,
)
from agentrl.envs.tool_env import CountdownToolEnvironment, SokobanToolEnvironment
from agentrl.llm.local import tokenizer_fingerprint
from agentrl.llm.types import AssistantMessage, ToolCall
from agentrl.rollout.budget import TokenizerPromptCompressor

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "c89bee90d9f811437d9735454613c35b4a3c4dc8"


def _chat_ids(tokenizer, messages, tools) -> list[int]:
    encoded = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        add_generation_prompt=True,
        tokenize=True,
    )
    values = encoded.get("input_ids") if isinstance(encoded, Mapping) else encoded
    if not isinstance(values, list):
        raise TypeError("apply_chat_template 未返回可用 input_ids")
    return values


def _reference_completion_length(tokenizer, task: SokobanTask | CountdownTask) -> int:
    if isinstance(task, SokobanTask):
        environment = SokobanToolEnvironment(
            SokobanMini(verbose_obs=True, layout=task.layout)
        )
        witness = solve_sokoban(task.layout) or []
        actions: list[tuple[str, dict[str, object]]] = [
            ("move", {"action": action}) for action in witness
        ]
    else:
        environment = CountdownToolEnvironment(task.numbers, task.target)
        witness = solve_countdown(task.numbers, task.target) or []
        actions = []
        for action in witness:
            left, operator, right = action.split()
            actions.append(
                ("combine", {"i": int(left), "op": operator, "j": int(right)})
            )
    messages: list[dict[str, object]] = [
        {"role": "system", "content": environment.instruction},
        {"role": "user", "content": environment.reset()},
    ]
    tools = [spec.as_openai_tool() for spec in environment.tool_specs]
    prompt_tokens = len(_chat_ids(tokenizer, messages, tools))
    for name, arguments in actions:
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"type": "function", "function": {"name": name, "arguments": arguments}}
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "name": name,
                "content": environment._call_tool(name, arguments),
            }
        )
    return len(_chat_ids(tokenizer, messages, tools)) - prompt_tokens


def probe_reference_completion_budgets(tokenizer) -> dict[str, object]:
    root = Path(__file__).parents[1]
    task_sets = {
        "sokoban": [
            task
            for task in load_task_manifest(root / "data/tasks/v1/sokoban.jsonl")
            if isinstance(task, SokobanTask) and task.optimal_depth == 16
        ],
        "countdown": [
            task
            for task in load_task_manifest(root / "data/tasks/v1/countdown.jsonl")
            if isinstance(task, CountdownTask) and task.optimal_depth == 5
        ],
    }
    configured = {"sokoban": 4_096, "countdown": 1_024}
    report: dict[str, object] = {}
    for env, tasks in task_sets.items():
        lengths = [_reference_completion_length(tokenizer, task) for task in tasks]
        maximum = max(lengths)
        if maximum > configured[env]:
            raise ValueError(
                f"{env} 参考轨迹 {maximum} tokens 超过配置 {configured[env]}"
            )
        report[env] = {
            "tasks": len(lengths),
            "minimum": min(lengths),
            "maximum": maximum,
            "configured": configured[env],
            "margin": configured[env] - maximum,
        }
    return report


def probe_tokenizer(tokenizer, budget_tokens: int = 512, turns: int = 32) -> dict[str, object]:
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer 同时缺少 pad_token_id 与 eos_token_id")
        tokenizer.pad_token_id = tokenizer.eos_token_id
    environment = SokobanToolEnvironment()
    observation = environment.reset()
    messages: list[dict[str, object]] = [
        {"role": "system", "content": environment.instruction},
        {"role": "user", "content": observation},
    ]
    tools = [spec.as_openai_tool() for spec in environment.tool_specs]
    compressor = TokenizerPromptCompressor(tokenizer, budget_tokens)
    semantic_tokens: dict[str, list[int]] = {arm: [] for arm in BOUNDED_ARMS}
    tensor_tokens: dict[str, list[int]] = {arm: [] for arm in BOUNDED_ARMS}
    for turn in range(turns):
        for arm in BOUNDED_ARMS:
            prepared = compressor.prepare(
                messages,
                tools,
                arm,
                oracle_state=environment._oracle_state(),
            )
            semantic_tokens[arm].append(prepared.semantic_tokens)
            tensor_tokens[arm].append(prepared.tensor_tokens)
            if prepared.tensor_tokens != budget_tokens:
                raise ValueError(
                    f"arm={arm} turn={turn} tensor={prepared.tensor_tokens} != {budget_tokens}"
                )
            if "[PAD]" in str(prepared.messages):
                raise ValueError(f"arm={arm} turn={turn} 出现可见 [PAD]")
        call = ToolCall(id=f"probe-{turn}", name="move", arguments={"action": "U"})
        messages.append(AssistantMessage(tool_calls=(call,)).as_chat_message())
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "name": call.name,
                "content": environment._call_tool(call.name, call.arguments),
            }
        )
    flattened = [value for values in tensor_tokens.values() for value in values]
    return {
        "model": MODEL,
        "revision": REVISION,
        "tokenizer_hash": tokenizer_fingerprint(tokenizer),
        "turns": turns,
        "budget_tokens": budget_tokens,
        "max_diff": max(flattened) - min(flattened),
        "arms": {
            arm: {
                "semantic_min": min(semantic_tokens[arm]),
                "semantic_max": max(semantic_tokens[arm]),
                "tensor_min": min(tensor_tokens[arm]),
                "tensor_max": max(tensor_tokens[arm]),
            }
            for arm in BOUNDED_ARMS
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the pinned Qwen tokenizer budget")
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--turns", type=int, default=32)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    try:
        from transformers import AutoTokenizer
        from transformers.utils import get_json_schema

        tokenizer = AutoTokenizer.from_pretrained(
            MODEL,
            revision=REVISION,
            local_files_only=args.local_files_only,
        )
        report = probe_tokenizer(tokenizer, budget_tokens=args.budget, turns=args.turns)
        environments = (
            SokobanToolEnvironment(),
            CountdownToolEnvironment([1, 2], 3),
        )
        for environment in environments:
            method_name = environment.tool_specs[0].name
            generated = get_json_schema(getattr(environment, method_name))
            expected = environment.tool_specs[0].as_openai_tool()
            if generated != expected:
                raise ValueError(f"{method_name} 训练/评测 tool schema 不一致")
        report["tool_schema_match"] = True
        report["reference_completion_tokens"] = probe_reference_completion_budgets(
            tokenizer
        )
    except (ImportError, OSError, TypeError, ValueError) as error:
        print(f"[agentrl] tokenizer 预算验证失败：{error}")
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
