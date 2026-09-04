"""模型 tokenizer 口径的完整 prompt 预算与 attention-mask padding。"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from agentrl.envs.compact_env import ANCHOR_PREFIXES, SCAN_ARMS


class ChatTokenizer(Protocol):
    pad_token_id: int | None

    def apply_chat_template(
        self,
        conversation: list[dict[str, object]],
        tools: list[dict[str, object]] | None = None,
        **kwargs,
    ) -> object: ...

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str: ...


class PromptBudgetError(ValueError):
    """完整语义 prompt 超出固定模型预算。"""


@dataclass(frozen=True)
class PackedPrompt:
    input_ids: list[int]
    attention_mask: list[int]
    semantic_tokens: int
    budget_tokens: int


@dataclass(frozen=True)
class PreparedPrompt:
    """已按实验臂处理、可直接送入模型的 prompt。"""

    messages: list[dict[str, object]]
    input_ids: list[int]
    attention_mask: list[int]
    semantic_tokens: int
    tensor_tokens: int
    budget_tokens: int | None
    arm: str


class PromptBudgeter:
    """对 chat template + tools 的完整输入计数，并做不可见左 padding。"""

    def __init__(self, tokenizer: ChatTokenizer, budget_tokens: int = 512) -> None:
        if budget_tokens < 1:
            raise ValueError(f"budget_tokens 必须 >=1（当前 {budget_tokens}）")
        if tokenizer.pad_token_id is None:
            raise ValueError("tokenizer.pad_token_id 未设置")
        self.tokenizer = tokenizer
        self.budget_tokens = budget_tokens

    def encode(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]] | None = None,
    ) -> list[int]:
        encoded = self.tokenizer.apply_chat_template(
            messages,
            tools=tools or [],
            add_generation_prompt=True,
            tokenize=True,
        )
        ids = encoded.get("input_ids") if isinstance(encoded, Mapping) else encoded
        if not isinstance(ids, list) or not all(isinstance(token, int) for token in ids):
            raise TypeError(
                "tokenizer.apply_chat_template 必须返回 list[int] 或含 input_ids 的映射"
            )
        return ids

    def count(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]] | None = None,
    ) -> int:
        return len(self.encode(messages, tools))

    def pack(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]] | None = None,
    ) -> PackedPrompt:
        ids = self.encode(messages, tools)
        semantic_tokens = len(ids)
        if semantic_tokens > self.budget_tokens:
            raise PromptBudgetError(
                f"完整 prompt={semantic_tokens} tokens 超过预算 {self.budget_tokens}"
            )
        padding = self.budget_tokens - semantic_tokens
        pad_id = int(self.tokenizer.pad_token_id)  # 构造期已保证非 None
        return PackedPrompt(
            input_ids=[pad_id] * padding + ids,
            attention_mask=[0] * padding + [1] * semantic_tokens,
            semantic_tokens=semantic_tokens,
            budget_tokens=self.budget_tokens,
        )


_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_GRID_CHARS = frozenset("# @$.*+")


def _normalize_line(line: str) -> str:
    return _MULTI_SPACE_RE.sub(" ", line).rstrip()


def _is_grid_row(line: str) -> bool:
    stripped = line.rstrip("\n")
    return bool(stripped) and "#" in stripped and set(stripped) <= _GRID_CHARS


def _split_information(text: str) -> tuple[str, str]:
    """返回当前状态锚点与其余信息；GRID 始终作为完整块保留。"""
    lines = text.splitlines()
    anchors: list[str] = []
    priority: list[str] = []
    ordinary: list[str] = []
    in_grid = False
    for raw in lines:
        line = raw.rstrip()
        if line.startswith("GRID"):
            anchors.append(line)
            in_grid = True
            continue
        if in_grid and _is_grid_row(line):
            anchors.append(line)
            continue
        in_grid = False
        normalized = _normalize_line(line)
        if not normalized:
            continue
        if normalized.startswith(ANCHOR_PREFIXES):
            anchors.append(normalized)
        elif normalized.startswith(
            ("ACTION_HISTORY", "ILLEGAL", "LAST_ACTION", "SOLVED", "DONE")
        ):
            priority.append(normalized)
        else:
            ordinary.append(normalized)
    return "\n".join(anchors), "\n".join(priority + ordinary)


class TokenizerPromptCompressor:
    """按真实 tokenizer 压缩完整 chat template，并用 attention mask 对齐预算。"""

    def __init__(self, tokenizer: ChatTokenizer, budget_tokens: int = 512) -> None:
        self.tokenizer = tokenizer
        self.budgeter = PromptBudgeter(tokenizer, budget_tokens)
        self.budget_tokens = budget_tokens

    def prepare(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]] | None,
        arm: str,
        oracle_state: str | None = None,
    ) -> PreparedPrompt:
        if arm not in SCAN_ARMS:
            raise ValueError(f"未知压缩模式 {arm!r}，可选 {SCAN_ARMS}")
        prepared = copy.deepcopy(messages)
        tool_schema = copy.deepcopy(tools or [])
        if arm == "off":
            ids = self.budgeter.encode(prepared, tool_schema)
            return PreparedPrompt(
                messages=prepared,
                input_ids=ids,
                attention_mask=[1] * len(ids),
                semantic_tokens=len(ids),
                tensor_tokens=len(ids),
                budget_tokens=None,
                arm=arm,
            )

        prepared = self._collapse_tool_history(prepared)

        slots = self._compressible_slots(prepared)
        if arm in {"structured", "oracle"}:
            self._prepare_informed_base(prepared, slots, arm, oracle_state)
            error_label = "不可压缩锚点"
        else:
            for index, _text in slots:
                prepared[index]["content"] = ""
            error_label = "不可压缩 chat template"

        if self.budgeter.count(prepared, tool_schema) > self.budget_tokens:
            raise PromptBudgetError(
                f"{error_label}超过预算 {self.budget_tokens}；请提高模型输入预算"
            )

        # 最新状态优先；动作账本和当前状态共同竞争剩余语义预算。
        for index, original in reversed(slots):
            base = str(prepared[index].get("content", ""))
            optional = self._optional_text(original, arm, base)
            if not optional:
                continue
            prepared[index]["content"] = self._largest_fitting_content(
                prepared, tool_schema, index, base, optional, arm
            )

        packed = self.budgeter.pack(prepared, tool_schema)
        return PreparedPrompt(
            messages=prepared,
            input_ids=packed.input_ids,
            attention_mask=packed.attention_mask,
            semantic_tokens=packed.semantic_tokens,
            tensor_tokens=len(packed.input_ids),
            budget_tokens=packed.budget_tokens,
            arm=arm,
        )

    @staticmethod
    def _collapse_tool_history(
        messages: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        """保留全部动作序列与最新状态，移除重复的 tool-call 消息封装。

        AgentLoop 与 Trajectory 仍保留原始完整历史；本变换只作用于四个 bounded
        模型输入，且所有臂使用同一动作账本，避免消息封装开销成为额外变量。
        """
        if len(messages) <= 2:
            return messages
        system_messages = [
            copy.deepcopy(message) for message in messages if message.get("role") == "system"
        ]
        latest_state = ""
        actions: list[str] = []
        for message in messages:
            role = message.get("role")
            content = message.get("content")
            if role in {"user", "tool"} and isinstance(content, str):
                latest_state = content
            if role != "assistant":
                continue
            calls = message.get("tool_calls")
            if not isinstance(calls, list):
                continue
            for call in calls:
                action = TokenizerPromptCompressor._compact_action(call)
                if action:
                    actions.append(action)
        ledger = "ACTION_HISTORY " + " | ".join(actions) if actions else ""
        current = "\n".join(part for part in (ledger, latest_state) if part)
        return [*system_messages, {"role": "user", "content": current}]

    @staticmethod
    def _compact_action(call: object) -> str:
        if not isinstance(call, dict):
            return ""
        function = call.get("function")
        if not isinstance(function, dict):
            return ""
        name = function.get("name")
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return ""
        if name == "move":
            return f"move:{arguments.get('action', '?')}"
        if name == "combine":
            left = arguments.get("i", "?")
            operator = arguments.get("op", "?")
            right = arguments.get("j", "?")
            return f"combine:{left}{operator}{right}"
        return name

    @staticmethod
    def _compressible_slots(
        messages: list[dict[str, object]],
    ) -> list[tuple[int, str]]:
        slots: list[tuple[int, str]] = []
        for index, message in enumerate(messages):
            if message.get("role") not in {"user", "tool"}:
                continue
            content = message.get("content")
            if isinstance(content, str):
                slots.append((index, content))
        return slots

    @staticmethod
    def _prepare_informed_base(
        messages: list[dict[str, object]],
        slots: list[tuple[int, str]],
        arm: str,
        oracle_state: str | None,
    ) -> None:
        # 只有最新环境状态的锚点是硬约束；旧状态仍可作为可选历史保留。
        latest_index = slots[-1][0] if slots else None
        for index, original in slots:
            anchors, _rest = _split_information(original)
            latest_content = (
                oracle_state if arm == "oracle" and oracle_state is not None else anchors
            )
            messages[index]["content"] = latest_content if index == latest_index else ""
            if arm == "oracle" and index != latest_index:
                messages[index]["content"] = ""

    @staticmethod
    def _optional_text(original: str, arm: str, base: str) -> str:
        if arm == "oracle":
            return ""
        if arm == "structured":
            anchors, rest = _split_information(original)
            if base == anchors:
                return rest
            return "\n".join(part for part in (anchors, rest) if part)
        return original

    def _largest_fitting_content(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]],
        index: int,
        base: str,
        optional: str,
        arm: str,
    ) -> str:
        optional_ids = self.tokenizer.encode(optional, add_special_tokens=False)
        low, high = 0, len(optional_ids)
        best = base
        while low <= high:
            middle = (low + high) // 2
            candidate = self._candidate(base, optional_ids, middle, arm)
            messages[index]["content"] = candidate
            if self.budgeter.count(messages, tools) <= self.budget_tokens:
                best = candidate
                low = middle + 1
            else:
                high = middle - 1
        messages[index]["content"] = best
        return best

    def _candidate(self, base: str, ids: list[int], count: int, arm: str) -> str:
        if count <= 0:
            return base
        if count >= len(ids):
            selected = self.tokenizer.decode(ids, skip_special_tokens=True)
        elif arm == "naive_truncate":
            head = (count + 1) // 2
            tail = count - head
            chosen = ids[:head] + (ids[-tail:] if tail else [])
            selected = self.tokenizer.decode(chosen, skip_special_tokens=True)
        else:
            selected = self.tokenizer.decode(ids[:count], skip_special_tokens=True)
        return "\n".join(part for part in (base, selected) if part)
