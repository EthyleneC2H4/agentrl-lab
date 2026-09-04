"""模型 tokenizer 口径的完整 prompt 预算与 attention-mask padding。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class ChatTokenizer(Protocol):
    pad_token_id: int | None

    def apply_chat_template(
        self,
        conversation: list[dict[str, object]],
        tools: list[dict[str, object]] | None = None,
        **kwargs,
    ) -> list[int]: ...


class PromptBudgetError(ValueError):
    """完整语义 prompt 超出固定模型预算。"""


@dataclass(frozen=True)
class PackedPrompt:
    input_ids: list[int]
    attention_mask: list[int]
    semantic_tokens: int
    budget_tokens: int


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
        ids = self.tokenizer.apply_chat_template(
            messages,
            tools=tools or [],
            add_generation_prompt=True,
            tokenize=True,
        )
        if not isinstance(ids, list) or not all(isinstance(token, int) for token in ids):
            raise TypeError("tokenizer.apply_chat_template 必须返回 list[int]")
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
