import json

import pytest

from agentrl.rollout.budget import (
    PromptBudgeter,
    PromptBudgetError,
    TokenizerPromptCompressor,
)


class _CharTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, conversation, tools=None, **kwargs):
        assert kwargs == {"add_generation_prompt": True, "tokenize": True}
        wire = json.dumps(
            {"messages": conversation, "tools": tools or []},
            ensure_ascii=False,
            sort_keys=True,
        )
        return [ord(char) + 1 for char in wire]

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(char) + 1 for char in text]

    def decode(self, ids, skip_special_tokens=True):
        assert skip_special_tokens is True
        return "".join(chr(token - 1) for token in ids if token)


class _BatchEncodingTokenizer(_CharTokenizer):
    def apply_chat_template(self, conversation, tools=None, **kwargs):
        ids = super().apply_chat_template(conversation, tools=tools, **kwargs)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_prompt_budgeter_left_pads_with_attention_mask_not_visible_text():
    messages = [{"role": "user", "content": "GRID\nPOS player=(1,1)"}]
    snapshot = [dict(message) for message in messages]
    semantic = PromptBudgeter(_CharTokenizer(), budget_tokens=512).count(messages, [])
    packed = PromptBudgeter(_CharTokenizer(), budget_tokens=512).pack(messages, [])
    assert len(packed.input_ids) == len(packed.attention_mask) == 512
    assert sum(packed.attention_mask) == packed.semantic_tokens == semantic
    assert packed.input_ids[-semantic:] != [0] * semantic
    assert messages == snapshot
    assert "[PAD]" not in str(messages)


def test_prompt_budget_counts_tool_schema_as_part_of_input():
    budgeter = PromptBudgeter(_CharTokenizer(), budget_tokens=512)
    messages = [{"role": "user", "content": "GRID"}]
    tool = [{"type": "function", "function": {"name": "move", "parameters": {}}}]
    assert budgeter.count(messages, tool) > budgeter.count(messages, [])


def test_prompt_budget_accepts_transformers_batch_encoding_shape():
    messages = [{"role": "user", "content": "GRID"}]
    packed = PromptBudgeter(_BatchEncodingTokenizer(), budget_tokens=128).pack(messages, [])
    assert len(packed.input_ids) == 128
    assert packed.semantic_tokens == sum(packed.attention_mask)


def test_prompt_budget_rejects_semantic_overflow():
    budgeter = PromptBudgeter(_CharTokenizer(), budget_tokens=32)
    with pytest.raises(PromptBudgetError, match="超过预算"):
        budgeter.pack([{"role": "user", "content": "far too long"}], [])


def test_prompt_budget_requires_tokenizer_pad_id():
    tokenizer = _CharTokenizer()
    tokenizer.pad_token_id = None
    with pytest.raises(ValueError, match="pad_token_id"):
        PromptBudgeter(tokenizer, budget_tokens=512)


def test_prompt_budget_rejects_nonpositive_budget():
    with pytest.raises(ValueError, match="budget_tokens"):
        PromptBudgeter(_CharTokenizer(), budget_tokens=0)


@pytest.mark.parametrize("mode", ["structured", "naive_truncate", "head_only", "oracle"])
def test_tokenizer_prompt_compressor_enforces_equal_tensor_budget(mode: str):
    tokenizer = _CharTokenizer()
    messages = [
        {"role": "system", "content": "solve"},
        {
            "role": "user",
            "content": (
                "boilerplate " * 80
                + "\nGRID\n######\n# @  #\n#  $ #\n#   *#\n######"
                + "\nPOS player=(2,2) box=(3,3) target=(4,4)\nSTEP 7"
            ),
        },
    ]
    tools = [{"type": "function", "function": {"name": "move", "parameters": {}}}]
    prepared = TokenizerPromptCompressor(tokenizer, budget_tokens=512).prepare(
        messages, tools, mode
    )
    assert prepared.tensor_tokens == len(prepared.input_ids) == 512
    assert prepared.semantic_tokens <= 512
    assert len(prepared.attention_mask) == 512
    assert "[PAD]" not in str(prepared.messages)
    if mode in {"structured", "oracle"}:
        compacted = str(prepared.messages[1]["content"])
        assert "GRID" in compacted and "######" in compacted
        assert "POS player=" in compacted and "STEP 7" in compacted


def test_off_prompt_is_unbounded_and_not_padded():
    tokenizer = _CharTokenizer()
    messages = [{"role": "user", "content": "x" * 600}]
    prepared = TokenizerPromptCompressor(tokenizer, budget_tokens=128).prepare(
        messages, [], "off"
    )
    assert prepared.semantic_tokens > 128
    assert prepared.tensor_tokens == prepared.semantic_tokens
    assert all(prepared.attention_mask)


def test_structured_prompt_fails_if_anchor_floor_exceeds_budget():
    tokenizer = _CharTokenizer()
    messages = [{"role": "user", "content": "\n".join(["POS " + "x" * 80] * 10)}]
    with pytest.raises(PromptBudgetError, match="不可压缩锚点"):
        TokenizerPromptCompressor(tokenizer, budget_tokens=128).prepare(
            messages, [], "structured"
        )


def test_oracle_uses_environment_truth_instead_of_line_prefix_heuristics():
    tokenizer = _CharTokenizer()
    messages = [{"role": "user", "content": "untrusted prose without anchors"}]
    truth = "CANONICAL GRID STATE\nplayer=(2,1) box=(3,3)"
    prepared = TokenizerPromptCompressor(tokenizer, budget_tokens=256).prepare(
        messages, [], "oracle", oracle_state=truth
    )
    assert prepared.messages[-1]["content"] == truth
    assert "untrusted prose" not in str(prepared.messages)


@pytest.mark.parametrize("mode", ["structured", "naive_truncate", "head_only", "oracle"])
def test_bounded_arms_collapse_long_tool_history_without_mutating_source(mode: str):
    tokenizer = _CharTokenizer()
    messages: list[dict[str, object]] = [
        {"role": "system", "content": "solve"},
        {"role": "user", "content": "GRID\n######\n# @$.#\n######"},
    ]
    for turn in range(32):
        call_id = f"call-{turn}"
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": "move",
                                "arguments": json.dumps({"action": "U"}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": "move",
                    "content": "GRID\n######\n# @$.#\n######\nSTEP 32",
                },
            ]
        )
    snapshot = json.loads(json.dumps(messages))
    prepared = TokenizerPromptCompressor(tokenizer, budget_tokens=512).prepare(
        messages,
        [{"type": "function", "function": {"name": "move", "parameters": {}}}],
        mode,
        oracle_state="GRID\n######\n# @$.#\n######\nSTEP 32",
    )
    assert prepared.tensor_tokens == 512
    assert len(prepared.messages) == 2
    if mode != "oracle":
        assert "move:U" in str(prepared.messages)
    assert messages == snapshot
