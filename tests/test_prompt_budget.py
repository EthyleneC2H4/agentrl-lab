import json

import pytest

from agentrl.rollout.budget import PromptBudgeter, PromptBudgetError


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
