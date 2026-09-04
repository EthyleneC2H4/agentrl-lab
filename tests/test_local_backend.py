import json

from agentrl.llm.local import GenerationUsage, LocalHFBackend, parse_tool_call_text
from agentrl.llm.types import AssistantMessage, ToolCall


class _CharTokenizer:
    pad_token_id = 0
    eos_token_id = 3
    name_or_path = "fake-tokenizer"

    def apply_chat_template(self, conversation, tools=None, **kwargs):
        assert kwargs == {"add_generation_prompt": True, "tokenize": True}
        wire = json.dumps(
            {"messages": conversation, "tools": tools or []},
            ensure_ascii=False,
            sort_keys=True,
        )
        return [ord(char) + 10 for char in wire]

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(char) + 10 for char in text]

    def decode(self, ids, skip_special_tokens=True):
        assert skip_special_tokens is True
        return "".join(chr(token - 10) for token in ids if token >= 10)


class _SuffixModel:
    device = "cpu"

    def __init__(self, tokenizer, suffix: str) -> None:
        self.tokenizer = tokenizer
        self.suffix = suffix
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        input_ids = kwargs["input_ids"][0]
        suffix = self.tokenizer.encode(self.suffix, add_special_tokens=False)
        return [input_ids + suffix]


def test_parse_qwen_tool_call_and_exact_json_fallback():
    qwen = parse_tool_call_text(
        '<tool_call>{"name":"move","arguments":{"action":"R"}}</tool_call>'
    )
    assert qwen == AssistantMessage(
        tool_calls=(ToolCall(id="local-0", name="move", arguments={"action": "R"}),)
    )

    fallback = parse_tool_call_text(
        '{"name":"combine","arguments":{"i":0,"op":"+","j":1}}'
    )
    assert fallback.tool_calls[0].name == "combine"
    assert fallback.tool_calls[0].arguments == {"i": 0, "op": "+", "j": 1}


def test_parse_invalid_or_non_object_tool_call_is_model_text_not_infrastructure_error():
    invalid_json = parse_tool_call_text("<tool_call>{broken}</tool_call>")
    invalid_arguments = parse_tool_call_text(
        '<tool_call>{"name":"move","arguments":["R"]}</tool_call>'
    )
    assert invalid_json.tool_calls == () and invalid_json.content
    assert invalid_arguments.tool_calls == () and invalid_arguments.content


def test_local_backend_is_cpu_testable_without_torch_and_records_exact_usage():
    tokenizer = _CharTokenizer()
    output = '<tool_call>{"name":"move","arguments":{"action":"L"}}</tool_call>'
    model = _SuffixModel(tokenizer, output)
    backend = LocalHFBackend(
        model=model,
        tokenizer=tokenizer,
        arm="structured",
        budget_tokens=512,
        model_revision="model-rev",
        tokenizer_revision="tokenizer-rev",
        tensor_factory=lambda ids, mask: ([ids], [mask]),
    )
    backend.set_oracle_state("GRID\n#####\n#@$.#\n#####")
    message = backend.complete_message(
        [
            {"role": "system", "content": "solve"},
            {"role": "user", "content": "noise " * 100 + "\nGRID\n#####\n#@$.#\n#####"},
        ],
        tools=[{"type": "function", "function": {"name": "move"}}],
        temperature=0.0,
        max_tokens=32,
    )
    assert message.tool_calls[0].arguments == {"action": "L"}
    assert backend.last_usage == GenerationUsage(
        prompt_tokens=backend.last_usage.prompt_tokens,
        tensor_tokens=512,
        completion_tokens=len(tokenizer.encode(output)),
        state_facts_total=4,
        state_facts_kept=4,
    )
    assert backend.last_usage.prompt_tokens <= 512
    assert backend.last_usage.state_facts_total == 4
    assert backend.last_usage.state_facts_kept == 4
    assert model.calls[0]["do_sample"] is False
    assert len(model.calls[0]["input_ids"][0]) == 512
    assert backend.model_revision == "model-rev"
    assert backend.tokenizer_revision == "tokenizer-rev"


def test_local_backend_off_arm_does_not_pad_or_truncate():
    tokenizer = _CharTokenizer()
    model = _SuffixModel(tokenizer, "plain response")
    backend = LocalHFBackend(
        model=model,
        tokenizer=tokenizer,
        arm="off",
        budget_tokens=64,
        tensor_factory=lambda ids, mask: ([ids], [mask]),
    )
    message = backend.complete_message([{"role": "user", "content": "x" * 200}])
    assert not message.tool_calls
    assert backend.last_usage.prompt_tokens > 64
    assert backend.last_usage.tensor_tokens == backend.last_usage.prompt_tokens
    assert all(model.calls[0]["attention_mask"][0])
