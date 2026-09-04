"""本地 Hugging Face checkpoint 的严格结构化推理后端。"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentrl.rollout.budget import ChatTokenizer, TokenizerPromptCompressor

from .provider import ProviderError
from .types import AssistantMessage, ToolCall

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


@dataclass(frozen=True)
class GenerationUsage:
    prompt_tokens: int
    tensor_tokens: int
    completion_tokens: int
    state_facts_total: int = 0
    state_facts_kept: int = 0


def tokenizer_fingerprint(tokenizer: object) -> str:
    """对 fast-tokenizer 规则与特殊 token 配置生成稳定 SHA-256。"""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and callable(getattr(backend, "to_str", None)):
        backend_payload = backend.to_str()
    else:
        probe = getattr(tokenizer, "encode")(
            "AgentRL tokenizer fingerprint 0 1 + // GRID", add_special_tokens=False
        )
        backend_payload = json.dumps(list(probe), separators=(",", ":"))
    metadata = {
        "backend": backend_payload,
        "special_tokens_map": getattr(tokenizer, "special_tokens_map", {}),
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
    }
    wire = json.dumps(metadata, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(wire.encode()).hexdigest()


def _parse_call(payload: object, index: int) -> ToolCall | None:
    if not isinstance(payload, dict):
        return None
    name = payload.get("name")
    arguments = payload.get("arguments", {})
    if not isinstance(name, str) or not name or not isinstance(arguments, dict):
        return None
    return ToolCall(id=f"local-{index}", name=name, arguments=arguments)


def parse_tool_call_text(text: str) -> AssistantMessage:
    """解析 Qwen tool-call 标记或严格的单个 JSON object。格式错属于模型失败。"""
    stripped = text.strip()
    matches = _TOOL_CALL_RE.findall(stripped)
    raw_payloads = matches if matches else [stripped]
    calls: list[ToolCall] = []
    for index, raw in enumerate(raw_payloads):
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return AssistantMessage(content=text)
        call = _parse_call(payload, index)
        if call is None:
            return AssistantMessage(content=text)
        calls.append(call)
    if not calls:
        return AssistantMessage(content=text)
    content = _TOOL_CALL_RE.sub("", stripped).strip() or None if matches else None
    return AssistantMessage(content=content, tool_calls=tuple(calls))


TensorFactory = Callable[[list[int], list[int]], tuple[object, object]]


class LocalHFBackend:
    """本地 decoder-only 模型后端；torch/transformers 只在实际加载或推理时导入。"""

    def __init__(
        self,
        model: object,
        tokenizer: ChatTokenizer,
        arm: str,
        budget_tokens: int = 512,
        model_revision: str | None = None,
        tokenizer_revision: str | None = None,
        tokenizer_hash: str | None = None,
        tensor_factory: TensorFactory | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.arm = arm
        self.compressor = TokenizerPromptCompressor(tokenizer, budget_tokens)
        self.model_revision = model_revision
        self.tokenizer_revision = tokenizer_revision
        self.tokenizer_hash = tokenizer_hash or tokenizer_fingerprint(tokenizer)
        self._tensor_factory = tensor_factory
        self.last_usage = GenerationUsage(0, 0, 0)
        self.last_prepared_messages: list[dict[str, object]] = []
        self._oracle_state: str | None = None

    def set_oracle_state(self, state: str) -> None:
        """接收环境状态真值；oracle 不从模型可见文本猜测状态。"""
        self._oracle_state = state

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str,
        arm: str,
        budget_tokens: int = 512,
        model_revision: str | None = None,
        tokenizer_revision: str | None = None,
    ) -> LocalHFBackend:
        """加载本地/Hub checkpoint；调用本方法才需要 training dependency group。"""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        checkpoint_path = Path(checkpoint)
        is_local = checkpoint_path.exists()
        load_revision = None if is_local else model_revision
        tokenizer = AutoTokenizer.from_pretrained(
            checkpoint,
            revision=None if is_local else tokenizer_revision or load_revision,
        )
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("tokenizer 同时缺少 pad_token_id 与 eos_token_id")
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model_kwargs = {
            "revision": load_revision,
            "torch_dtype": "auto",
            "device_map": "auto",
        }
        if is_local and (checkpoint_path / "adapter_config.json").is_file():
            from peft import PeftConfig, PeftModel

            adapter_config = PeftConfig.from_pretrained(checkpoint)
            base_model = str(adapter_config.base_model_name_or_path or "").strip()
            if not base_model:
                raise ValueError("LoRA adapter_config 缺少 base_model_name_or_path")
            model_kwargs["revision"] = model_revision
            model = PeftModel.from_pretrained(
                AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs),
                checkpoint,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(checkpoint, **model_kwargs)
        model.eval()
        return cls(
            model=model,
            tokenizer=tokenizer,
            arm=arm,
            budget_tokens=budget_tokens,
            model_revision=model_revision or checkpoint,
            tokenizer_revision=tokenizer_revision or model_revision or checkpoint,
            tokenizer_hash=tokenizer_fingerprint(tokenizer),
        )

    def complete_message(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 64,
        seed: int | None = None,
        **kwargs: object,
    ) -> AssistantMessage:
        del temperature, seed, kwargs
        prepared = self.compressor.prepare(
            messages, tools or [], self.arm, oracle_state=self._oracle_state
        )
        self.last_prepared_messages = prepared.messages
        try:
            input_tensor, attention_tensor = self._make_tensors(
                prepared.input_ids, prepared.attention_mask
            )
            generate_kwargs: dict[str, object] = {
                "input_ids": input_tensor,
                "attention_mask": attention_tensor,
                "do_sample": False,
                "max_new_tokens": max_tokens,
                "pad_token_id": int(self.tokenizer.pad_token_id),
            }
            eos_id = getattr(self.tokenizer, "eos_token_id", None)
            if eos_id is not None:
                generate_kwargs["eos_token_id"] = int(eos_id)
            output = getattr(self.model, "generate")(**generate_kwargs)
            output_ids = self._first_sequence(output)
            completion_ids = output_ids[len(prepared.input_ids) :]
            decoded = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        except Exception as error:
            raise ProviderError(f"本地模型生成失败: {error}") from error
        facts = [line.strip() for line in (self._oracle_state or "").splitlines() if line.strip()]
        visible = "\n".join(
            str(message.get("content", "")) for message in prepared.messages
        )
        self.last_usage = GenerationUsage(
            prompt_tokens=prepared.semantic_tokens,
            tensor_tokens=prepared.tensor_tokens,
            completion_tokens=len(completion_ids),
            state_facts_total=len(facts),
            state_facts_kept=sum(fact in visible for fact in facts),
        )
        return parse_tool_call_text(decoded)

    def _make_tensors(
        self, input_ids: list[int], attention_mask: list[int]
    ) -> tuple[object, object]:
        if self._tensor_factory is not None:
            return self._tensor_factory(input_ids, attention_mask)
        import torch

        device = getattr(self.model, "device", None)
        inputs = torch.tensor([input_ids], dtype=torch.long)
        masks = torch.tensor([attention_mask], dtype=torch.long)
        if device is not None:
            inputs = inputs.to(device)
            masks = masks.to(device)
        return inputs, masks

    @staticmethod
    def _first_sequence(output: Any) -> list[int]:
        values = output.tolist() if hasattr(output, "tolist") else output
        if not isinstance(values, (list, tuple)) or not values:
            raise TypeError("model.generate 必须返回至少一个 token sequence")
        first = values[0]
        if hasattr(first, "tolist"):
            first = first.tolist()
        if not isinstance(first, (list, tuple)):
            raise TypeError("model.generate 输出格式异常")
        return [int(token) for token in first]
