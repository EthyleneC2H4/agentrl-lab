"""与 OpenAI-compatible tool calling 对齐的轻量数据类型。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)

    def as_message_call(self) -> dict[str, object]:
        import json

        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False, sort_keys=True),
            },
        }


class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()

    def as_chat_message(self) -> dict[str, object]:
        message: dict[str, object] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [call.as_message_call() for call in self.tool_calls]
        return message


class ToolSpec(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]
    returns: dict[str, Any] | None = None

    def as_openai_tool(self) -> dict[str, object]:
        function: dict[str, object] = {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }
        if self.returns is not None:
            function["return"] = self.returns
        return {"type": "function", "function": function}
