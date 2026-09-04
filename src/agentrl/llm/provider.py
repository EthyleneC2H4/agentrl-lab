"""LLM provider 抽象 —— 最小 OpenAI-compatible chat 客户端（mock-first）。

设计约定（AGENTS.md Provider 配置）：
- base_url / api_key / model 全部经环境变量注入，严禁写死进代码；
- 默认指向 NVIDIA 托管免费端点（OpenAI-compatible）；
- key 缺失时 `ChatProvider.available` 为 False，上层策略静默降级 mock 并打印提示；
- 测试永不触网：`transport` 参数注入 `httpx.MockTransport` 即可确定性离线测试。
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx

from .types import AssistantMessage, ToolCall

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/llama-3.3-nemotron-super-49b-v1"

_ENV_BASE_URL = "AGENTRL_LLM_BASE_URL"
_ENV_API_KEY = "AGENTRL_LLM_API_KEY"
_ENV_MODEL = "AGENTRL_LLM_MODEL"
# 兼容常见命名作为 key 的回退
_KEY_FALLBACKS = ("NVIDIA_API_KEY", "OPENAI_API_KEY")

# 可重试状态码：限速 + 服务端瞬态错误；其余 4xx 属客户端问题，重试无意义
_RETRYABLE_STATUS = frozenset({429})


class ProviderError(RuntimeError):
    """provider 调用失败（网络/HTTP/响应格式），由上层决定重试或放弃。"""


@dataclass(frozen=True)
class ProviderConfig:
    """端点三元组。api_key 为 None 表示未配置（不可用）。

    重试参数（P1-5）：429/5xx/传输错误按指数退避自动重试，
    base * 2^attempt，受 max_delay_s 截断；429 时尊重 Retry-After（同样截断）。
    非法值（负重试数/非正退避）在构造期即报错——否则要到 complete() 内部
    才以误导性异常暴露。
    """

    base_url: str
    api_key: str | None
    model: str
    timeout_s: float = 60.0
    max_retries: int = 2
    backoff_base_s: float = 0.5
    max_delay_s: float = 8.0

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError(f"max_retries 必须 >=0（当前 {self.max_retries}）")
        if self.backoff_base_s <= 0:
            raise ValueError(f"backoff_base_s 必须 >0（当前 {self.backoff_base_s}）")
        if self.max_delay_s <= 0:
            # 允许 0 < max_delay < base 的激进配置；负值会让 time.sleep 抛原生 ValueError
            raise ValueError(f"max_delay_s 必须 >0（当前 {self.max_delay_s}）")


def provider_from_env() -> ProviderConfig:
    """从环境变量读取端点配置；key 只查环境，缺失即 None。"""
    base_url = os.environ.get(_ENV_BASE_URL, DEFAULT_BASE_URL).rstrip("/")
    model = os.environ.get(_ENV_MODEL, DEFAULT_MODEL)
    api_key = os.environ.get(_ENV_API_KEY)
    if not api_key:
        for name in _KEY_FALLBACKS:
            api_key = os.environ.get(name)
            if api_key:
                break
    return ProviderConfig(base_url=base_url, api_key=api_key or None, model=model)


class ChatProvider:
    """最小 chat/completions 客户端。transport/sleep 仅测试注入，生产恒为默认。

    重试语义（P1-5）：429 / 5xx / httpx 传输错误按指数退避重试
    （delay = backoff_base_s * 2^attempt，max_delay_s 截断，429 尊重 Retry-After）；
    其余 4xx 与响应格式异常不重试。
    """

    def __init__(
        self,
        config: ProviderConfig | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.config = config or provider_from_env()
        self._transport = transport
        self._sleep = sleep or time.sleep
        self.calls = 0  # HTTP 尝试次数（含重试），冒烟/测试观测用

    @property
    def available(self) -> bool:
        """key 已配置才可用；否则上层应降级 mock。"""
        return bool(self.config.api_key)

    def _retry_delay(self, attempt: int, resp: httpx.Response | None) -> float:
        """第 attempt 次重试前的等待秒数：指数退避 ∨ Retry-After，再截断。"""
        delay = self.config.backoff_base_s * (2**attempt)
        if resp is not None:
            retry_after = resp.headers.get("Retry-After")
            if retry_after:
                try:
                    delay = max(delay, float(retry_after))
                except ValueError:
                    pass  # HTTP-date 等非数字格式不支持，退回指数退避
        return min(delay, self.config.max_delay_s)

    def complete(
        self,
        messages: list[dict[str, object]],
        temperature: float = 0.7,
        max_tokens: int = 64,
        seed: int | None = None,
    ) -> str:
        """一次 chat completion（含自动退避重试），返回首条回复文本；耗尽抛 ProviderError。"""
        message = self.complete_message(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )
        return message.content or ""

    def complete_message(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 64,
        seed: int | None = None,
    ) -> AssistantMessage:
        """返回结构化 assistant 消息；tool arguments 必须是 JSON object。"""
        if not self.available:
            raise ProviderError("未配置 API key：请设置 AGENTRL_LLM_API_KEY")
        payload: dict[str, object] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        if tools:
            payload["tools"] = tools
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        max_attempts = self.config.max_retries + 1
        for attempt in range(max_attempts):
            last_attempt = attempt + 1 >= max_attempts
            self.calls += 1
            try:
                with httpx.Client(
                    base_url=self.config.base_url,
                    timeout=self.config.timeout_s,
                    transport=self._transport,
                ) as client:
                    resp = client.post(
                        "/chat/completions", json=payload, headers=headers
                    )
            except httpx.HTTPError as e:
                if last_attempt:
                    raise ProviderError(
                        f"请求失败(重试{self.config.max_retries}次后): {e}"
                    ) from e
                self._sleep(self._retry_delay(attempt, None))
                continue
            if resp.status_code in _RETRYABLE_STATUS or resp.status_code >= 500:
                if last_attempt:
                    raise ProviderError(
                        f"HTTP {resp.status_code}: "
                        f"{resp.text[:200]}（重试{self.config.max_retries}次后仍失败）"
                    )
                self._sleep(self._retry_delay(attempt, resp))
                continue
            if resp.status_code >= 400:
                raise ProviderError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            try:
                body = resp.json()
                raw_message = body["choices"][0]["message"]
                content = raw_message.get("content")
                raw_calls = raw_message.get("tool_calls") or []
                calls: list[ToolCall] = []
                for raw_call in raw_calls:
                    function = raw_call["function"]
                    arguments = function.get("arguments", {})
                    if isinstance(arguments, str):
                        try:
                            arguments = json.loads(arguments)
                        except (json.JSONDecodeError, TypeError) as error:
                            raise ProviderError(f"tool arguments 不是合法 JSON: {error}") from error
                    if not isinstance(arguments, dict):
                        raise ProviderError("tool arguments 必须是 JSON object")
                    calls.append(
                        ToolCall(
                            id=str(raw_call["id"]),
                            name=str(function["name"]),
                            arguments=arguments,
                        )
                    )
                return AssistantMessage(
                    content=None if content is None else str(content),
                    tool_calls=tuple(calls),
                )
            except ProviderError:
                raise
            except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
                raise ProviderError(f"响应格式异常: {e}") from e
        raise AssertionError("unreachable")
