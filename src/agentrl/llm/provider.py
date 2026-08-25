"""LLM provider 抽象 —— 最小 OpenAI-compatible chat 客户端（mock-first）。

设计约定（AGENTS.md Provider 配置）：
- base_url / api_key / model 全部经环境变量注入，严禁写死进代码；
- 默认指向 NVIDIA 托管免费端点（OpenAI-compatible）；
- key 缺失时 `ChatProvider.available` 为 False，上层策略静默降级 mock 并打印提示；
- 测试永不触网：`transport` 参数注入 `httpx.MockTransport` 即可确定性离线测试。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import httpx

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/llama-3.3-nemotron-super-49b-v1"

_ENV_BASE_URL = "AGENTRL_LLM_BASE_URL"
_ENV_API_KEY = "AGENTRL_LLM_API_KEY"
_ENV_MODEL = "AGENTRL_LLM_MODEL"
# 兼容常见命名作为 key 的回退
_KEY_FALLBACKS = ("NVIDIA_API_KEY", "OPENAI_API_KEY")


class ProviderError(RuntimeError):
    """provider 调用失败（网络/HTTP/响应格式），由上层决定重试或放弃。"""


@dataclass(frozen=True)
class ProviderConfig:
    """端点三元组。api_key 为 None 表示未配置（不可用）。"""

    base_url: str
    api_key: str | None
    model: str
    timeout_s: float = 60.0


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
    """最小 chat/completions 客户端。transport 仅测试注入，生产恒为 None。"""

    def __init__(
        self,
        config: ProviderConfig | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config or provider_from_env()
        self._transport = transport
        self.calls = 0  # 冒烟/测试观测用

    @property
    def available(self) -> bool:
        """key 已配置才可用；否则上层应降级 mock。"""
        return bool(self.config.api_key)

    def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 64,
        seed: int | None = None,
    ) -> str:
        """一次 chat completion，返回首条回复文本；失败抛 ProviderError。"""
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
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        try:
            with httpx.Client(
                base_url=self.config.base_url,
                timeout=self.config.timeout_s,
                transport=self._transport,
            ) as client:
                resp = client.post("/chat/completions", json=payload, headers=headers)
        except httpx.HTTPError as e:
            raise ProviderError(f"请求失败: {e}") from e
        self.calls += 1
        if resp.status_code >= 400:
            raise ProviderError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        try:
            body = resp.json()
            return str(body["choices"][0]["message"]["content"])
        except (ValueError, KeyError, IndexError) as e:
            raise ProviderError(f"响应格式异常: {e}") from e
