"""LLM provider 层 —— OpenAI-compatible 端点接入（可选真实模型路径）。"""

from .provider import ChatProvider, ProviderConfig, ProviderError, provider_from_env

__all__ = ["ChatProvider", "ProviderConfig", "ProviderError", "provider_from_env"]
