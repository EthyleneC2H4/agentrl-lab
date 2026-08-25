import httpx
import pytest

from agentrl.llm.provider import (
    DEFAULT_BASE_URL,
    ChatProvider,
    ProviderConfig,
    ProviderError,
    provider_from_env,
)


@pytest.fixture(autouse=True)
def _clean_llm_env(monkeypatch):
    for name in ("AGENTRL_LLM_BASE_URL", "AGENTRL_LLM_API_KEY", "AGENTRL_LLM_MODEL",
                 "NVIDIA_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def _provider_with_reply(reply: str) -> ChatProvider:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    cfg = ProviderConfig(base_url="https://fake.local/v1", api_key="k", model="m")
    return ChatProvider(config=cfg, transport=httpx.MockTransport(handler))


def test_missing_key_not_available():
    assert not ChatProvider().available


def test_key_fallback_order(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    assert ChatProvider().available
    monkeypatch.setenv("NVIDIA_API_KEY", "nv-key")
    monkeypatch.setenv("AGENTRL_LLM_API_KEY", "direct")
    cfg = provider_from_env()
    assert cfg.api_key == "direct"


def test_env_override_base_url_and_model(monkeypatch):
    monkeypatch.setenv("AGENTRL_LLM_BASE_URL", "http://localhost:8000/v1/")
    monkeypatch.setenv("AGENTRL_LLM_MODEL", "my-model")
    cfg = provider_from_env()
    assert cfg.base_url == "http://localhost:8000/v1"  # 尾斜杠已剥
    assert cfg.model == "my-model"
    assert cfg.base_url != DEFAULT_BASE_URL


def test_complete_returns_content():
    p = _provider_with_reply("ACTION: R")
    out = p.complete([{"role": "user", "content": "obs"}])
    assert out == "ACTION: R"
    assert p.calls == 1


def test_complete_http_error_raises():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limited")

    cfg = ProviderConfig(base_url="https://fake.local/v1", api_key="k", model="m")
    p = ChatProvider(config=cfg, transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderError, match="429"):
        p.complete([{"role": "user", "content": "obs"}])


def test_complete_bad_json_raises():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    cfg = ProviderConfig(base_url="https://fake.local/v1", api_key="k", model="m")
    p = ChatProvider(config=cfg, transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderError, match="响应格式异常"):
        p.complete([{"role": "user", "content": "obs"}])


def test_complete_without_key_raises_immediately():
    cfg = ProviderConfig(base_url=DEFAULT_BASE_URL, api_key=None, model="m")
    p = ChatProvider(config=cfg)
    with pytest.raises(ProviderError, match="key"):
        p.complete([{"role": "user", "content": "obs"}])
