import httpx
import pytest

from agentrl.llm.provider import (
    DEFAULT_BASE_URL,
    ChatProvider,
    ProviderConfig,
    ProviderError,
    provider_from_env,
)
from agentrl.llm.types import AssistantMessage, ToolCall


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


def test_complete_message_parses_structured_tool_call_and_sends_tools():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(__import__("json").loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "move",
                                        "arguments": '{"action":"R"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )

    provider = ChatProvider(
        config=ProviderConfig(base_url="https://fake.local/v1", api_key="k", model="m"),
        transport=httpx.MockTransport(handler),
    )
    tools = [{"type": "function", "function": {"name": "move", "parameters": {}}}]
    message = provider.complete_message(
        [{"role": "user", "content": "GRID"}], tools=tools, temperature=0.0
    )
    assert message == AssistantMessage(
        content=None,
        tool_calls=(ToolCall(id="call-1", name="move", arguments={"action": "R"}),),
    )
    assert seen[0]["tools"] == tools


def test_complete_message_rejects_malformed_tool_arguments():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "x",
                                    "type": "function",
                                    "function": {"name": "move", "arguments": "not-json"},
                                }
                            ],
                        }
                    }
                ]
            },
        )

    provider = ChatProvider(
        config=ProviderConfig(base_url="https://fake.local/v1", api_key="k", model="m"),
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ProviderError, match="tool arguments"):
        provider.complete_message([{"role": "user", "content": "GRID"}])


def test_complete_http_error_raises():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limited")

    cfg = ProviderConfig(base_url="https://fake.local/v1", api_key="k", model="m")
    p = ChatProvider(config=cfg, transport=httpx.MockTransport(handler), sleep=lambda s: None)
    with pytest.raises(ProviderError, match="429"):
        p.complete([{"role": "user", "content": "obs"}])
    assert p.calls == 3  # 默认 max_retries=2 → 首次 + 2 次重试


# ---- P1-5：429/5xx/传输错误指数退避重试 ----

def _provider_with_sequence(
    responses: list, sleeps: list[float] | None = None
) -> ChatProvider:
    """responses 依序返回；元素为 httpx.Response 或异常实例。sleeps 收集退避时长。"""
    seq = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        item = next(seq)
        if isinstance(item, Exception):
            raise item
        assert isinstance(item, httpx.Response)
        return item

    sleeper = sleeps.append if sleeps is not None else (lambda _s: None)
    cfg = ProviderConfig(base_url="https://fake.local/v1", api_key="k", model="m")
    return ChatProvider(
        config=cfg,
        transport=httpx.MockTransport(handler),
        sleep=sleeper,
    )


def test_retry_on_429_then_succeeds():
    ok = httpx.Response(200, json={"choices": [{"message": {"content": "ACTION: R"}}]})
    p = _provider_with_sequence([httpx.Response(429, text="rl"), ok], sleeps := [])
    out = p.complete([{"role": "user", "content": "obs"}])
    assert out == "ACTION: R"
    assert p.calls == 2
    assert sleeps == [0.5]  # 首次退避 = base * 2^0


def test_retry_exhausted_raises_with_attempt_count():
    p = _provider_with_sequence(
        [httpx.Response(503)] * 3, sleeps := []
    )
    with pytest.raises(ProviderError, match="503"):
        p.complete([{"role": "user", "content": "obs"}])
    assert p.calls == 3
    assert sleeps == [0.5, 1.0]  # 指数退避序列


def test_no_retry_on_client_error():
    p = _provider_with_sequence([httpx.Response(401, text="bad key")], sleeps := [])
    with pytest.raises(ProviderError, match="401"):
        p.complete([{"role": "user", "content": "obs"}])
    assert p.calls == 1  # 4xx 非 429 不重试
    assert sleeps == []


def test_retry_on_transport_error_then_succeeds():
    ok = httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})
    p = _provider_with_sequence([httpx.ConnectError("boom"), ok])
    assert p.complete([{"role": "user", "content": "obs"}]) == "hi"
    assert p.calls == 2


def test_retry_after_header_honored_and_capped():
    ok = httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
    p = _provider_with_sequence([httpx.Response(429, headers={"Retry-After": "99"}), ok],
                                sleeps := [])
    p.complete([{"role": "user", "content": "obs"}])
    assert sleeps == [8.0]  # Retry-After 99s 被 max_delay_s=8 截断


def test_backoff_capped_by_max_delay():
    cfg = ProviderConfig(base_url="https://fake.local/v1", api_key="k", model="m",
                         backoff_base_s=10.0, max_delay_s=0.25)
    ok = httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})
    seq = iter([httpx.Response(429), httpx.Response(429), ok])

    def handler(request: httpx.Request) -> httpx.Response:
        return next(seq)

    sleeps: list[float] = []
    p = ChatProvider(config=cfg, transport=httpx.MockTransport(handler), sleep=sleeps.append)
    p.complete([{"role": "user", "content": "obs"}])
    assert sleeps == [0.25, 0.25]


def test_zero_retries_single_attempt():
    cfg = ProviderConfig(base_url="https://fake.local/v1", api_key="k", model="m",
                         max_retries=0)
    seq = iter([httpx.Response(429)])

    def handler(request: httpx.Request) -> httpx.Response:
        return next(seq)

    p = ChatProvider(config=cfg, transport=httpx.MockTransport(handler), sleep=lambda s: None)
    with pytest.raises(ProviderError, match="429"):
        p.complete([{"role": "user", "content": "obs"}])
    assert p.calls == 1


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


def test_config_rejects_invalid_retry_params():
    """非法重试参数构造期即报错（否则到 complete() 才以误导性异常暴露）。"""
    good = {"base_url": "https://fake.local/v1", "api_key": "k", "model": "m"}
    with pytest.raises(ValueError, match="max_retries"):
        ProviderConfig(**good, max_retries=-1)
    with pytest.raises(ValueError, match="backoff_base_s"):
        ProviderConfig(**good, backoff_base_s=0.0)
    with pytest.raises(ValueError, match="max_delay_s"):
        ProviderConfig(**good, max_delay_s=-1.0)


def test_config_allows_aggressive_but_valid_retry_params():
    # 仅拦非法值；「截断恒生效」这类激进但合法的配置放行
    cfg = ProviderConfig(base_url="https://x/v1", api_key="k", model="m",
                         backoff_base_s=10.0, max_delay_s=0.25)
    assert cfg.max_retries == 2
