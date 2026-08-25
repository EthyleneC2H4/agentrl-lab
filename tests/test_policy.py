import httpx

from agentrl.envs.countdown import Countdown
from agentrl.envs.sokoban_mini import SokobanMini
from agentrl.llm.provider import ChatProvider, ProviderConfig
from agentrl.rollout.policy import LLMPolicy, Policy, RandomPolicy, ScriptedPolicy, parse_action
from agentrl.rollout.worker import collect_trajectory

LEGAL = ["U", "D", "L", "R"]


def _llm(replies: list[str], max_retries: int = 1) -> LLMPolicy:
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        content = queue.pop(0) if queue else replies[-1]
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    cfg = ProviderConfig(base_url="https://fake.local/v1", api_key="k", model="m")
    chat = ChatProvider(config=cfg, transport=httpx.MockTransport(handler))
    return LLMPolicy(
        provider=chat,
        instruction="solve sokoban",
        legal_actions=LEGAL,
        default_action="U",
        max_retries=max_retries,
        temperature=0.0,
    )


def test_parse_action_marker_and_fallback():
    assert parse_action("ACTION: L done") == "L"
    assert parse_action("ACTION：D") == "D"  # 全角冒号
    assert parse_action("just move R") == "R"  # 无标记取末词
    assert parse_action("", legal=LEGAL) is None
    assert parse_action("ACTION: X", legal=LEGAL) is None


def test_llm_policy_parses_valid_action():
    pol = _llm(["ACTION: D"])
    assert pol("obs") == "D"
    assert pol.n_calls == 1 and pol.n_abandoned == 0


def test_llm_policy_retries_then_abandons():
    pol = _llm(["I think the box...", "still confused"], max_retries=1)
    action = pol("obs")
    assert action == "U"  # 兜底动作
    assert pol.n_abandoned == 1 and pol.n_calls == 2  # 两次请求都被解析拒绝


def test_llm_policy_retry_recovers():
    pol = _llm(["garbage", "ACTION: L"], max_retries=1)
    assert pol("obs") == "L"
    assert pol.n_abandoned == 0


def test_llm_policy_survives_provider_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    cfg = ProviderConfig(base_url="https://fake.local/v1", api_key="k", model="m")
    pol = LLMPolicy(
        provider=ChatProvider(config=cfg, transport=httpx.MockTransport(handler)),
        instruction="x",
        legal_actions=LEGAL,
        default_action="D",
        max_retries=2,
    )
    assert pol("obs") == "D"
    assert pol.n_abandoned == 1


def test_llm_policy_end_to_end_with_worker():
    # 参考解序列喂给假端点 → 应解出 Sokoban-mini（+1）
    solution = [f"ACTION: {a}" for a in ["R", "R", "D", "L", "D", "R"]]
    pol = _llm(solution + ["ACTION: U"] * 10, max_retries=0)
    t = collect_trajectory(SokobanMini(), pol)
    assert t.total_reward == 1.0
    assert t.metadata["steps"] <= 6


def test_protocol_implementations():
    assert isinstance(ScriptedPolicy(["R"]), Policy)
    assert isinstance(RandomPolicy(LEGAL, seed=0), Policy)


def test_parse_action_empty_legal_means_no_whitelist():
    # 动态合法集环境（countdown）：空列表 = 不校验
    assert parse_action("ACTION: 0 + 1", legal=[]) == "0"
    assert parse_action("whatever X", legal=[]) == "X"


def test_countdown_random_policy_respects_state():
    from agentrl.envs.countdown import Countdown
    from agentrl.rollout.policy import countdown_random_policy
    from agentrl.rollout.worker import collect_trajectory

    pol = countdown_random_policy(seed=3)
    traj = collect_trajectory(Countdown([8, 4, 2], target=16), pol)
    assert traj.transitions  # 至少走了一步
    for t in traj.transitions[:-1]:
        parts = t.action.split()
        assert len(parts) == 3 and parts[1] in ["+", "-", "*", "//"]


def test_countdown_llm_policy_dynamic_actions():
    # 多词动作走专用解析器：假端点回复合法表达式即可推进
    from agentrl.rollout.policy import parse_countdown_action

    pol = _llm(["ACTION: 0 * 1", "ACTION: 0 // 1"], max_retries=0)
    pol._parser = parse_countdown_action
    env = Countdown([8, 4, 2], target=16)
    obs = env.reset()
    r1 = env.step(pol(obs))
    assert r1.info["legal"] is True


def test_parse_countdown_action_extracts_expression():
    from agentrl.rollout.policy import parse_countdown_action

    assert parse_countdown_action("ACTION: 0 * 1") == "0 * 1"
    assert parse_countdown_action("I choose 2 // 0 maybe") == "2 // 0"
    assert parse_countdown_action("no numbers here") is None
