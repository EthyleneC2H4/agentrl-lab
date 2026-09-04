import httpx

from agentrl.envs.countdown import Countdown
from agentrl.envs.sokoban_mini import SokobanMini
from agentrl.llm.provider import ChatProvider, ProviderConfig
from agentrl.rollout.policy import (
    LLMPolicy,
    Policy,
    RandomPolicy,
    ScriptedPolicy,
    parse_action,
    parse_countdown_action,
    scripted_sokoban_policy,
)
from agentrl.rollout.worker import collect_group, collect_trajectory

LEGAL = ["U", "D", "L", "R"]


def _llm(replies: list[str], max_retries: int = 1) -> LLMPolicy:
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        content = queue.pop(0) if queue else replies[-1]
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    cfg = ProviderConfig(base_url="https://fake.local/v1", api_key="k", model="m")
    # provider 默认重试带真实退避睡眠，测试一律注入 no-op（否则整组多耗数秒）
    chat = ChatProvider(
        config=cfg, transport=httpx.MockTransport(handler), sleep=lambda _s: None
    )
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
    sleeps: list[float] = []
    pol = LLMPolicy(
        provider=ChatProvider(
            config=cfg, transport=httpx.MockTransport(handler), sleep=sleeps.append
        ),
        instruction="x",
        legal_actions=LEGAL,
        default_action="D",
        max_retries=2,
    )
    assert pol("obs") == "D"
    assert pol.n_abandoned == 1
    assert pol.n_calls == 3  # 策略层实际发起三次 provider 请求
    # 双层重试全链路钉住：策略层 3 次尝试 × provider 层 3 次 HTTP，
    # 每轮退避 [0.5, 1.0]——且全程零真实睡眠
    assert pol.provider.calls == 9
    assert sleeps == [0.5, 1.0] * 3


def test_llm_policy_last_abandoned_flag_tracks_fallback():
    pol = _llm(["garbage", "still bad"], max_retries=1)
    assert pol("obs") == "U"  # 兜底动作
    assert pol.last_abandoned is True
    ok = _llm(["ACTION: L"])
    assert ok("obs") == "L"
    assert ok.last_abandoned is False


def test_worker_records_llm_abandoned_flags():
    """兜底步逐步入轨迹 metadata：失败聚类据此把兜底与真实输出区分开。"""
    from agentrl.rollout.policy import parse_countdown_action

    replies = ["garbage!", "nope", "ACTION: 0 * 1"]
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        content = queue.pop(0) if queue else replies[-1]
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    cfg = ProviderConfig(base_url="https://fake.local/v1", api_key="k", model="m")
    pol = LLMPolicy(
        provider=ChatProvider(
            config=cfg, transport=httpx.MockTransport(handler), sleep=lambda _s: None
        ),
        instruction="x",
        legal_actions=[],  # 动态合法集：解析交给专用提取器
        default_action="0 + 1",
        parser=parse_countdown_action,
        max_retries=1,
    )
    traj = collect_trajectory(Countdown([8, 4, 2], target=16), pol)
    assert traj.metadata["llm_abandoned_flags"] == [True, False]
    # 兜底动作在环境层面合法——正是旧分类把它误计为 wrong_math 的失真来源
    assert traj.metadata["step_infos"][0]["legal"] is True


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
    assert parse_countdown_action("ACTION: 0 * 1") == "0 * 1"
    assert parse_countdown_action("I choose 2 // 0 maybe") == "2 // 0"
    assert parse_countdown_action("no numbers here") is None


def test_parse_countdown_action_rejects_unknown_operators():
    """正则不能把 `/`、`++` 等环境必拒的算子伪装成已解析动作。"""
    assert parse_countdown_action("ACTION: 0 / 1") is None
    assert parse_countdown_action("ACTION: 0 ++ 1") is None


def test_collect_group_builds_fresh_stateful_policy_per_episode():
    """共享 ScriptedPolicy 会令第 2 条轨迹从序列末尾开始，必须每条新建。"""
    trajs = collect_group(SokobanMini, scripted_sokoban_policy, size=2)
    assert [t.total_reward for t in trajs] == [1.0, 1.0]
