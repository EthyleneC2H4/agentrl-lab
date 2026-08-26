from agentrl.analysis.metrics import (
    aggregate_arms,
    classify_countdown_failure,
    failure_breakdown,
    mean_obs_tokens,
    solved,
    success_rate,
    token_efficiency,
)
from agentrl.rollout.schema import Trajectory, Transition


def _traj(rewards: list[float], actions: list[str] | None = None,
          infos: list[dict] | None = None) -> Trajectory:
    actions = actions if actions is not None else ["a"] * len(rewards)
    t = Trajectory(env_name="countdown")
    for i, r in enumerate(rewards):
        t.transitions.append(
            Transition(obs="NUMBERS [8]", action=actions[i], reward=r, done=False, tokens=5)
        )
    t.total_reward = sum(rewards)
    t.total_obs_tokens = 5 * len(rewards)
    if infos is not None:
        t.metadata["step_infos"] = infos
    return t


def test_solved_and_success_rate():
    good = _traj([0.0, 1.0])
    bad = _traj([0.0, 0.0])
    assert solved(good) and not solved(bad)
    assert success_rate([good, bad]) == 0.5
    assert success_rate([]) == 0.0


def test_token_metrics():
    trajs = [_traj([1.0]), _traj([0.0, 0.0])]
    assert mean_obs_tokens(trajs) == 5.0
    # 3 步 × 5 tokens，2 条解出 1 条 → 1000*1/15
    assert token_efficiency(trajs) == 1000 * 1 / 15


def test_aggregate_arms_shape():
    agg = aggregate_arms({"structured": [_traj([1.0])], "head_only": [_traj([0.0])]})
    assert set(agg["structured"]) == {"episodes", "success_rate", "mean_obs_tokens",
                                      "token_efficiency"}
    assert agg["structured"]["success_rate"] == 1.0


def test_failure_classification_with_step_infos():
    solved_t = _traj([1.0])
    assert classify_countdown_failure(solved_t) == "solved"

    fmt_err = _traj(
        [0.0], actions=["garbage"], infos=[{"legal": False}]
    )
    assert classify_countdown_failure(fmt_err) == "no_attempt"  # 全非法→未发出有效尝试

    wrong_math = _traj(
        [0.0, 0.0], actions=["0 + 1", "0 * 1"], infos=[{"legal": True}, {"legal": True}]
    )
    assert classify_countdown_failure(wrong_math) == "wrong_math"


def test_failure_classification_heuristic_fallback():
    # 无 step_infos 的旧轨迹：动作形态启发式
    legacy_fmt = _traj([0.0], actions=["what? 1"])
    assert classify_countdown_failure(legacy_fmt) == "format_error"
    legacy_math = _traj([0.0], actions=["0 + 1"])
    assert classify_countdown_failure(legacy_math) == "wrong_math"


def test_failure_breakdown_counts_all_categories():
    trajs = [_traj([1.0]), _traj([0.0], actions=["oops"], infos=[{"legal": False}])]
    breakdown = failure_breakdown(trajs)
    assert breakdown["solved"] == 1 and breakdown["no_attempt"] == 1


def test_llm_fallback_steps_not_counted_as_attempts():
    # 全弃 LLM 轨迹：每步都是兜底动作（环境判 legal=True），
    # 旧逻辑误计 wrong_math——兜底不是策略真实输出
    t = _traj([0.0, 0.0], infos=[{"legal": True}, {"legal": True}])
    t.metadata["llm_abandoned_flags"] = [True, True]
    assert classify_countdown_failure(t) == "no_attempt"


def test_mixed_genuine_and_fallback_is_wrong_math():
    t = _traj([0.0, 0.0], infos=[{"legal": True}, {"legal": True}])
    t.metadata["llm_abandoned_flags"] = [False, True]  # 第一步是真实合法尝试
    assert classify_countdown_failure(t) == "wrong_math"


def test_legacy_traj_without_flags_uses_legal_flags_only():
    t = _traj([0.0], infos=[{"legal": True}])
    assert classify_countdown_failure(t) == "wrong_math"


def test_flag_length_mismatch_falls_back_to_legal_flags():
    # 键长与步数不一致（拼接/损坏轨迹）→ 忽略 flags，不崩溃不误判
    t = _traj([0.0], infos=[{"legal": False}])
    t.metadata["llm_abandoned_flags"] = []
    assert classify_countdown_failure(t) == "no_attempt"
