from agentrl.analysis.diagnostics import (
    echo_trap_ratio,
    entropy_from_counts,
    group_variance_series,
    policy_entropy,
    stability_report,
)
from agentrl.rollout.schema import Trajectory, Transition
from agentrl.training.rewards import mixed_reward, outcome_reward, turn_level_rewards


def _traj(actions, total_reward=1.0, solved=True):
    n = len(actions)
    return Trajectory(
        env_name="sokoban-mini",
        transitions=[
            Transition(obs="o", action=a, reward=1.0 if i == n - 1 else 0.0, done=i == n - 1)
            for i, a in enumerate(actions)
        ],
        total_reward=total_reward,
        metadata={"solved": solved},
    )


def test_outcome_reward_binary():
    assert outcome_reward(_traj(["R", "R"])) == 1.0
    assert outcome_reward(_traj(["U", "D"], total_reward=0.0, solved=False)) == 0.0


def test_turn_level_prefix_match():
    traj = _traj(["R", "X", "D"])
    rewards = turn_level_rewards(traj, ["R", "D", "L"])
    assert rewards == [1.0, 0.0, 0.0]  # 仅第一位与参考解一致


def test_mixed_reward_combines():
    traj = _traj(["R", "R", "D", "L", "D", "R"])
    ref = ["R", "R", "D", "L", "D", "R"]
    # 全对：outcome 1 + 0.3*1 = 1.3
    assert abs(mixed_reward(traj, ref, lam=0.3) - 1.3) < 1e-9


def test_entropy_bounds():
    assert entropy_from_counts([10]) == 0.0            # 塌缩
    assert entropy_from_counts([1, 1, 1, 1]) > 1.3     # 接近均匀
    assert entropy_from_counts([]) == 0.0


def test_echo_trap_detects_loop():
    loop = [_traj(["U", "D", "L"] * 4) for _ in range(2)]
    diverse = [_traj(["U", "D", "L", "R", "U", "D"]) for _ in range(2)]
    assert echo_trap_ratio(loop) > echo_trap_ratio(diverse)


def test_echo_trap_counts_overlapping_windows_by_union_not_double_counting():
    trajectory = _traj(["A", "A", "A", "B"])
    assert echo_trap_ratio([trajectory], ngram=2) == 0.75


def test_group_variance_series_and_report():
    trajs = [_traj(["R", "R"]), _traj(["U", "D"], total_reward=0.0, solved=False)]
    groups = [[1.0, 1.0], [0.0, 1.0]]
    series = group_variance_series(groups)
    assert series[0] == 0.0 and series[1] == 0.25
    report = stability_report(trajs, groups)
    assert set(report) == {
        "policy_entropy",
        "echo_trap_ratio_3gram",
        "group_variances",
        "mean_group_variance",
    }


def test_policy_entropy_aggregates_actions():
    trajs = [_traj(["A", "A"]), _traj(["B"])]
    h = policy_entropy(trajs)
    assert 0 < h < 1.0  # 2:1 分布的熵介于 0 与 ln2 之间
