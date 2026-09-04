import pytest

from agentrl.envs.sokoban_mini import SOLUTION, SokobanMini, run_scripted_solution


def test_scripted_solution_solves():
    steps = run_scripted_solution()
    assert steps, "参考解应至少产生一步"
    final_reward, done = steps[-1]
    assert done is True
    assert final_reward == 1.0
    assert len(steps) <= len(SOLUTION)


def test_step_after_solved_episode_raises():
    env = SokobanMini()
    env.reset()
    for action in SOLUTION:
        result = env.step(action)
    assert result.done
    with pytest.raises(RuntimeError, match="终局"):
        env.step("R")


def test_determinism():
    a = SokobanMini().reset(seed=1)
    b = SokobanMini().reset(seed=999)
    assert a == b  # 确定性环境：不同种子同状态


def test_wall_bump_is_noop():
    env = SokobanMini()
    env.reset()
    r = env.step("L")  # 玩家(2,1)左侧是墙
    assert r.reward == 0.0
    assert not r.done
    assert "POS player=(2, 1)" in r.obs


def test_invalid_action_raises():
    env = SokobanMini()
    env.reset()
    try:
        env.step("X")
        raise AssertionError("非法动作应抛 ValueError")
    except ValueError:
        pass


def test_truncation_on_random_walk():
    from agentrl.rollout.worker import collect_trajectory, random_policy

    traj = collect_trajectory(SokobanMini(), random_policy(["U", "D", "L", "R"], seed=7))
    assert traj.total_reward == 0.0  # 随机策略 200 步内不应解出（固定布局）
    assert traj.metadata["steps"] >= 50
