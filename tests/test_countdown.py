import pytest

from agentrl.envs.countdown import Countdown


def _play(numbers, target, actions):
    env = Countdown(numbers, target)
    env.reset()
    results = [env.step(a) for a in actions]
    return results


def test_solve_two_steps():
    rs = _play([8, 4, 2], 16, ["0 * 1", "0 // 1"])
    assert rs[0].info["legal"] is True
    assert rs[-1].reward == 1.0
    assert rs[-1].done is True


def test_step_after_terminal_episode_raises():
    env = Countdown([8, 4], 12)
    env.reset()
    assert env.step("0 + 1").done
    with pytest.raises(RuntimeError, match="终局"):
        env.step("0 + 1")


def test_illegal_division_ends_with_zero():
    # 8 // 3 不整除 → 非法，终局 reward 0
    rs = _play([8, 3], 5, ["0 // 1"])
    assert rs[0].info["legal"] is False
    assert rs[0].reward == 0.0
    assert rs[0].done is True


def test_unreachable_target_zero():
    rs = _play([2, 2], 5, ["0 + 1"])  # 只能得到 4 或 0
    assert rs[-1].reward == 0.0
    assert rs[-1].done is True


def test_malformed_action_is_terminal_noop():
    rs = _play([8, 4], 12, ["garbage"])
    assert rs[0].reward == 0.0
    assert rs[0].info["legal"] is False


def test_needs_two_numbers():
    with pytest.raises(ValueError):
        Countdown([5], 5)
