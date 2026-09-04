import pytest

from agentrl.envs.base import StepResult
from agentrl.rollout.worker import collect_trajectory


class _NeverDoneEnv:
    name = "never-done"

    def reset(self, seed=None):
        del seed
        return "STEP 0"

    def step(self, action):
        del action
        return StepResult(obs="STEP next", reward=0.0, done=False)


def test_worker_marks_its_own_step_limit_as_truncation():
    traj = collect_trajectory(_NeverDoneEnv(), lambda _obs: "wait", max_steps=3)
    assert len(traj.transitions) == 3
    assert traj.metadata["truncated"] is True
    assert traj.metadata["terminal_reason"] == "worker_limit"


def test_worker_rejects_nonpositive_step_limit():
    with pytest.raises(ValueError, match="max_steps"):
        collect_trajectory(_NeverDoneEnv(), lambda _obs: "wait", max_steps=0)
