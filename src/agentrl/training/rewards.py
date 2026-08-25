"""三种 reward 粒度：outcome EM / turn-level / mixed。

- outcome：只在轨迹终局判一次对错（稀疏）。
- turn-level：每步给过程奖励（此处以「该步动作是否处于参考解前缀」为
  可验证的过程信号；真实 L2 场景替换为检索命中/中间断言）。
- mixed：outcome + λ·turn 均值。
"""

from __future__ import annotations

from ..rollout.schema import Trajectory


def outcome_reward(traj: Trajectory, gold_answer: str = "solved") -> float:
    """终局 EM：solved 信息位为真且总奖励>0 记 1 分。"""
    solved = bool(traj.metadata.get("solved", False)) or traj.total_reward > 0.5
    answer = str(traj.metadata.get("answer", "solved"))
    em = 1.0 if answer == gold_answer else 0.0
    return 1.0 if (em > 0 and solved) or (em > 0 and traj.total_reward >= 1.0) else 0.0


def turn_level_rewards(traj: Trajectory, reference_actions: list[str]) -> list[float]:
    """每步过程奖励：动作与参考解同位置一致记 1，否则 0（可验证过程信号 mini 版）。"""
    acts = traj.actions()
    return [
        1.0 if i < len(reference_actions) and a == reference_actions[i] else 0.0
        for i, a in enumerate(acts)
    ]


def mixed_reward(traj: Trajectory, reference_actions: list[str], lam: float = 0.3) -> float:
    """mixed = outcome + lam * mean(turn_level)。"""
    outcome = outcome_reward(traj)
    turns = turn_level_rewards(traj, reference_actions)
    mean_turn = sum(turns) / len(turns) if turns else 0.0
    return outcome + lam * mean_turn
