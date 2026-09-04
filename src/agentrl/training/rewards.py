"""旧文本策略的离线诊断 reward；正式训练只用环境 outcome/verified progress。

- outcome：只在轨迹终局判一次对错（稀疏）。
`turn_level_rewards` 与 `mixed_reward` 只为历史 smoke 分析兼容保留，不可作为
`reward_mode`；训练配置传入 turn/mixed 会直接给出迁移错误。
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
