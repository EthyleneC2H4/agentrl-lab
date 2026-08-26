"""Rollout worker —— 薄封装：策略 × 环境 → 轨迹列表。

自研边界仅限 env wrapper / rewards / filtering / compact_env，
不自造 trainer 与分布式调度（README 已声明）。此处提供确定性脚本策略
与随机策略，供冒烟、demo 与单元测试使用。
"""

from __future__ import annotations

import random
from typing import Callable

from ..envs.base import Env
from .schema import Trajectory, Transition


def collect_trajectory(env: Env, policy, seed: int | None = None) -> Trajectory:
    """跑一条轨迹直到 done/truncated。policy(obs)->action。

    逐步 env info 快照存入 metadata["step_infos"]，供失败模式聚类等
    离线分析使用（旧轨迹文件无此键，分析侧有回退启发式）。
    策略若暴露 last_abandoned（LLMPolicy 兜底埋点），逐步记入
    metadata["llm_abandoned_flags"]——兜底动作非策略真实输出，
    失败聚类须把它们与真实尝试区分开。
    """
    obs = env.reset(seed=seed)
    traj = Trajectory(env_name=getattr(env, "name", type(env).__name__), seed=seed)
    done = False
    steps = 0
    while not done and steps < 200:
        action = policy(obs)
        result = env.step(action)
        tokens = len(obs.split())
        abandoned = getattr(policy, "last_abandoned", None)
        if abandoned is not None:
            traj.metadata.setdefault("llm_abandoned_flags", []).append(bool(abandoned))
        traj.transitions.append(
            Transition(
                obs=obs, action=action, reward=result.reward, done=result.done, tokens=tokens
            )
        )
        traj.total_reward += result.reward
        traj.total_obs_tokens += tokens
        traj.metadata.setdefault("step_infos", []).append(dict(result.info))
        done = result.done or bool(result.info.get("truncated", False))
        obs = result.obs
        steps += 1
    traj.metadata["steps"] = steps
    if result.info.get("solved"):
        traj.metadata["solved"] = True
    return traj


def collect_group(env_factory, policy, size: int, seed_base: int = 0) -> list[Trajectory]:
    """采一个 group 的 G 条轨迹。env_factory() 返回重置后的新环境。"""
    return [collect_trajectory(env_factory(), policy, seed=seed_base + i) for i in range(size)]


def scripted_policy(sequence: list[str]) -> Callable[[str], str]:
    """按固定序列出牌的策略工厂（Sokoban 参考解 demo / 冒烟用）。"""
    state = {"i": 0}

    def policy(obs: str) -> str:
        del obs
        i = min(state["i"], len(sequence) - 1)
        state["i"] += 1
        return sequence[i]

    return policy


def scripted_sokoban_policy() -> Callable[[str], str]:
    """Sokoban-mini 内置参考解策略。"""
    return scripted_policy(["R", "R", "D", "L", "D", "R"])


def random_policy(actions: list[str], seed: int = 0):
    """固定种子的随机策略（评测基线）。"""
    rng = random.Random(seed)

    def policy(obs: str) -> str:
        del obs
        return rng.choice(actions)

    return policy
