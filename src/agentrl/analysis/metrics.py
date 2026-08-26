"""消融指标层 —— 成功率 / token 效率 / 锚点存活率 / 失败模式聚类。

全部纯离线计算：输入轨迹集合（JSONL 读回即可），输出聚合表 dict。
Phase D 主表与 Phase C 失败案例 notebook 都消费本模块。
"""

from __future__ import annotations

from collections import Counter
from statistics import fmean

from ..envs.countdown import OPS
from ..rollout.schema import Trajectory


def solved(traj: Trajectory) -> bool:
    """outcome 口径的解出判定：metadata.solved 优先，回退总奖励。"""
    return bool(traj.metadata.get("solved", False)) or traj.total_reward >= 1.0


def success_rate(trajs: list[Trajectory]) -> float:
    if not trajs:
        return 0.0
    return sum(1 for t in trajs if solved(t)) / len(trajs)


def mean_obs_tokens(trajs: list[Trajectory]) -> float:
    """平均每步观测 token 数（压缩后口径；token 效率的分母侧）。"""
    steps = [t.tokens for traj in trajs for t in traj.transitions]
    return fmean(steps) if steps else 0.0


def token_efficiency(trajs: list[Trajectory]) -> float:
    """每千观测 token 换来的成功率（成本-性能前沿的一维摘要）。"""
    total = sum(t.tokens for traj in trajs for t in traj.transitions)
    if total == 0:
        return 0.0
    return sum(1 for t in trajs if solved(t)) / total * 1000.0


def aggregate_arms(trajs_by_arm: dict[str, list[Trajectory]]) -> dict[str, dict[str, float]]:
    """五臂扫描主表：臂 → {success_rate, mean_obs_tokens, token_efficiency}。"""
    return {
        arm: {
            "episodes": len(trajs),
            "success_rate": round(success_rate(trajs), 4),
            "mean_obs_tokens": round(mean_obs_tokens(trajs), 2),
            "token_efficiency": round(token_efficiency(trajs), 4),
        }
        for arm, trajs in trajs_by_arm.items()
    }


def classify_countdown_failure(traj: Trajectory) -> str:
    """Countdown 单条失败轨迹的错误模式聚类（Phase C notebook 用）。

    - no_attempt   ：一条合法动作都没发出（格式错/未理解规则）。LLM 轨迹中
                    重试耗尽后的兜底动作不算合法尝试（llm_abandoned_flags 标记，
                    worker 逐步记录）——否则全弃轨迹会被误计为 wrong_math；
    - format_error ：存在动作但全部非法（解析/格式问题；仅旧无 info 轨迹的
                    启发式分支可达，LLM 兜底场景归入 no_attempt）；
    - wrong_math   ：有真实合法运算但没凑出目标（搜索错/算错）。
    """
    if solved(traj):
        return "solved"
    infos = traj.metadata.get("step_infos")
    legal_flags: list[bool] | None = None
    if isinstance(infos, list):
        legal_flags = [bool(i.get("legal", False)) for i in infos if isinstance(i, dict)]
    if not traj.actions():
        return "no_attempt"
    if legal_flags is not None:
        abandoned = traj.metadata.get("llm_abandoned_flags")
        if isinstance(abandoned, list) and len(abandoned) == len(legal_flags):
            genuine = [
                legal and not ab for legal, ab in zip(legal_flags, abandoned)
            ]
            return "no_attempt" if not any(genuine) else "wrong_math"
        return "no_attempt" if not any(legal_flags) else "wrong_math"
    # 无逐步 info 时用启发式：动作形如 "i op j" 且算子合法视为尝试过
    looked_legal = [
        a for a in traj.actions() if len(a.split()) == 3 and a.split()[1] in OPS
    ]
    return "format_error" if not looked_legal else "wrong_math"


def failure_breakdown(trajs: list[Trajectory]) -> dict[str, int]:
    """一批 Countdown 轨迹的失败模式计数（含 solved）。"""
    counts: Counter[str] = Counter(classify_countdown_failure(t) for t in trajs)
    return dict(counts)
