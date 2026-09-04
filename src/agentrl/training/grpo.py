"""GRPO 组相对优势 —— 纯 Python 算法逻辑参考实现（不含 torch）。

⚠️ 诚实边界：本模块只实现 GRPO 的**核心数学逻辑**（组内优势归一化、
零梯度组识别、KL 惩罚占位），不做真实权重更新。真实训练路径为
TRL GRPOTrainer + LoRA（v1.0 固定 use_vllm=false），见 README Roadmap。
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import fmean, pvariance


@dataclass(frozen=True)
class GRPOConfig:
    group_size: int = 8          # G：每组 rollout 数
    kl_coef: float = 1e-3        # KL 惩罚系数（0 关闭）
    min_group_var: float = 1e-4  # 低于该方差的组视为无信号组


def compute_group_advantages(rewards: list[float]) -> list[float]:
    """组内 zero-mean / unit-variance（总体方差 ddof=0）。

    全同 reward 的组返回全 0（无梯度信号）——这正是多轮 GRPO
    优势同质化问题的来源，也是 filtering 存在的理由。
    """
    if not rewards:
        return []
    n = len(rewards)
    mu = fmean(rewards)
    var = pvariance(rewards)
    if var < 1e-12:
        return [0.0] * n
    std = var ** 0.5
    return [(r - mu) / std for r in rewards]


def grpo_diagnostics(
    groups: list[list[float]], config: GRPOConfig | None = None
) -> dict[str, object]:
    """对一个 batch 的若干 reward 组计算诊断量（不更新任何权重）。"""
    cfg = config or GRPOConfig()
    if cfg.group_size < 1:
        raise ValueError(f"group_size 必须 >=1（当前 {cfg.group_size}）")
    all_advs: list[list[float]] = []
    zero_groups = 0
    for index, g in enumerate(groups):
        if not g:
            raise ValueError(f"第 {index} 个为空 reward group")
        if len(g) != cfg.group_size:
            raise ValueError(
                f"第 {index} 个 reward group 长度={len(g)}，与 group_size={cfg.group_size} 不一致"
            )
        advs = compute_group_advantages(g)
        all_advs.append(advs)
        if pvariance(g) < cfg.min_group_var:
            zero_groups += 1
    flat = [a for advs in all_advs for a in advs]
    return {
        "num_groups": len(groups),
        "group_size": cfg.group_size,
        "zero_gradient_groups": zero_groups,
        "zero_gradient_ratio": round(zero_groups / len(groups), 4) if groups else 0.0,
        "mean_abs_advantage": round(fmean([abs(a) for a in flat]), 6) if flat else 0.0,
        "advantage_std": round(pvariance(flat) ** 0.5, 6) if len(flat) > 1 else 0.0,
        "kl_coef": cfg.kl_coef,
    }
