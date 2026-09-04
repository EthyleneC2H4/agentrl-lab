"""同预算校验器 —— 五臂扫描的防致命伤闸门（Phase D 前置）。

主张「结构化压缩优于朴素截断」前必须先证明比较发生在严格相同 token 预算下：
各压缩臂逐步观测 token 数两两差异 ≤ ε。off（原始观测）作为成本上界参照豁免。
"""

from __future__ import annotations

from itertools import combinations

from ..envs.compact_env import BOUNDED_ARMS


def check_same_budget(
    step_tokens_by_arm: dict[str, list[int]], eps: float = 0.0
) -> dict[str, object]:
    """校验各 bounded 臂逐步 token 数是否一致（差 ≤ ε）。

    返回报告 dict；`ok` 为 False 时 `violations` 给出 (arm_a, arm_b, step, diff)。
    """
    violations: list[tuple[str, str, int, float]] = []
    arms = [a for a in BOUNDED_ARMS if a in step_tokens_by_arm]
    if len(arms) < 2:
        return {
            "ok": len(arms) <= 1,
            "arms_checked": arms,
            "num_steps": None,
            "max_diff": 0.0,
            "eps": eps,
            "violations": [],
            "length_mismatches": {},
        }
    lengths = {a: len(step_tokens_by_arm[a]) for a in arms}
    length_mismatches = lengths if len(set(lengths.values())) > 1 else {}
    num_steps = min(lengths.values())
    max_diff = 0.0
    for step in range(num_steps):
        for a, b in combinations(arms, 2):
            diff = abs(step_tokens_by_arm[a][step] - step_tokens_by_arm[b][step])
            max_diff = max(max_diff, diff)
            if diff > eps:
                violations.append((a, b, step, diff))
    return {
        "ok": not violations and not length_mismatches,
        "arms_checked": arms,
        "num_steps": num_steps,
        "max_diff": round(max_diff, 6),
        "eps": eps,
        "violations": violations[:50],
        "length_mismatches": length_mismatches,
    }
