"""五臂扫描引擎 —— Phase D 的 CPU 侧完整实现（上卡前即可全流程验证）。

对 (环境 × 压缩臂 × 种子 × 回合) 采轨迹：唯一变量是压缩策略，
token 预算严格相等由同预算闸门强制（违例直接判扫描无效）。
产出：每臂 JSONL 轨迹 + 聚合主表 + 锚点存活率 + 预算门报告。

策略通过 llm_factory 注入以保持本模块零网络依赖；
离线默认 random/scripted 即可端到端复跑全部代码路径。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from ..envs.compact_env import (
    BOUNDED_ARMS,
    ORACLE,
    SCAN_ARMS,
    ObservationCompressionWrapper,
    anchor_token_count,
)
from ..envs.countdown import Countdown
from ..envs.sokoban_mini import SokobanMini
from ..rollout.policy import (
    LLMPolicy,
    Policy,
    countdown_random_policy,
    parse_countdown_action,
    scripted_sokoban_policy,
)
from ..rollout.schema import Trajectory, save_trajectories
from ..rollout.worker import collect_trajectory, random_policy
from .budget_check import check_same_budget
from .metrics import aggregate_arms

ENVS = ("sokoban", "countdown")

PolicyFactory = Callable[[int], Policy]

# 依赖锚点白名单的两个臂：预算低于锚点总量时会触发白名单例外超预算
_ANCHOR_ARMS = ("structured", ORACLE)
_PROBE_MAX_STEPS = 200  # 与 worker.collect_trajectory 的硬上限对齐


def probe_anchor_floor(env_name: str, seeds: list[int]) -> int:
    """P0-3 预检探测：随机策略走一遍各种子，返回观测锚点 token 总量最大值。

    这是预算下界的估计（真实策略的状态轨迹可能不同，最终裁决仍是预算门）；
    探测只做本地 env.step、零网络开销，目的是把「跑完才发现违例」
    提前到「启动即拦截」，避免上卡后烧钱试错。
    """
    worst = 0
    for seed in seeds:
        env = _make_env(env_name)
        pol = _make_policy(env_name, "random", seed, None)
        obs = env.reset(seed=seed)
        worst = max(worst, anchor_token_count(obs))
        done, steps = False, 0
        while not done and steps < _PROBE_MAX_STEPS:
            result = env.step(pol(obs))
            worst = max(worst, anchor_token_count(result.obs))
            done = result.done or bool(result.info.get("truncated", False))
            steps += 1
    return worst


def _make_env(env_name: str):
    if env_name == "sokoban":
        return SokobanMini(verbose_obs=True)
    if env_name == "countdown":
        return Countdown([8, 4, 2], target=16)
    raise ValueError(f"未知环境 {env_name!r}，可选 {ENVS}")


SOKOBAN_LLM_INSTRUCTION = (
    "你控制 6x6 网格上的仓库机器人，把箱子($)推到目标(*)。每次沿 U/D/L/R 方向调用 move。"
    "禁止输出 None、解释或思考过程。\n示例:\nACTION: D"
)

COUNTDOWN_LLM_INSTRUCTION = (
    "你用 + - * // 把 NUMBERS 凑成 TARGET。每步输出一个动作，形如 `i op j`。"
    "禁止输出 None、解释或思考过程。\n示例:\nACTION: 0 + 1"
)


def _make_llm_policy(env_name: str, provider, seed: int) -> Policy:
    if env_name == "sokoban":
        return LLMPolicy(
            provider=provider,
            instruction=SOKOBAN_LLM_INSTRUCTION,
            legal_actions=["U", "D", "L", "R"],
            default_action="R",
            seed=seed,
            max_retries=1,
            temperature=0.7,
        )
    return LLMPolicy(
        provider=provider,
        instruction=COUNTDOWN_LLM_INSTRUCTION,
        legal_actions=[],  # 动作空间随状态变化，解析交给专用多词提取器
        default_action="0 + 1",
        seed=seed,
        parser=parse_countdown_action,
        max_retries=1,
        temperature=0.7,
    )


def _make_policy(
    env_name: str, kind: str, seed: int, llm_factory: PolicyFactory | None
) -> Policy:
    """每个回合新建策略实例，避免脚本策略计数器跨回合串状态。"""
    if kind == "llm":
        if llm_factory is None:
            raise ValueError("policy=llm 需要 llm_factory（含可用 provider）")
        return llm_factory(seed)
    if env_name == "countdown":
        return countdown_random_policy(seed=seed)
    if kind == "scripted":
        return scripted_sokoban_policy()
    return random_policy(["U", "D", "L", "R"], seed=seed)


def run_scan(
    env_name: str,
    arms: list[str],
    budget_tokens: int,
    episodes: int,
    seeds: list[int],
    policy_kind: str = "random",
    out_dir: str | Path = "runs/scan",
    llm_factory: PolicyFactory | None = None,
) -> dict[str, object]:
    """执行扫描并落盘；返回报告 dict。预算门违例时报告 ok=False（调用方决定是否硬失败）。"""
    if env_name not in ENVS:
        raise ValueError(f"未知环境 {env_name!r}，可选 {ENVS}")
    if policy_kind not in ("random", "scripted", "llm"):
        raise ValueError(f"未知 policy {policy_kind!r}，可选 random|scripted|llm")
    unknown = [a for a in arms if a not in SCAN_ARMS]
    if unknown:
        raise ValueError(f"未知压缩臂 {unknown}，可选 {SCAN_ARMS}")
    if not seeds or episodes <= 0:
        raise ValueError("seeds 不能为空且 episodes>0")
    if budget_tokens < 1:
        # _fit_budget 对 budget<1 会产出全空观测，「严格相等」被空洞满足
        raise ValueError(f"budget_tokens 必须 >=1（当前 {budget_tokens}）")
    if policy_kind == "scripted" and env_name == "countdown":
        raise ValueError("countdown 无参考解脚本策略，请用 random/llm")

    # P0-3 预检：锚点臂的 budget 必须不低于锚点 token 下界，否则启动即拦截
    floor: int | None = None
    anchor_arms = [a for a in _ANCHOR_ARMS if a in arms]
    if anchor_arms:
        floor = probe_anchor_floor(env_name, seeds)
        if budget_tokens < floor:
            raise ValueError(
                f"预检拦截：budget_tokens={budget_tokens} 低于锚点 token 下界 {floor}，"
                f"{anchor_arms} 将触发白名单例外超预算、gate 必判扫描无效。"
                f"最小可行 budget={floor}，请提高后重跑。"
            )

    base = Path(out_dir) / env_name
    base.mkdir(parents=True, exist_ok=True)
    trajs_by_arm: dict[str, list[Trajectory]] = {arm: [] for arm in arms}
    anchor_totals: dict[str, tuple[int, int]] = {arm: (0, 0) for arm in arms}
    # (seed, episode) → arm → 每步压缩后 token 序列（预算门输入）
    step_tokens: dict[tuple[int, int], dict[str, list[int]]] = {}

    for seed in seeds:
        for ep in range(episodes):
            unit_seed = seed * 1000 + ep
            for arm in arms:
                wrapper = ObservationCompressionWrapper(
                    _make_env(env_name), mode=arm, budget_tokens=budget_tokens
                )
                pol = _make_policy(env_name, policy_kind, unit_seed, llm_factory)
                traj = collect_trajectory(wrapper, pol, seed=unit_seed)
                if policy_kind == "llm" and int(getattr(pol, "n_abandoned", 0)) > 0:
                    raise ValueError(
                        "LLM provider/解析失败曾触发默认动作；"
                        "本次 scan 失效且不得标记为 LLM 数据"
                    )
                traj.metadata.update(
                    {"arm": arm, "budget_tokens": budget_tokens, "policy": policy_kind}
                )
                trajs_by_arm[arm].append(traj)
                lo, kept = anchor_totals[arm]
                anchor_totals[arm] = (
                    lo + wrapper.total_anchor_lines,
                    kept + wrapper.total_anchor_kept,
                )
                slot = step_tokens.setdefault((seed, ep), {})
                slot[arm] = [t.tokens for t in traj.transitions]

    for arm in arms:
        save_trajectories(trajs_by_arm[arm], base / f"{arm}.jsonl")

    violations: list[tuple[str, str, int, float]] = []
    max_diff = 0.0
    for (_seed, _ep), slot in sorted(step_tokens.items()):
        gate = check_same_budget(slot)
        violations.extend(gate["violations"])
        max_diff = max(max_diff, float(gate["max_diff"]))
    budget_gate = {
        "arms_checked": [a for a in BOUNDED_ARMS if a in arms],
        "units_checked": len(step_tokens),
        "max_diff": round(max_diff, 6),
        "ok": not violations,
        "violations_sample": violations[:20],
    }

    agg = aggregate_arms(trajs_by_arm)
    for arm in arms:
        lines, kept = anchor_totals[arm]
        agg[arm]["anchor_survival_rate"] = (
            round(kept / lines, 4) if lines else 0.0
        )

    report = {
        "env": env_name,
        "budget_tokens": budget_tokens,
        "episodes": episodes * len(seeds),
        "seeds": seeds,
        "policy": policy_kind,
        "anchor_floor_probe": floor,
        "per_arm": agg,
        "budget_gate": budget_gate,
    }
    (base / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
