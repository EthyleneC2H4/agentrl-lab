"""P1-4：SNR 组过滤训练侧接线 —— 单列合成 reward func（离线可测，零 trl 依赖）。

定案依据（TRL v1.10 调研结论，详见 train/README「SNR 过滤接线方案」）：
- reward func 对某行返回 None 且**所有**奖励列皆 None → 该行进入 unscorable_mask：
  剔出组 baseline（nanmean/nanstd 忽略）、advantage 强制 0（官方文档化语义）；
- 多奖励列并存时单列返回 None 无效（nansum 合成，其余列照常计分）
  → 本模块把 outcome + 格式分合成单列后再做组过滤；
- adapter 奖励方法命名为 `_outcome_reward`：避开 get_reward 自动包装
  （防多列）与公开方法被注册为模型可调用工具。

组连续性前提：单进程下 RepeatSampler 保证同组行连续排列；本实验室限定单卡，
成立。多卡场景本函数会因局部切片不整除而显式报错（见 _group_scores）。
None 语义与分组连续性须在上卡冒烟时实测验证（P0-1 预留项）。
"""

from __future__ import annotations

from collections.abc import Callable
from statistics import pvariance

from agentrl.training.filtering import group_keep_mask
from agentrl.training.grpo import compute_group_advantages

_VALID_MODES = ("off", "variance", "snr")


def _has_structured_tool_call(completion: object) -> bool:
    if isinstance(completion, list):
        return any(_has_structured_tool_call(item) for item in completion)
    if not isinstance(completion, dict):
        return False
    calls = completion.get("tool_calls")
    if not isinstance(calls, list) or not calls:
        return False
    for call in calls:
        if not isinstance(call, dict):
            return False
        function = call.get("function")
        if not isinstance(function, dict) or function.get("name") not in {"move", "combine"}:
            return False
    return True


def normalize_mode(mode: object) -> str:
    """归一化 snr_filter 取值。

    yaml 1.1 把裸 `off` 解析成布尔 False——直接 str() 成 "False" 会让训练在
    首个 batch 才炸「未知 mode」；此处就地兜住，歧义值早失败。
    """
    if mode is False:
        return "off"
    if mode is True:
        raise ValueError(
            "snr_filter 是布尔 true：无法判断应为 variance 还是 snr，"
            "请在 yaml 写成带引号的字符串（off/variance/snr）"
        )
    text = str(mode)
    if text not in _VALID_MODES:
        raise ValueError(f"未知 snr_filter mode: {text}（可选 {','.join(_VALID_MODES)}）")
    return text


def build_snr_reward_func(
    num_generations: int,
    mode: str = "off",
    min_var: float = 1e-4,
    min_snr: float = 1.0,
) -> Callable[..., list[float | None]]:
    """构造 TRL reward func：outcome+格式分合成单列，按组做 SNR/方差过滤。

    返回的函数符合 TRL 文档签名约定（prompts, completions, environments=..., **kw）：
    - mode="off"      ：组全保留直通，不产生 None（消融对照臂；与旧双列求和的
                        逐值等价已由单测断言，端到端一致性列入上卡必验④）；
    - mode="variance" ：组内方差 < min_var 的死组整组返回 None（剔出 loss/baseline）；
    - mode="snr"      ：整批 SNR < min_snr 时全弃，否则同 variance 规则
                        （min_var 同样生效）。

    埋点：函数属性 `last_stats` 记录最近一步的 n_groups/n_kept/batch_snr，
    供训练循环日志或 Phase E 稳定性诊断读取。
    """
    if num_generations < 1:
        raise ValueError(f"num_generations 必须 >=1（当前 {num_generations}）")
    mode = normalize_mode(mode)

    def snr_reward_func(
        prompts, completions, environments=None, **kwargs
    ) -> list[float | None]:
        del prompts
        if environments is None:
            raise ValueError(
                "snr_reward_func 需要 environments kwarg（environment_factory 路径）；"
                "非 agentic 路径请直接用 env_adapter.format_action_reward"
            )
        if len(environments) != len(completions):
            raise ValueError(
                f"environments({len(environments)}) 与 completions({len(completions)}) 数量不一致"
            )
        scores = [
            env._training_reward() if hasattr(env, "_training_reward") else env._outcome_reward()
            for env in environments
        ]
        # 三模式统一走分组路径：off 组全保留 → 输出与直通逐值相等，
        # last_stats 语义三模式同构（n_groups/n_kept 均以「组」为单位）
        groups = _group_scores(scores, num_generations)
        keep, stats = group_keep_mask(groups, mode=mode, min_var=min_var, min_snr=min_snr)
        flat_advantages = [value for group in groups for value in compute_group_advantages(group)]
        stats["zero_variance_groups"] = sum(pvariance(group) < min_var for group in groups)
        stats["n_dropped"] = stats["n_groups"] - stats["n_kept"]
        stats["advantage_std"] = (
            pvariance(flat_advantages) ** 0.5 if len(flat_advantages) > 1 else 0.0
        )
        stats["zero_advantage_fraction"] = (
            sum(abs(value) <= 1e-12 for value in flat_advantages) / len(flat_advantages)
            if flat_advantages
            else 0.0
        )
        stats["structured_call_fraction"] = (
            sum(_has_structured_tool_call(completion) for completion in completions)
            / len(completions)
            if completions
            else 0.0
        )
        snr_reward_func.last_stats = stats
        log_metric = kwargs.get("log_metric")
        if callable(log_metric):
            for name, value in stats.items():
                log_metric(f"snr/{name}", float(value))
        out: list[float | None] = []
        for g, keep_g in enumerate(keep):
            out.extend(groups[g] if keep_g else [None] * num_generations)
        return out

    snr_reward_func.last_stats = {
        "n_groups": 0,
        "n_kept": 0,
        "n_dropped": 0,
        "batch_snr": 0.0,
        "zero_variance_groups": 0,
        "advantage_std": 0.0,
        "zero_advantage_fraction": 0.0,
        "structured_call_fraction": 0.0,
    }
    return snr_reward_func


def _group_scores(scores: list[float], num_generations: int) -> list[list[float]]:
    """按 RepeatSampler 连续分组约定切成 G 行一组；不整除即配置错误。"""
    if len(scores) % num_generations:
        raise ValueError(
            f"批大小 {len(scores)} 不能被 num_generations={num_generations} 整除"
            "（多卡局部切片或配置错误；本模块仅支持单卡路径）"
        )
    return [scores[i : i + num_generations] for i in range(0, len(scores), num_generations)]
