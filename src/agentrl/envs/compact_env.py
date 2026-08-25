"""L3: compact_env —— 观测压缩 wrapper 与同预算对照臂（本案保底差异点）。

五种模式（★ 五臂扫描全集 SCAN_ARMS）：
- off           原样透传（无预算上界参照，不参与同预算 ε 校验）
- structured    rtk 式结构化压缩：规范化空白、绝对路径相对化、锚点行永不丢弃，
                超预算时从最低信息行开始丢（锚点行除外）
- naive_truncate  同 token 预算朴素截断：保头保尾、挖掉中段
- head_only       只保头部，尾部直接砍掉（对照臂）
- oracle        同预算知情压缩上界：只保锚点行、其余全丢（以参考白名单为真值）

因果主张靠「structured vs 同预算 naive_truncate/head_only」成立：
唯一变量是压缩策略，token 预算完全一致（见 analysis.budget_check 校验器）。
oracle 为压缩质量上界参照，同样受锚点白名单约束。
"""

from __future__ import annotations

import re
from typing import Any

from .base import Env, StepResult

MODES = ("off", "structured", "naive_truncate", "head_only")
ORACLE = "oracle"
SCAN_ARMS = (*MODES, ORACLE)
# 参与 ε 同预算校验的臂；off 即原始观测，作为 token 成本上界参照豁免
BOUNDED_ARMS = ("structured", "naive_truncate", "head_only", ORACLE)

# 锚点行：携带关键状态、永不压缩（headroomd 式白名单思想）。
# NUMBERS/ACTION_FORMAT 服务 Countdown 可解性与动作语法，缺失会使紧预算下任务不可解。
ANCHOR_PREFIXES = ("POS ", "URL:", "ERROR", "TARGET ", "STEP ", "GRID", "NUMBERS ", "ACTION_FORMAT")
_ANCHOR_PREFIXES = ANCHOR_PREFIXES  # 兼容旧私有名
_URL_RE = re.compile(r"(https?://[^/\s]+)(?:/[\w.-]+){2,}/([\w.-]+)")
_PATH_RE = re.compile(r"(?<=\s)/(?:[\w.-]+/)+([\w.-]+)")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def count_tokens(text: str) -> int:
    """简单 whitespace tokenizer（消融口径内部一致即可）。"""
    return len(text.split())


def _is_anchor(line: str) -> bool:
    return any(line.startswith(p) for p in _ANCHOR_PREFIXES)


def _normalize_line(raw: str) -> str:
    """structured/oracle 共用的行级规范化：折叠空白、URL/绝对路径相对化。"""
    line = _MULTI_SPACE_RE.sub(" ", raw).rstrip()
    line = _URL_RE.sub(r"\1/~/\2", line)
    return _PATH_RE.sub(r"~/\1", line)


def anchor_token_count(text: str) -> int:
    """规范化后锚点行 token 总量——白名单例外的判据，亦即最小可行 budget。

    与 compress_text 的 structured/oracle 分支共用同一规范化
    （_normalize_line），保证「预检下界」与「实际压缩」口径一致。
    """
    return sum(
        count_tokens(ln)
        for raw in text.splitlines()
        if (ln := _normalize_line(raw)) and _is_anchor(ln)
    )


_PAD_TOKEN = "[PAD]"


def _fit_budget(text: str, budget_tokens: int) -> str:
    """把文本精确调整到 budget_tokens：不足补 [PAD]，超出硬截断。

    同预算不变量的基石：所有 bounded 臂每步产出的 token 数严格相等
    （内容不同、成本相同），差异只剩压缩策略本身。
    """
    tokens = text.split()
    if len(tokens) > budget_tokens:
        return " ".join(tokens[:budget_tokens])
    pad = [_PAD_TOKEN] * (budget_tokens - len(tokens))
    return text.rstrip() + ("\n" + " ".join(pad) if pad else "")


def compress_text(text: str, mode: str = "structured", budget_tokens: int = 64) -> str:
    """把多行文本观测压缩到恰好 budget_tokens（off 透传不补齐）。

    bounded 四臂（structured/naive_truncate/head_only/oracle）输出 token 数
    恒等于 budget_tokens——同预算对照的严格口径。
    """
    if mode == "off":
        return text
    lines = [ln for ln in text.splitlines()]
    if mode == "structured":
        compressed = [ln for raw in lines if (ln := _normalize_line(raw))]
        anchors = [ln for ln in compressed if _is_anchor(ln)]
        rest = [ln for ln in compressed if not _is_anchor(ln)]
        used = sum(count_tokens(ln) for ln in anchors)
        if used >= budget_tokens:
            # 白名单例外：锚点本身超预算时保锚点、宁可超预算（gate 会标记不公平）
            return "\n".join(anchors)
        kept_rest: list[str] = []
        for ln in rest:
            t = count_tokens(ln)
            if used + t <= budget_tokens:
                kept_rest.append(ln)
                used += t
        return _fit_budget("\n".join(anchors + kept_rest), budget_tokens)
    if mode == ORACLE:
        # 知情上界：与 structured 相同的规范化，但非锚点行全部丢弃
        anchors_out = [
            ln for raw in lines if (ln := _normalize_line(raw)) and _is_anchor(ln)
        ]
        if sum(count_tokens(ln) for ln in anchors_out) >= budget_tokens:
            return "\n".join(anchors_out)
        return _fit_budget("\n".join(anchors_out), budget_tokens)
    if mode == "naive_truncate":
        tokens = text.split()
        marker = 1  # "..." 占 1 token
        if len(tokens) <= budget_tokens:
            out = text
        else:
            head = max((budget_tokens - marker) // 2, 0)
            tail = budget_tokens - marker - head
            out = " ".join(tokens[:head]) + "\n...\n" + " ".join(tokens[-tail:])
        return _fit_budget(out, budget_tokens)
    if mode == "head_only":
        tokens = text.split()
        marker = 2  # "...[truncated]" → "..." + "[truncated]" 共 2 token
        if len(tokens) <= budget_tokens:
            out = text
        else:
            out = " ".join(tokens[: budget_tokens - marker]) + "\n...[truncated]"
        return _fit_budget(out, budget_tokens)
    raise ValueError(f"未知压缩模式 {mode!r}，可选 {SCAN_ARMS}")


class ObservationCompressionWrapper:
    """包装任意文本观测环境，按模式压缩观测；记录压缩统计供消融分析。"""

    def __init__(self, env: Env, mode: str = "structured", budget_tokens: int = 64) -> None:
        if mode not in SCAN_ARMS:
            raise ValueError(f"mode 必须是 {SCAN_ARMS}")
        self.env = env
        self.mode = mode
        self.budget_tokens = budget_tokens
        self.last_original_tokens = 0
        self.last_compressed_tokens = 0
        self.total_original_tokens = 0
        self.total_compressed_tokens = 0
        self.total_anchor_lines = 0  # 原始观测中锚点行总数（存活率分母）
        self.total_anchor_kept = 0  # 压缩后仍存活的锚点行数（分子）
        # 透传环境的其他属性（如 action_space_size）
        for attr in ("name",):
            setattr(self, attr, getattr(env, attr))

    def compression_ratio(self) -> float:
        if self.total_original_tokens == 0:
            return 0.0
        return 1.0 - self.total_compressed_tokens / self.total_original_tokens

    def anchor_survival_rate(self) -> float:
        """锚点信息存活率：压缩后仍可见的锚点行 / 原始锚点行（Phase D 指标之一）。"""
        if self.total_anchor_lines == 0:
            return 0.0
        return self.total_anchor_kept / self.total_anchor_lines

    def reset(self, seed: int | None = None) -> str:
        obs = self.env.reset(seed=seed)
        return self._transform(obs)

    def step(self, action: str) -> StepResult:
        result = self.env.step(action)
        return StepResult(
            obs=self._transform(result.obs),
            reward=result.reward,
            done=result.done,
            info=dict(result.info),
        )

    def _transform(self, obs: Any) -> str:
        text = obs if isinstance(obs, str) else str(obs)
        original = count_tokens(text)
        out = compress_text(text, self.mode, self.budget_tokens)
        comp = count_tokens(out)
        self.total_anchor_lines += sum(
            1 for ln in text.splitlines() if _is_anchor(ln)
        )
        self.total_anchor_kept += sum(1 for ln in out.splitlines() if _is_anchor(ln))
        self.last_original_tokens = original
        self.last_compressed_tokens = comp
        self.total_original_tokens += original
        self.total_compressed_tokens += comp
        return out
