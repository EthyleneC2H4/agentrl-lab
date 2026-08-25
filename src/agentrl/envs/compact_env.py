"""L3: compact_env —— 观测压缩 wrapper 与同预算对照臂（本案保底差异点）。

四种模式：
- off           原样透传
- structured    rtk 式结构化压缩：规范化空白、绝对路径相对化、锚点行永不丢弃，
                超预算时从最低信息行开始丢（锚点行除外）
- naive_truncate  同 token 预算朴素截断：保头保尾、挖掉中段
- head_only       只保头部，尾部直接砍掉（对照臂）

因果主张靠「structured vs 同预算 naive_truncate/head_only」成立：
唯一变量是压缩策略，token 预算完全一致。
"""

from __future__ import annotations

import re
from typing import Any

from .base import Env, StepResult

MODES = ("off", "structured", "naive_truncate", "head_only")

# 锚点行：携带关键状态、永不压缩（headroomd 式白名单思想）
_ANCHOR_PREFIXES = ("POS ", "URL:", "ERROR", "TARGET ", "STEP ", "GRID")
_URL_RE = re.compile(r"(https?://[^/\s]+)(?:/[\w.-]+){2,}/([\w.-]+)")
_PATH_RE = re.compile(r"(?<=\s)/(?:[\w.-]+/)+([\w.-]+)")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def count_tokens(text: str) -> int:
    """简单 whitespace tokenizer（消融口径内部一致即可）。"""
    return len(text.split())


def _is_anchor(line: str) -> bool:
    return any(line.startswith(p) for p in _ANCHOR_PREFIXES)


def compress_text(text: str, mode: str = "structured", budget_tokens: int = 64) -> str:
    """把多行文本观测压缩到 budget_tokens 以内（off 透传）。"""
    if mode == "off":
        return text
    lines = [ln for ln in text.splitlines()]
    if mode == "structured":
        compressed: list[str] = []
        for raw in lines:
            line = _MULTI_SPACE_RE.sub(" ", raw).rstrip()
            line = _URL_RE.sub(r"\1/~/\2", line)
            line = _PATH_RE.sub(r"~/\1", line)
            if line and (line.strip() == "" or not line.strip()):
                continue
            if line:
                compressed.append(line)
        anchors = [ln for ln in compressed if _is_anchor(ln)]
        rest = [ln for ln in compressed if not _is_anchor(ln)]
        used = sum(count_tokens(ln) for ln in anchors)
        kept_rest: list[str] = []
        for ln in rest:
            t = count_tokens(ln)
            if used + t <= budget_tokens:
                kept_rest.append(ln)
                used += t
        return "\n".join(anchors + kept_rest)
    if mode == "naive_truncate":
        tokens = text.split()
        if len(tokens) <= budget_tokens:
            return text
        head = budget_tokens // 2
        tail = budget_tokens - head
        return " ".join(tokens[:head]) + "\n...\n" + " ".join(tokens[-tail:])
    if mode == "head_only":
        tokens = text.split()
        if len(tokens) <= budget_tokens:
            return text
        return " ".join(tokens[:budget_tokens]) + "\n...[truncated]"
    raise ValueError(f"未知压缩模式 {mode!r}，可选 {MODES}")


class ObservationCompressionWrapper:
    """包装任意文本观测环境，按模式压缩观测；记录压缩统计供消融分析。"""

    def __init__(self, env: Env, mode: str = "structured", budget_tokens: int = 64) -> None:
        if mode not in MODES:
            raise ValueError(f"mode 必须是 {MODES}")
        self.env = env
        self.mode = mode
        self.budget_tokens = budget_tokens
        self.last_original_tokens = 0
        self.last_compressed_tokens = 0
        self.total_original_tokens = 0
        self.total_compressed_tokens = 0
        # 透传环境的其他属性（如 action_space_size）
        for attr in ("name",):
            setattr(self, attr, getattr(env, attr))

    def compression_ratio(self) -> float:
        if self.total_original_tokens == 0:
            return 0.0
        return 1.0 - self.total_compressed_tokens / self.total_original_tokens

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
        self.last_original_tokens = original
        self.last_compressed_tokens = comp
        self.total_original_tokens += original
        self.total_compressed_tokens += comp
        return out
