# AgentRL-Lab

单卡可复现的多轮工具调用 Agentic RL 训练实验室（MVP）。三级火箭：toy 规划环境 → Countdown 长 horizon → 观测压缩消融（保底差异点）。

> 详细提案与路线图见 `../proposals/01-agentrl-lab.md`

## 快速上手

```bash
uv sync
uv run pytest -q     # 离线全绿
uv run agentrl demo  # 一屏看完：压缩消融 / GRPO 诊断 / SNR 过滤 / 稳定性报告
```

## 架构

```
envs/
  base.py            最小 Env 协议（Gymnasium 同构，观测为文本）
  sokoban_mini.py    L1a: 6x6 单箱推箱子（确定性稀疏奖励）
  countdown.py       L1b: 长 horizon 数字游戏（turn-level 假设检验场）
  compact_env.py     L3: ★ 观测压缩 wrapper（SCAN_ARMS 五臂全集，含 oracle 上界臂）
llm/
  provider.py        OpenAI-compatible 最小客户端（httpx + env 注入；测试 MockTransport 永不触网）
rollout/
  schema.py          轨迹 JSONL 模型（兼容 SFT 冷启动回流）
  policy.py          统一 Policy 协议（scripted/random/llm；LLM 重试→兜底→放弃埋点）
  worker.py          薄封装 rollout（策略可插拔）
training/
  grpo.py            GRPO 组相对优势：纯 Python 逻辑参考实现
  rewards.py         outcome EM / turn-level / mixed
  filtering.py       方差阈值 + SNR 自适应过滤（抗优势同质化）
analysis/
  diagnostics.py     策略熵 / Echo Trap / 组方差诊断
  budget_check.py    ★ 五臂同预算校验器（防「比较了不同预算」致命伤）
train/               真实训练路径（TRL environment_factory 适配层 + 入口骨架，不进 wheel）
```

## 核心设计

- **同预算对照臂**：L3 的因果主张（结构化压缩优于朴素截断）靠 `structured` vs
  `naive_truncate`/`head_only` 在完全相同 token 预算下成立——唯一变量是压缩策略。
- **锚点行白名单**：`ANCHOR_PREFIXES` 全集（POS / URL: / ERROR / TARGET / STEP /
  GRID / NUMBERS / ACTION_FORMAT，见 `envs/compact_env.py`）永不压缩（headroomd 思想移植）。
- **零梯度组是第一等公民**：全同 reward 组 advantage 置零 + SNR 过滤，
  把多轮 GRPO 优势同质化问题显式建模。

## 边界声明（诚实口径）

本仓库是**算法逻辑参考实现**（纯 Python，无 torch）：
`grpo.compute_group_advantages` 只做组内归一化数学，不做权重更新。
真实训练路径 = TRL `GRPOTrainer` + LoRA + vLLM colocate（W1 主载体，
经 `train/env_adapter.py` 的 `environment_factory` 适配层直连，verl 仅作最后手段）；
自研边界仅限 env wrapper / rewards / filtering / compact_env。

## 可选真实模型（免费端点）

```bash
export AGENTRL_LLM_API_KEY=...        # 或 NVIDIA_API_KEY / OPENAI_API_KEY
uv run agentrl smoke-llm              # 一条真实 LLM rollout 冒烟
uv run agentrl demo --policy llm      # demo 第 3 段改用真实模型（无 key 自动降级）
```

默认端点为 NVIDIA 托管免费节点（OpenAI-compatible）；key 只从环境变量读取，
缺失时优雅降级离线路径。严禁接入任何付费 API。

也可切换到其他 OpenAI-compatible 免费端点（三元组全经环境变量注入，例如
用户已授权的 OpenCode Zen 免费模型池——只准使用 `-free` 后缀模型）：

```bash
export AGENTRL_LLM_BASE_URL=https://opencode.ai/zen/v1
export AGENTRL_LLM_MODEL=laguna-s-2.1-free   # 实测直答格式遵从度最好的免费档
```

## 指标层所需资源

成功率/pass@k/token 效率等数字需要真实 GPU 训练产出：
AutoDL RTX 4090 ≈ ¥1.8–2.5/h，全程预算 ¥300–1500；
模型权重本地加载（Qwen2.5-0.5B/1.5B，Apache-2.0），不调用付费模型 API。

## Roadmap

阶段规划（Phase A–F）、上卡执行日 Runbook 与缺陷清单统一维护在 **`ROADMAP.md`**（单一事实源，本节不再单独维护）。

当前状态速览：CPU 侧开发已收尾——Phase A ✅；B/C/D/E 代码就绪待上卡；
下一步 = 配置免费端点 key 执行 `agentrl smoke-llm` 冒烟 → 用户批准租卡 →
按 Runbook 顺序执行 B→C→D→E → 数字回填 `docs/REPORT.md` → tag v1.0。
