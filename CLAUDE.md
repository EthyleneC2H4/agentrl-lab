# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目定位

单卡可复现的多轮工具调用 Agentic RL 训练实验室（MVP）。三级火箭：toy 规划环境（Sokoban-mini）→ Countdown 长 horizon → 观测压缩消融（保底差异点）。

**关键边界**：`src/agentrl` 是**纯 Python 算法逻辑参考实现（无 torch）**——`training/grpo.py` 只做组内归一化数学，不做权重更新。真实训练路径在 `train/`（TRL `GRPOTrainer` + LoRA，v1.0 固定 `use_vllm=false`，独立于库本体、不进 wheel）。不自造 trainer 与分布式调度。

接手任务前先读 `ROADMAP.md` 的当前状态与 GPU stages：CPU 协议已收尾，剩余工作主要是上卡执行、manifest 聚合与数字回填。

## 常用命令

```bash
uv sync                                   # 安装依赖（uv 管理，uv.lock 入库）
uv run pytest -q                          # 全部测试必须离线全绿
uv run pytest tests/test_compact_env.py   # 单个测试文件
uv run ruff check .                       # lint：line-length=100，select=["E","F","I","W"]
uv run agentrl demo                       # 离线演示，必须 EXIT=0；默认路径输出逐字节不变是硬要求
uv run agentrl scan --env sokoban         # 五臂同预算扫描（scripted/random 离线即可端到端验证）
AGENTRL_LLM_API_KEY=... uv run agentrl smoke-llm   # 真实 LLM 单条 rollout 冒烟（免费端点）

# 训练路径（需用户批准租卡后；trl/torch 延迟导入，CPU 上不可实际运行）
uv run python train/grpo_l1a.py --config train/configs/sokoban_grpo.yaml --smoke    # 冒烟 20 step 先行
uv run python train/run_v1_matrix.py --stage base
```

## 架构与数据流

核心是一条可插拔流水线：**Env → Policy → rollout worker → Trajectory → 分析/训练逻辑**。

- `envs/base.py` 定义最小 `Env` 协议（`reset()/step()`，Gymnasium 同构，观测一律字符串）。新环境实现此协议即自动接入全部下游。
- `rollout/policy.py` 定义统一 Policy 协议：策略就是可调用对象 `policy(obs) -> action`（scripted/random/llm 三实现），对 `worker.collect_trajectory` 零改动可插拔。LLMPolicy 含「重试→兜底动作→放弃埋点」链路（n_calls/n_abandoned）。
- `envs/compact_env.py` 是保底差异点：观测压缩 wrapper 包裹任意 Env，五臂全集 `SCAN_ARMS = off / structured / naive_truncate / head_only / oracle`。因果主张（结构化压缩优于朴素截断）靠 structured vs naive_truncate/head_only 在严格相同 token 预算下成立。
- `rollout/budget.py` 是正式 tokenizer 预算器：完整 chat template、tools 与历史进入计数，bounded 四臂用 attention mask 对齐 512，不写可见 `[PAD]`；off 是无预算成本参照。
- `analysis/scan.py` + CLI `scan` 是旧文本协议的廉价 smoke，不产生正式 v1.0 数据。
- `training/`（grpo/rewards/filtering）与 `analysis/`（diagnostics/metrics）消费 Trajectory 做组相对优势、SNR 过滤、稳定性诊断（策略熵/Echo Trap）、失败模式聚类。
- `train/env_adapter.py` 把任务 manifest 包成 TRL `environment_factory` 环境；`train/snr_reward.py` 将 outcome 或 verified-progress 单列奖励按组做 SNR 过滤。格式仅作诊断，不进入训练奖励。
- `llm/provider.py` 内置指数退避重试（429/5xx/传输错误；sleep 可注入以便离线测试）。

## 招牌不变量（改代码前先看对应测试）

1. **同预算对照**：正式 bounded 四臂的模型输入 tensor 必须严格为 512 token，语义 token 单独报告（`tests/test_prompt_budget.py` + `tests/test_evaluation_runner.py`）；
2. **零梯度组一等公民**：全同 reward 组 advantage 置零 + SNR 过滤可见（`tests/test_grpo_filtering.py`）；
3. **锚点行白名单**：`ANCHOR_PREFIXES` 全集（POS / URL: / ERROR / TARGET / STEP / GRID / NUMBERS / ACTION_FORMAT，单一事实源见 `envs/compact_env.py`）永不压缩。

## 硬约束（不可协商）

1. **禁止一切付费 API**。真实模型只有三条合法路径：(a) 本地权重推理/训练（Qwen2.5-0.5B/1.5B，Apache-2.0）；(b) NVIDIA 免费端点 `https://integrate.api.nvidia.com/v1`；(c) 用户明确授权的第三方免费端点（2026-08-26 已授权 OpenCode Zen `https://opencode.ai/zen/v1`，只准用 `-free` 后缀模型）。key 只从环境变量读取（`AGENTRL_LLM_API_KEY`，回退 `NVIDIA_API_KEY`/`OPENAI_API_KEY`），缺失时优雅降级 mock 并打印提示。严禁硬编码服务端点或密钥。
2. **GPU 租金是现金支出，动之前必须获得用户明确批准。** 未批准前所有工作限于本地 CPU 可完成部分。
3. **mock-first**：每个外部依赖（模型/端点/网络）必须有确定性测试替身；任何改动后 `uv run pytest -q` 必须离线全绿、`uv run agentrl demo` 必须 EXIT=0。LLM 测试用 httpx.MockTransport 注入，永不触网。

## 代码约定

- Python ≥3.11；src 布局；类型注解齐全；中文简短 docstring。
- `train/` 中 trl/torch 只许在函数内延迟导入（保证离线可测、不进 wheel）。
- reward 口径：`outcome`，或额外至多 0.2 的 solver-verified progress；格式不奖励。
- CLI 用 Typer（保留 `@app.callback()`）+ rich；输出含 `[...]` 字面量时注意 markup 吞括号陷阱。
- 测试与模块一一对应（`tests/`）；新增功能先补测试。
- 提交纪律：`git -c user.name="EthyleneC2H4" -c user.email="ethylene@users.noreply.github.com"`；每个 Phase 至少一个 commit，message 写明 DoD 达成情况；收工时 pytest 绿 → 更新 ROADMAP.md 勾选状态 → 一并提交。

更多工程细节见 `AGENTS.md`；Phase 进度、上卡 Runbook 与 DoD 见 `ROADMAP.md`。
