# ROADMAP —— AgentRL-Lab：MVP → v1.0 阶段性开发路径

> 本文档写给**零上下文接手本仓库的开发者（人类或 agent）**。
> 阅读顺序：`README.md`（定位与架构）→ `AGENTS.md`（工程规约与不变量）→ 本文（做什么、按什么顺序、怎么算完成）。
> 工作方式：按 Phase 顺序推进；每个 Phase 的 DoD（验收标准）全部满足才算关闭；任务逐项勾选，勾选状态随代码一起提交。

## 0. 一句话与完成态定义

**一句话**：单卡可复现的多轮工具调用 Agentic RL 训练实验室——三级火箭（toy 规划环境 → Countdown 长 horizon → 观测压缩消融），保底差异点是 compact_env 同预算对照臂。

**v1.0 完成态（以下全部满足即封版打 tag）**：
1. 真实小模型（Qwen2.5-0.5B-Instruct，Apache-2.0 本地权重）在 L1a Sokoban-mini 上跑通 TRL `GRPOTrainer` + LoRA 训练闭环（vLLM colocate 可选），产出 ≥2 种子的奖励曲线；
2. L1b Countdown 上 outcome vs turn-level reward 消融出数（×2 种子）；
3. ★ compact_env 五臂扫描（no-compress / naive_truncate / head_only / structured / oracle）在**严格相同 token 预算**下出数——「结构化压缩优于朴素截断」主张成立或被推翻（负结果也是合格交付）；
4. 稳定性诊断（策略熵 / Echo Trap / 组方差 / SNR 过滤）形成可复现报告；
5. 以上全部一键复现：launch 脚本 + config 文件化 + seed 固定。

## 1. 当前状态快照（MVP，commit `f0b6297`，2026-08-25）

34 个离线确定性测试全绿；`uv run agentrl demo` EXIT=0。

| 模块 | 内容 | 状态 |
|---|---|---|
| `envs/base.py` | 最小 Env 协议（Gymnasium 同构，观测为文本） | ✅ |
| `envs/sokoban_mini.py` | L1a：6×6 单箱推箱子（确定性稀疏奖励） | ✅ |
| `envs/countdown.py` | L1b：长 horizon 数字游戏（turn-level 假设检验场） | ✅ |
| `envs/compact_env.py` | ★ 观测压缩 wrapper（structured vs 同预算截断对照臂） | ✅ |
| `rollout/schema.py` | 轨迹 JSONL 模型（兼容 SFT 冷启动回流） | ✅ |
| `rollout/worker.py` | rollout 薄封装（scripted/random policy） | ✅ |
| `training/grpo.py` | GRPO 组相对优势**纯 Python 逻辑参考实现**（无权重更新） | ✅ |
| `training/rewards.py` | outcome EM / turn-level / mixed | ✅ |
| `training/filtering.py` | 方差阈值 + SNR 自适应过滤（抗优势同质化） | ✅ |
| `analysis/diagnostics.py` | 策略熵 / Echo Trap / 组方差诊断 | ✅ |

**Mock 边界诚实清单（逐阶段消除）**：
- 无任何真实模型调用：rollout 是脚本策略；
- `grpo.compute_group_advantages` 只做组内归一化数学，**不做权重更新**；
- 无 GPU 训练路径：TRL / vLLM 尚未接入；
- demo 中所有指标为合成演示值，尚无真实训练产出。

**不许退化的招牌不变量**（改代码前先看对应测试）：
- 同预算对照：structured 与对照臂的唯一变量是压缩策略，token 预算必须严格相等（见 `test_compact_env.py`）；
- 零梯度组一等公民：全同 reward 组 advantage 置零 + SNR 过滤可见（见 `test_grpo_filtering.py`）；
- 锚点行白名单（POS/URL/ERROR/TARGET/STEP）永不压缩。

## 2. 硬约束（不可协商）

1. **免费资源红线**：禁止一切付费 API。真实模型只有两条合法路径：
   (a) 本地权重推理/训练（Qwen2.5-0.5B/1.5B，Apache-2.0，权重免费下载本地加载）；
   (b) NVIDIA 托管 Nemotron 免费端点（OpenAI-compatible：base_url=`https://integrate.api.nvidia.com/v1`，key 从环境变量读取，**严禁写死进代码或提交进仓库**）。
2. **GPU 租金属现金支出，动之前必须获得用户明确批准**：AutoDL RTX 4090 ≈ ¥1.8–2.5/h，全程预算上限 ¥1500（提案 §7）。未获批准前，所有工作限于本地 CPU 可完成部分（Phase A 全部、B–E 的代码准备）。
3. **mock-first**：每个外部依赖（模型/端点/网络）必须有确定性测试替身；任何改动后 `uv run pytest -q` 必须离线全绿、`uv run agentrl demo` 必须 EXIT=0。
4. **工程规格**：Python ≥3.11；src 布局；uv 管理（uv.lock 入库）；ruff `line-length=100`、`select=["E","F","I","W"]`；CLI 用 Typer（保留 `@app.callback()`）+ rich（输出含 `[...]` 字面量时注意 markup 吞括号陷阱，详见 AGENTS.md）。
5. **提交纪律**：`git -c user.name="EthyleneC2H4" -c user.email="ethylene@users.noreply.github.com"`；每个 Phase 至少一个 commit，message 写明该 Phase DoD 达成情况；收工时更新本文勾选状态一并提交。

## 3. 阶段总览

| Phase | 名称 | 依赖 | 现金支出 | 核心产出 |
|---|---|---|---|---|
| A | Provider 抽象 + LLMPolicy | 无 | ¥0 | rollout 可选真实模型（免费端点），离线路径不受影响 |
| B | TRL 训练闭环（L1a 冒烟→完整） | 用户批准租卡 | GPU 租金 | 真实 GRPO 奖励曲线 |
| C | Countdown reward 消融 | B | GPU | outcome vs turn-level 对比表 |
| D | ★ compact_env 五臂扫描 | B（准备可与 B 并行） | GPU | 保底差异点主表 + 结论 |
| E | 稳定性报告 + v1.0 封版 | C, D | ¥0 | REPORT.md + tag v1.0 |
| F | 可选深化（按余量取舍） | E | 视情况 | GiGPO / SFT 冷启动回流 |

## 4. 各 Phase 详情

### Phase A：Provider 抽象 + LLMPolicy（纯本地，立即开工）
**目标**：rollout 支持真实模型策略，同时离线确定性毫发无损。
- [ ] 新增 `llm/provider.py`：最小 OpenAI-compatible 客户端（openai SDK 或 httpx 二选一）；Nemotron 端点与 key 全部经环境变量注入；无 key 时静默降级 mock 并打印一行提示
- [ ] 新增 `rollout/policy.py`：统一 Policy 协议（scripted / random / llm 三实现）；LLMPolicy 输出过 schema 校验，非法动作→重试→计入放弃埋点
- [ ] `cli.py demo` 增加 `--policy llm` 可选旗标，默认路径行为与现在逐字节一致
- [ ] 测试替身：provider 用本地假 HTTP 层或录制响应，测试永不触网

**DoD**：pytest 全绿；demo 默认输出不变；有 key 时手动冒烟脚本完成一次真实 rollout 并打印轨迹样例。

### Phase B：TRL 训练闭环 ⚠️需用户批准租卡
**目标**：Qwen2.5-0.5B-Instruct 在 L1a 上跑通 GRPO，看到奖励上升。
**前置**：用户批准预算；AutoDL 实例；HF 权重提前下载（hf-mirror.com 免费镜像）。
- [ ] 新增 `train/` 目录（独立于 `src/agentrl` 库本体，不进 wheel）：TRL `GRPOTrainer` + PEFT LoRA 配置；把 `envs/base.Env` 包成 TRL reward function 的适配层
- [ ] 多轮 rollout 集成，备选序：① TRL 直接支持/轻 patch → ② verl agent_loop（**切换止损线：受阻满 2 天即切**）
- [ ] 记录：wandb 免费 tier 与本地 CSV 双写；yaml config 文件化；seed 固定
- [ ] 冒烟脚本：≤100 step 先验证梯度流动与 reward 解析正确性，再放全长
**DoD**：单卡一次完整训练 ≤24h 完成；奖励曲线非平坦；checkpoint 与曲线产物入库（曲线图入 `docs/`）。
**风险与止损**：LoRA OOM → gradient checkpointing / 减 batch / 换 0.5B；累计花费达预算 80% 仍无有效曲线 → 停止训练，转入 Phase D 的 CPU 准备部分并向用户汇报。

### Phase C：Countdown reward 消融
- [ ] outcome EM vs turn-level vs mixed 三配置 ×2 种子上卡
- [ ] 失败案例 notebook：错误模式聚类（格式错 / 搜索错 / 算错）
- [ ] 一键 launch 脚本：串行消费 GPU 时间避免空转计费
**DoD**：三种 reward 的最终成功率与样本效率对比表；notebook 入库。

### Phase D：★ compact_env 五臂扫描（保底差异点，优先级高于一切扩展）
- [ ] 五臂落地：no-compress / naive_truncate / head_only / structured（已有）/ oracle（全上下文上界）
- [ ] **同预算校验器**：断言五臂每步 prompt token 差异 ≤ ε——防止「比较了不同预算」这一致命伤
- [ ] 上卡：L1a/L1b × 五臂 × ≥2 种子；指标 = 成功率 / token 效率 / 锚点信息存活率
**DoD**：一张主表 + 结论段（正负结果皆可交付）；若 structured 不显著优于 naive_truncate，如实报告并转为成本-性能前沿分析。

### Phase E：稳定性报告 + 封版
- [ ] diagnostics 全程收集：熵塌缩 / Echo Trap / 组方差 / SNR 分布图
- [ ] SNR 过滤 on/off 消融（对训练稳定性的贡献量化）
- [ ] `docs/REPORT.md`：动机-方法-数字-局限四段式；README 中占位数字全部换成实测值
- [ ] `git tag v1.0`
**DoD**：陌生人 15 分钟读懂报告并能复现主表。

### Phase F：可选深化
- GiGPO 内核替换（长 horizon credit assignment 与 GRPO 对照）；
- SFT 冷启动轨迹蒸馏管线：消费 AgentLens（姊妹仓库）导出的高质量轨迹——跨仓飞轮的最小演示；
- 经 Agent Lightning 接入外部 harness 复核外部效度。

## 5. 明确不做（v1.0 scope 之外，勿自行扩张）

多卡/分布式训练；>3B 模型；视觉多模态环境；GRPO 以外的 RLHF/DPO 全家桶；自研训练框架（TRL/verl 是载体，自研边界仅 env wrapper / rewards / filtering / compact_env）。

## 6. 新会话上手清单

1. `cd agentrl-lab && uv sync && uv run pytest -q && uv run agentrl demo` —— 确认基线全绿（34 tests / EXIT=0）；
2. 通读 `AGENTS.md` 与本文 §1–§2；
3. `git log --oneline` + 本文勾选状态 ⇒ 定位当前 Phase；
4. 从第一个未完成 Phase 开工；**凡涉及租卡等现金支出，先向用户请示**；
5. 收工：pytest 绿 → 更新本文勾选 → commit。
