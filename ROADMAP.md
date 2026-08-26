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

## 1. 当前状态快照（2026-08-25 第二轮：CPU 侧开发全部完成，待租卡）

> **2026-08-26 第三轮增补**：本地 ¥0 缺陷清理——P0-3 scan 启动前锚点下限 preflight
> （含单测）、P1-7 `scripts/serve_checkpoint.sh`、P1-8 README Roadmap 段同步；
> 另新增面向 Claude Code 的 `CLAUDE.md`。基线上升至 **97 tests 全绿 / ruff clean / demo EXIT=0**。
>
> **2026-08-26 第四轮增补**：剩余本地项清零——P1-5 provider 层指数退避重试
> （429/5xx/传输错误，Retry-After 感知，sleep 注入可测）、P1-4 SNR 过滤训练侧接线定案
> + 离线可测实现（`train/snr_reward.py` 单列合成 + `filtering.group_keep_mask`，
> 定案文档见 `train/README`）、Phase C 失败案例 notebook 骨架（`notebooks/failure_cases.ipynb`，
> 两态端到端验证）。基线上升至 **121 tests 全绿**。至此**一切能离线做的都已做完**，
> 剩余全部为「待 key」或「待租卡」项。
>
> **2026-08-26 第五轮增补**：用户授权 OpenCode Zen 免费端点（硬约束新增路径 (c)，
> 仅 `-free` 模型）——P0-2 真实链路冒烟通过（EXIT=0），指令合规率调优固化
> （25%→~67%，单一事实源 `scan.SOKOBAN_LLM_INSTRUCTION/COUNTDOWN_LLM_INSTRUCTION`）；
> P1-5 预演实测出「先探活再估时」SOP 与 P2-15 熔断候选。key 只经环境变量注入，
> 从未入库。
>
> **2026-08-26 第六轮增补**：21-agent 对抗式评审（4 视角查找 + 默认反驳验证）后
> 修复全部确认缺陷——① `filter_by_snr` 补 min_var 参数透传（snr 模式曾静默忽略）；
> ② `snr_reward` 三模式统一走分组路径，off 埋点同构（n_groups 曾恒为 0 的矛盾值）、
> min_var 贯通链打通（曾被硬编码 0.2 顶替）；③ **yaml 1.1 裸 `off` 解析成布尔
> False 的接线陷阱**（新接线测试捕获：原实现会在训练首 batch 才炸「未知 mode:
> False」，现构造期归一化早失败 + yaml 加引号）；④ provider 重试参数构造期校验；
> ⑤ 存量 test_policy 注入 sleep 替身（消除 ~4.5s 真实退避睡眠，全组测试 4.6s→0.3s）；
> ⑥ scan 死常量 `_COUNTDOWN_LLM_INSTRUCTION` 删除 + 调优指令内容钉死测试；
> ⑦ grpo_l1a 提取 `reward_func_from_config` 纯逻辑使 yaml→trainer 接线可离线锚定；
> ⑧ LLM 失败聚类修正：worker 记录 `llm_abandoned_flags`，兜底动作不再计入合法尝试
> （全弃轨迹归 no_attempt 而非 wrong_math）。基线上升至 **138 tests 全绿**。
> llm scan 预演第二次尝试仍因免费池延迟未落首臂（35 分钟后中止），
> 结论并入 REPORT 局限节。

92 个离线确定性测试全绿；`uv run agentrl demo` EXIT=0（第 1 段表格数值因精确预算修复
由 33→32、压缩率口径更新——这是招牌不变量强化的预期变化，见 Phase D 修订）。

**本轮新增**：`analysis/metrics.py`（成功率/token 效率/**锚点存活率**/失败模式聚类）、
`analysis/scan.py` + CLI `scan`（五臂扫描引擎，离线可端到端复跑）、CountdownTRLAdapter
reward 三模式 + 自采样可解任务分布（穷举验证器单测）、`run_phase_c_ablation.py`
串行启动器（--dry-run 离线验证）、`docs/REPORT.md` 骨架、`scripts/plot_curves.py`。

**★ 同预算不变量升级为精确相等**：bounded 四臂每步输出恒等于 budget（不足补 [PAD]、
超出截断；锚点超预算时白名单例外）。修复了原实现 marker 溢出（naive/head 33>32）与
臂间成本不等（structured 24 vs oracle 10）两个隐性 bug——预算门在离线阶段即拦截，
这正是校验器存在的意义。

| 模块 | 内容 | 状态 |
|---|---|---|
| `envs/base.py` | 最小 Env 协议（Gymnasium 同构，观测为文本） | ✅ |
| `envs/sokoban_mini.py` | L1a：6×6 单箱推箱子（确定性稀疏奖励） | ✅ |
| `envs/countdown.py` | L1b：长 horizon 数字游戏（turn-level 假设检验场） | ✅ |
| `envs/compact_env.py` | ★ 压缩 wrapper：SCAN_ARMS 五臂 + 精确等预算 | ✅ |
| `llm/provider.py` | OpenAI-compatible 最小客户端（httpx，env 注入，MockTransport 离线测试） | ✅ |
| `rollout/policy.py` | 统一 Policy 协议 + 可插拔动作解析器（含 Countdown 多词表达式） | ✅ |
| `rollout/schema.py` / `worker.py` | 轨迹模型（step_infos 埋点）/ rollout 薄封装 | ✅ |
| `training/grpo.py` / `rewards.py` / `filtering.py` | GRPO 逻辑参考 / 三种 reward / SNR 过滤 | ✅ |
| `analysis/diagnostics.py` | 策略熵 / Echo Trap / 组方差诊断 | ✅ |
| `analysis/budget_check.py` | ★ 同预算校验器（ε 门，off 豁免） | ✅ |
| `analysis/metrics.py` | 成功率 / token 效率 / 锚点存活率 / 失败聚类 | ✅ |
| `analysis/scan.py` + CLI scan | ★ 五臂扫描引擎（JSONL + 主表 + 预算门报告） | ✅ |
| `train/env_adapter.py` + `train/snr_reward.py` | ★ TRL environment_factory 适配层（reward 三模式/任务自采样）+ P1-4 单列 SNR 组过滤 reward func | ✅ |
| `train/grpo_l1a.py` + configs + run_phase_c_ablation.py | 训练入口骨架 / yaml ×2 / 串行消融启动器 | ✅ 骨架 |
| `docs/REPORT.md` + `scripts/plot_curves.py` | 报告骨架 / 曲线绘制（matplotlib 延迟导入） | ✅ 骨架 |

**Mock 边界诚实清单（逐阶段消除）**：
- provider/policy 通路就绪且离线可测；真实端点冒烟待 key 后执行 `agentrl smoke-llm`；
- `grpo.compute_group_advantages` 只做组内归一化数学，**不做权重更新**；
- 无 GPU 训练路径：TRL 接入仅完成适配层与入口骨架，未实际训练；
- demo/scan 中所有指标仍为本地策略产出，尚无 LLM/训练产出。

**不许退化的招牌不变量**（改代码前先看对应测试）：
- 同预算对照：structured 与对照臂的唯一变量是压缩策略，token 预算必须严格相等（见 `test_compact_env.py` 与 `analysis/budget_check.py`）；
- 零梯度组一等公民：全同 reward 组 advantage 置零 + SNR 过滤可见（见 `test_grpo_filtering.py`）；
- 锚点行白名单（POS/URL/ERROR/TARGET/STEP）永不压缩。

## 2. 硬约束（不可协商）

1. **免费资源红线**：禁止一切付费 API。真实模型只有三条合法路径：
   (a) 本地权重推理/训练（Qwen2.5-0.5B/1.5B，Apache-2.0，权重免费下载本地加载）；
   (b) NVIDIA 托管 Nemotron 免费端点（OpenAI-compatible：base_url=`https://integrate.api.nvidia.com/v1`）；
   (c) 用户明确授权的第三方**免费**端点——2026-08-26 已授权 OpenCode Zen
   （base_url=`https://opencode.ai/zen/v1`，**只准使用 `-free` 后缀模型**；实测可用性波动大，
   冒烟结论见 §7.2 P0-2）。
   三条路径的 key/base_url/model 一律从环境变量读取，**严禁写死进代码或提交进仓库**。
2. **GPU 租金属现金支出，动之前必须获得用户明确批准**：AutoDL RTX 4090 ≈ ¥1.8–2.5/h，全程预算上限 ¥1500（提案 §7）。未获批准前，所有工作限于本地 CPU 可完成部分（Phase A 全部、B–E 的代码准备）。
3. **mock-first**：每个外部依赖（模型/端点/网络）必须有确定性测试替身；任何改动后 `uv run pytest -q` 必须离线全绿、`uv run agentrl demo` 必须 EXIT=0。
4. **工程规格**：Python ≥3.11；src 布局；uv 管理（uv.lock 入库）；ruff `line-length=100`、`select=["E","F","I","W"]`；CLI 用 Typer（保留 `@app.callback()`）+ rich（输出含 `[...]` 字面量时注意 markup 吞括号陷阱，详见 AGENTS.md）。
5. **提交纪律**：`git -c user.name="EthyleneC2H4" -c user.email="ethylene@users.noreply.github.com"`；每个 Phase 至少一个 commit，message 写明该 Phase DoD 达成情况；收工时更新本文勾选状态一并提交。

## 3. 阶段总览

| Phase | 名称 | 依赖 | 现金支出 | 核心产出 | 状态 |
|---|---|---|---|---|---|
| A | Provider 抽象 + LLMPolicy | 无 | ¥0 | rollout 可选真实模型（免费端点），离线路径不受影响 | ✅ 2026-08-25 |
| B | TRL 训练闭环（L1a 冒烟→完整） | 用户批准租卡 | GPU 租金 | 真实 GRPO 奖励曲线 | 代码就绪，待上卡 |
| C | Countdown reward 消融 | B | GPU | outcome vs turn-level 对比表 | 代码就绪（含串行启动器），待上卡 |
| D | ★ compact_env 五臂扫描 | B（准备可与 B 并行） | GPU/免费端点 | 保底差异点主表 + 结论 | 扫描引擎就绪；¥0 预演可先行 |
| E | 稳定性报告 + v1.0 封版 | C, D | ¥0 | REPORT.md + tag v1.0 | 骨架就绪，待数字回填 |
| F | 可选深化（按余量取舍） | E | 视情况 | GiGPO / SFT 冷启动回流 | — |

**租卡规格建议（2026-08 调研口径）**：单张 RTX 4090 24GB 足够 v1.0 全部实验——
Qwen2.5-0.5B bf16 权重 ~1GB + LoRA r=16 + vLLM colocate 引擎，峰值显存估计 <10GB；
1.5B 备选模型同样可容纳。Phase B 冒烟+全长预计 4–12h，C 六个 run 串行约一个 B 的量级，
D 若走免费端点则 ¥0。建议按 4090 × 24–48h 计费预算（≈¥50–120），远低于 ¥1500 上限；
开机即跑 `--smoke`，验证梯度流动后再放全长。环境要求：CUDA 12.x、磁盘 ≥60GB
（权重 + vLLM + checkpoints）、`transformers>=5.2.0`。

### 算力规格与选型结论（2026-08-25，回答「一张 5090 够吗」）

**结论：一张 RTX 5090 完全够，且属于绰绰有余；4090 24GB 同样满足，二者都能跑完 v1.0 全部实验。**

| 维度 | 4090 24GB | 5090 32GB |
|---|---|---|
| 显存账 | 峰值 <10GB（0.5B bf16 ~1GB / 1.5B ~3GB + LoRA r=16 + vLLM colocate + 激活）→ 富余 2.4× | 富余 3×+，可加大 batch、免掉 vLLM sleep-wake 折腾 |
| 时间账 | B+C+D 全部 ≈ 24–48h | 同负载约 1.7–2× 吞吐 → ≈ 12–24h |
| 价格账 | AutoDL ≈ ¥1.8–2.5/h → 总价 ≈ ¥50–120 | AutoDL ≈ ¥2.4–2.9/h → 时长减半、总价相当（≈¥35–90） |

**Blackwell 注意事项（5090 特有）**：sm_120 架构要求 CUDA ≥12.8 + PyTorch cu128 构建 +
支持 Blackwell 的 vLLM 版本；flash-attn 预编译 wheel 可能滞后于新架构。
**规避方式：直接用 AutoDL 官方 5090 镜像**（环境预装好），若 attention 后端报错按 vLLM
文档切 fallback backend。选型建议：预算敏感或想省钱选 4090；想缩短上卡会话时长选 5090
——本项目显存需求小，5090 买的是时间不是能力。

### 无卡开发终点线（用户决策 2026-08-25：先完成其余部分，之后租卡统一训练）

**已达终点线**：CPU 侧开发全部完成（commit `d62cb03`，92 tests 全绿）——Phase A 落地 +
B/C/D/E 代码就绪（适配层/入口/配置/串行启动器/扫描引擎/报告骨架）。CPU 侧再无必做项。

剩余三件 **¥0 可选项**（不阻塞任何后续工作）：
- [x] （✅ 2026-08-26 经 OpenCode Zen 免费模型执行）`uv run agentrl smoke-llm`——LLMPolicy
      全链路真实验证通过（EXIT=0），并按 P0-2 预案完成指令合规率调优（详见 §7.2 P0-2）；
- [x] （✅ 2026-08-26 执行遇池级宕机，运营结论入 P1-5）`uv run agentrl scan --policy llm`
      小规模预演——未获有效数字；结论：先探活再估时的 SOP 必须遵守；
- [x] （✅ 2026-08-26）失败案例 notebook 骨架（`notebooks/failure_cases.ipynb`）。

**其余一切均为「上卡执行项」**：Phase B 冒烟→全长 → C 六 run 串行 → D 正式五臂扫描 →
E 数字回填 + tag v1.0。这正是统一训练会话的内容，见下方 Runbook。

### 上卡执行日 Runbook（统一训练会话照单执行）

```bash
# ① 环境（AutoDL 官方镜像，CUDA≥12.8；磁盘≥60GB）
git clone <repo> && cd agentrl-lab && uv sync
# 权重提前下载（hf-mirror.com 免费镜像，训练全程离线加载）
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct

# ② Phase B 冒烟（≤100 step 验证梯度流动与 reward 解析，先别放全长）
uv run python train/grpo_l1a.py --config train/configs/sokoban_grpo.yaml --smoke

# ③ Phase B 全长 ×2 种子（L1a GRPO 曲线）
uv run python train/grpo_l1a.py --config train/configs/sokoban_grpo.yaml --seed 0
uv run python train/grpo_l1a.py --config train/configs/sokoban_grpo.yaml --seed 1

# ④ Phase C：reward 三配置 × 2 种子（一条命令串行消费 GPU，避免空转计费）
uv run python train/run_phase_c_ablation.py --base train/configs/countdown_grpo.yaml

# ⑤ Phase D 五臂扫描（正式版上卡跑 llm 策略路径；两条执行路径见 train/README）
uv run agentrl scan

# ⑥ Phase E 收尾（回填后即可停机省租金）
uv run python scripts/plot_curves.py   # 曲线图入 docs/
# 回填 docs/REPORT.md 与 README 数字区 → git tag v1.0
```

止损纪律（不变）：冒烟失败先查环境再放全长；累计花费达批准预算 80% 仍无有效曲线 →
停机向用户汇报；每次收工前确认 checkpoint 已落盘再关机计费。

## 4. 各 Phase 详情

### Phase A：Provider 抽象 + LLMPolicy（纯本地）✅ 已完成 2026-08-25
**目标**：rollout 支持真实模型策略，同时离线确定性毫发无损。
- [x] 新增 `llm/provider.py`：最小 OpenAI-compatible 客户端。**选型敲定 httpx**（自带
      MockTransport → 确定性离线测试替身零额外依赖，胜过 openai SDK）；端点与 key 全部经
      环境变量注入（`AGENTRL_LLM_BASE_URL/API_KEY/MODEL`，key 回退 `NVIDIA_API_KEY`/`OPENAI_API_KEY`）；
      无 key 时 `available=False`，上层静默降级并打印一行提示
- [x] 新增 `rollout/policy.py`：统一 Policy 协议（scripted / random / llm 三实现，均为可调用对象，
      直接兼容既有 `collect_trajectory`，worker 零改动）；LLMPolicy 输出过 `ACTION:` 格式解析，
      非法动作→重试→兜底动作并计入放弃埋点（n_abandoned/n_calls）
- [x] `cli.py demo` 增加 `--policy llm` 可选旗标；默认路径输出与历史版本**逐字节一致**（diff 验证）
- [x] 测试替身：httpx.MockTransport 注入，测试永不触网（test_provider/test_policy/test_cli）
- [x] 冒烟命令：`agentrl smoke-llm`（有 key 跑一条真实 rollout 打印轨迹样例；无 key 提示并 EXIT=1）

**DoD 达成**：pytest 全绿（67 tests）；demo 默认输出不变；真实 rollout 冒烟留待 key 配置后一键执行。

### Phase B：TRL 训练闭环 ⚠️需用户批准租卡
**目标**：Qwen2.5-0.5B-Instruct 在 L1a 上跑通 GRPO，看到奖励上升。
**前置**：用户批准预算；AutoDL 实例；HF 权重提前下载（hf-mirror.com 免费镜像）。
**2026-08 调研修订**：TRL GRPOTrainer 已原生支持 agent training——`environment_factory`
接收环境类，公开方法自动注册为工具、`reset()` 返回观测追加对话、`get_reward()` 环境自有奖励
（要求 transformers>=5.2.0 / TRL≥1.5）。原「①轻 patch→②verl 止损切换」备选序作废：
- [x] （本地预备已完成）新增 `train/` 目录（独立于 `src/agentrl` 库本体，不进 wheel）：
      `env_adapter.py` 把 `envs.base.Env` 包成 TRL **environment 类**适配层（move/combine 工具 +
      get_reward outcome + format_action_reward 辅助格式奖励），纯 Python 离线可单测；
      `grpo_l1a.py` 入口骨架 + `configs/sokoban_grpo.yaml`（trl/torch 延迟导入）
- [ ] 上卡执行：TRL `environment_factory` 直连（主路径，无需 patch）；~~verl agent_loop~~
      降级为最后手段（仅当 TRL 受阻满 2 天才评估，预期不再需要）
- [ ] 记录：wandb 免费 tier 与本地 CSV 双写（CSV 双写已实现于 `train/grpo_l1a.py`）；yaml config 文件化 ✅；seed 固定 ✅
- [ ] 冒烟脚本：`--smoke` ≤100 step 先验证梯度流动与 reward 解析正确性，再放全长（旗标已就位）
**DoD**：单卡一次完整训练 ≤24h 完成；奖励曲线非平坦；checkpoint 与曲线产物入库（曲线图入 `docs/`）。
**风险与止损**：LoRA OOM → gradient checkpointing / 减 batch / 换 0.5B；累计花费达预算 80% 仍无有效曲线 → 停止训练，转入 Phase D 的 CPU 准备部分并向用户汇报。

### Phase C：Countdown reward 消融
- [x] （本地预备）reward 三配置训练侧落地：CountdownTRLAdapter `reward_mode`
      outcome/turn/mixed + 自采样可解任务分布（穷举验证器保证有解）；`configs/countdown_grpo.yaml`；
      串行启动器 `run_phase_c_ablation.py`（--dry-run 离线验证通过）
- [ ] 上卡执行：outcome vs turn-level vs mixed 三配置 ×2 种子（一条命令串行跑完）
- [x] （骨架就绪 ✅ 2026-08-26）失败案例 notebook：`notebooks/failure_cases.ipynb`
      消费 scan JSONL → `analysis/metrics.failure_breakdown` 错误模式聚类
      （no_attempt / format_error / wrong_math）+ 失败轨迹抽样展示；
      离线 random 数据两态（有数据/空态指引）端到端验证通过，
      待真实 LLM 轨迹回填正式数字
**DoD**：三种 reward 的最终成功率与样本效率对比表；notebook 入库。

### Phase D：★ compact_env 五臂扫描（保底差异点，优先级高于一切扩展）
**2026-08 修订——五臂语义澄清（消除规格矛盾）**：原方案中 `oracle` 与 `no-compress`
边界含糊，且 oracle 若指「全上下文上界」则与 no-compress 重复、又不可能满足同预算断言。
现定义：
- `off`（no-compress）= 原始观测透传，**无预算上界参照，豁免 ε 校验**；
- `oracle` = **同预算知情压缩上界**：以锚点白名单为真值只保任务相关行、其余丢弃
  （已在 `compact_env.compress_text` 落地，`SCAN_ARMS` 五臂全集）。
- [x] （代码层）五臂落地：SCAN_ARMS = off / structured / naive_truncate / head_only / oracle ✅
- [x] **同预算校验器**：`analysis/budget_check.check_same_budget` 断言四个 bounded 臂
      每步 prompt token 差异 ≤ ε，off 豁免——防止「比较了不同预算」这一致命伤（含单测）
- [x] **精确等预算语义**（2026-08 二轮修订）：bounded 臂每步输出恒等于 budget
      （补 [PAD]/截断），修复 marker 溢出与臂间成本不等；`compress_text` 单测 + 扫描门双保险
- [x] **扫描引擎离线闭环**：`agentrl scan`（JSONL + 聚合主表 + 锚点存活率 + 预算门报告），
      random/scripted 策略即可端到端验证全部代码路径；llm 路径见 train/README 两条执行路径
- [ ] 上卡（或免费端点预演）：L1a/L1b × 五臂 × ≥2 种子；指标 = 成功率 / token 效率 / 锚点信息存活率
**DoD**：一张主表 + 结论段（正负结果皆可交付）；若 structured 不显著优于 naive_truncate，如实报告并转为成本-性能前沿分析。

### Phase E：稳定性报告 + 封版
- [x] （骨架就绪）`docs/REPORT.md` 四段式骨架 + `scripts/plot_curves.py` 曲线绘制
- [ ] diagnostics 全程收集：熵塌缩 / Echo Trap / 组方差 / SNR 分布图
- [ ] SNR 过滤 on/off 消融（对训练稳定性的贡献量化）
- [ ] `docs/REPORT.md`：数字回填；README 中占位数字全部换成实测值
- [ ] `git tag v1.0`
**DoD**：陌生人 15 分钟读懂报告并能复现主表。

### Phase F：可选深化
- GiGPO 内核替换（长 horizon credit assignment 与 GRPO 对照）；
- SFT 冷启动轨迹蒸馏管线：消费 AgentLens（姊妹仓库）导出的高质量轨迹——跨仓飞轮的最小演示；
- 经 Agent Lightning 接入外部 harness 复核外部效度。

## 5. 明确不做（v1.0 scope 之外，勿自行扩张）

多卡/分布式训练；>3B 模型；视觉多模态环境；GRPO 以外的 RLHF/DPO 全家桶；自研训练框架（TRL/verl 是载体，自研边界仅 env wrapper / rewards / filtering / compact_env）。

## 6. 新会话上手清单

1. `cd agentrl-lab && uv sync && uv run pytest -q && uv run agentrl demo` —— 确认基线全绿（121 tests / EXIT=0）；
2. 通读 `AGENTS.md` 与本文 §1–§2；
3. `git log --oneline` + 本文勾选状态 ⇒ 定位当前 Phase；
4. 从第一个未完成 Phase 开工；**凡涉及租卡等现金支出，先向用户请示**；
5. 收工：pytest 绿 → 更新本文勾选 → commit。

## 7. 完成度总账与缺陷清单（2026-08-25 快照，供接手者参照）

基线：138 tests 全绿 / ruff clean / demo EXIT=0（2026-08-26 第六轮起）。**本地与免费端点
可做项已全部清零（P0-2/P1-5 已消），剩余工作 = 上卡执行 + 数字回填。**

### 7.1 对照 v1.0 完成态（§0 五项）

| # | 完成态条目 | 状态 | 缺口 |
|---|---|---|---|
| 1 | L1a 真实 GRPO 训练闭环 ≥2 种子奖励曲线 | 🟡 代码就绪 | 未上卡；训练脚本未经真实 TRL 运行验证（见 P0-1） |
| 2 | L1b outcome vs turn-level 消融 ×2 seeds | 🟡 代码就绪 | 三奖励模式+串行启动器已离线验证，未出数 |
| 3 | ★ 五臂严格同预算扫描出数 | 🟡 引擎就绪 | 扫描/预算门/指标全链路离线闭环；待免费端点预演或上卡复测 |
| 4 | 稳定性诊断可复现报告 | 🟡 骨架就绪 | REPORT.md 四段式+绘图脚本就绪，全部数字为占位 |
| 5 | 一键复现（launch+config+seed） | 🟢 基本达成 | config 文件化 ✅ seed 固定 ✅ scan 一键 ✅；缺 checkpoint→serve 脚本 |

### 7.2 已知缺陷与改进点

**P0 —— 上卡前必须处理（否则烧钱试错）：**
- [x] **P0-3 扫描预算无 preflight 校验**（✅ 2026-08-26 本地完成）：`run_scan` 启动前
      `probe_anchor_floor` 以随机策略探测各锚点臂的 token 下界，budget 不足即拦截并提示
      「最小可行 budget=N」（CLI EXIT=1），不再跑完才由 gate 判违例；报告新增
      `anchor_floor_probe` 字段。gate 仍为最终裁决（探测是估计，消息已如实声明）。
      同轮加固（15-agent 对抗审查确认后落地）：`budget_tokens<1` 参数校验拦截
      （防全空观测被 gate 空洞认证）、边界测试加入 naive_truncate 钉死预算门
      （防 probe 低估回归假绿）、serve_checkpoint.sh 变量花括号/缺值守卫/bash3.2 数组加固。
      原风险点：budget < 锚点行 token 总量时 structured/oracle 触发白名单例外超预算，
      gate 判违例发生在跑完之后（上卡后=浪费算力）——现已提前到启动前。
- [ ] **P0-1 `train/grpo_l1a.py` 从未真实运行过**：GRPOConfig 参数按官方文档写就，
      与实装版本可能有出入。已知风险点：`use_vllm=True` 缺 colocate 细化配置
      （`vllm_mode`/`vllm_gpu_memory_utilization`/`max_model_length`）；
      `num_generations=8` 对 batch 整除约束；PEFT×`environment_factory` 组合兼容性；
      `del tokenizer, torch` 的环境探测 hack。动作：上卡第一小时只跑 `--smoke`
      做 API 对齐，预留 ≤2h 调参预算，不改算法语义。
- [x] **P0-2 真实端点通路零验证**（✅ 2026-08-26 经 OpenCode Zen 免费模型消除）：
      全链路（provider→LLMPolicy→rollout→埋点）真实端到端跑通，smoke EXIT=0。
      关键发现与处置：
      - 免费小模型格式遵从度确实低：原英文指令下 laguna-s-2.1-free 合规率仅 25%
        （常输出字面量 `None`/空串，放弃率 7/10 步）；
      - 按「放弃率高则调 instruction」预案做三变体对照实验（各 12 次）：中文化 +
        「禁止输出 None/解释」+ 示例行 → 合规率升至 ~67%；已固化为
        `scan.SOKOBAN_LLM_INSTRUCTION / COUNTDOWN_LLM_INSTRUCTION`
        （cli 与 scan 共用单一事实源）；
      - max_tokens=32 对直答型免费模型足够；nemotron 系为思考型，64 token 内不出动作，
        若换用需大幅提高 max_tokens 或关思考；
      - P1-5 provider 层退避实战生效：单条冒烟 HTTP 尝试 24 次 > 逻辑请求上限 20
        （429/5xx 自动重试吸收了免费节点波动）；
      - 免费池可用性波动大：deepseek-v4-flash-free 探测时上游不可用，同 key 不同时刻
        结果不同——正式预演/复测前应先逐模型探活。

**P1 —— 上卡期间顺手完成：**
- [x] **P1-4 SNR 过滤训练侧未接线**（✅ 2026-08-26 本地定案+落地）：经 TRL v1.10
      源码调研否决 callback（无张量干预通道）与数据集侧预过滤（分组在 trainer 内部），
      定案 = **单列合成 reward func 组过滤**——TRL 文档化语义「整组返回 None → 行进
      unscorable_mask，剔出 baseline 且 advantage 强制 0」；adapter 奖励方法改私有
      `_outcome_reward` 避开自动包装多列。落地：`filtering.group_keep_mask`（纯逻辑，
      off/variance/snr 三模式）+ `train/snr_reward.py` + yaml `snr_filter` 开关
      （off 与旧双列求和逐值等价）；定案文档与上卡必验项见 `train/README`。
      剩余 = 上卡冒烟实测 None 语义（已并入 P0-1 冒烟清单）。
- [x] **P1-5 scan llm 路径无速率控制**（✅ 2026-08-26）：provider 层指数退避重试已落地
      （429/5xx/httpx 传输错误自动重试，指数退避 ∨ Retry-After、max_delay 截断，
      sleep 注入可测；LLMPolicy 的格式重试链路不受影响），并在真实冒烟中实战生效
      （HTTP 尝试 24 次 > 逻辑请求上限 20）。小规模预演实测结论：免费池**随时可能整池
      下线**——laguna 冒烟时可用、扫描中途即 "Endpoint is unavailable"（快速失败 ~1.5s），
      整池宕机时每步最多 6 次 HTTP 尝试的退避+策略双链重试会显著放大延迟，
      预演 35 分钟未能完成首臂即人工止损。**正式预演/复测 SOP：逐模型探活 →
      ≤2 回合估时 → 通过后再放全量；探活不过直接换模型或改期。**
      （候选改进记 P2：scan llm 路径加「连续 N 步放弃即熔断中止」。）
- [ ] **P1-6 wandb 未接**：CSV 双写已可用兜底；注册免费 tier 后 `report_to: wandb` 即可。
- [x] **P1-7 checkpoint→vLLM serve 无一键脚本**（✅ 2026-08-26）：`scripts/serve_checkpoint.sh`
      落地——默认 vLLM 原生 LoRA serve、`--merge` 先合并适配器；参数四分支本地已验证，
      真实 serve 需上卡环境。train/README Phase D 路径 2 已接入引用。
- [x] **P1-8 README「Roadmap」段落仍是旧 W1–W8 文案**（✅ 2026-08-26）：已替换为
      指向本文的当前状态速览，本文为单一事实源。

**P2 —— 记录在案，不阻塞 v1.0：**
- P2-9 demo 第 1 段表格仍遍历四模式（MODES），oracle 臂未入表——纯展示问题；
- P2-10 turn-level 奖励以「合法动作比例」为过程信号代理，非通用 PRM（REPORT 局限已声明）；
- P2-11 oracle 臂的「知情」以锚点白名单为真值代理，非任务级相关性——解读结论时注意口径；
- P2-12 `collect_trajectory` 200 步硬上限、LLMPolicy 串行调用——toy 规模够用，规模化再议；
- P2-13 tests 以 sys.path 注入 train/ 目录，`env_adapter` 命名偏泛有碰撞风险（低概率）；
- P2-14 provider 仅单轮 complete，无流式/工具调用协议——当前动作策略形态足够；
- P2-15 scan llm 路径无熔断：免费池整池宕机时双链重试放大延迟（两次实测均 35 分钟
      未完成首臂、已中止），候选改进 = 连续 N 步放弃即中止并提示探活。

### 7.3 建议执行顺序（租卡后）

> 具体命令以上文「上卡执行日 Runbook」为准；本表只补充**每步消掉哪个缺陷**的映射。

```
Runbook ① 环境同步        ── 无缺陷项
Runbook 前置（本地¥0）     ── 无缺陷项（P0-2/P0-3/P1-5 均已于 08-26 消掉；
                              免费端点预演按 P1-5 SOP 先探活）
Runbook ② Phase B 冒烟    ── TRL API 对齐消 P0-1（≤2h 止损）
Runbook ③④ B 全长/C 六run ── 与免费端点 scan 预演并行（注意 P1-5 限速）
Runbook ⑤ Phase D 复测    ── 补 P1-7 serve 脚本
Runbook ⑥ 收尾回填        ── SNR on/off 消融执行（P1-4 接线已于本地落地）→ tag v1.0
```
