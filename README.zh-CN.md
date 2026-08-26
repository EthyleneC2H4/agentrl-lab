<p align="right"><a href="README.md">English</a> | <b>简体中文</b></p>

<h1 align="center">🧪 AgentRL-Lab</h1>

<p align="center">
  <strong>单卡可复现的多轮工具调用 Agentic RL 训练实验室</strong><br>
  纯 Python 算法内核 · TRL 驱动的真实训练路径 · 五臂同预算消融
</p>

<p align="center">
  <a href="#快速上手"><img alt="python" src="https://img.shields.io/badge/python-3.11%2B-blue"></a>
  <a href="#测试哲学mock-first"><img alt="tests" src="https://img.shields.io/badge/tests-138%20passed-brightgreen"></a>
  <img alt="lint" src="https://img.shields.io/badge/lint-ruff-red">
  <a href="LICENSE"><img alt="license" src="https://img.shields.io/badge/license-MIT-green"></a>
  <img alt="gpu" src="https://img.shields.io/badge/hardware-single%20GPU-orange">
</p>

---

## 为什么做这个

多轮工具调用 Agentic RL 在稀疏 outcome 奖励下有两个众所周知的痛点：

1. **优势同质化**——组内 rollout 全对或全错时，GRPO 的组相对优势全零，梯度消失；
2. **观测冗余**——长 horizon 工具输出挤占上下文窗口，而朴素截断会丢掉关键状态行。

AgentRL-Lab 用**确定性 toy 环境**把这两个问题拆成可测量、可复现的消融实验：
三级火箭 = Sokoban-mini（规划）→ Countdown（长 horizon）→
**观测压缩五臂对照（保底差异点——保底的是受控对照设计本身，不预设结论）**。
一切离线可跑：`pytest` 全绿不需要网络、GPU 或任何 API key。

## 核心特性

- **可插拔流水线**：`Env → Policy → rollout worker → Trajectory → 分析/训练`。
  新环境实现最小 `reset()/step()` 协议即自动接入全部下游；策略就是可调用对象
  `policy(obs) -> action`（scripted / random / llm 三实现零改动互换）。
- **纯算法参考实现**：库本体（`src/agentrl`）无 torch 依赖——`grpo.py` 只做组内归一化
  数学。真实训练路径独立在 `train/`（TRL `GRPOTrainer` + LoRA + vLLM colocate），不进 wheel。
- **★ 同预算五臂消融**：`structured / naive_truncate / head_only / oracle` 四个压缩臂在
  **每步 token 预算严格相等**的条件下同台（ε 门校验器强制；未压缩的 `off` 臂作为成本上界
  参照、豁免校验），唯一变量是压缩策略本身。
- **锚点行白名单**：POS / URL / ERROR / TARGET / STEP / GRID / NUMBERS / ACTION_FORMAT
  八类关键状态行永不压缩——结构化信息保留的下界保障。
- **零梯度组是一等公民**：全同 reward 组的 advantage 显式置零 + 方差/SNR 组过滤 +
  训练侧 TRL 接线（死组整组返回 None 走 TRL 文档化的 unscorable 语义，待上卡冒烟实测确认），
  把优势同质化问题显式建模。
- **免费模型纪律**：严禁付费 API。三条合法路径（本地权重 / NVIDIA 免费端点 /
  用户授权的免费端点）；key 只经环境变量注入，缺失时绝不伪造运行——库内降级确定性 mock，
  CLI 打印提示并如实报告行为。

## 架构总览

```mermaid
flowchart LR
    subgraph env["环境层 envs/"]
        E1["SokobanMini"]
        E2["Countdown"]
        W["ObservationCompressionWrapper<br/>★五臂压缩"]
    end
    subgraph pol["策略层 rollout/"]
        P["scripted / random / llm<br/>policy(obs)->action"]
    end
    subgraph out["轨迹与分析"]
        T["Trajectory JSONL"]
        G["budget_check ε 门<br/>metrics 锚点存活率<br/>failure clustering"]
        D["diagnostics<br/>熵 / Echo Trap"]
    end
    subgraph alg["算法层 training/（纯 Python）"]
        A1["GRPO 组相对优势"]
        A2["SNR / 方差过滤"]
    end
    subgraph trn["训练路径 train/（TRL，不进 wheel）"]
        R["GRPOTrainer + LoRA + vLLM<br/>env_adapter 桥接"]
    end
    env --> P --> T --> G & D
    T --> A1 & A2 --> R
```

```
src/agentrl/
  envs/
    base.py            最小 Env 协议（Gymnasium 同构，观测一律字符串）
    sokoban_mini.py    L1a：6x6 单箱推箱子（确定性稀疏奖励）
    countdown.py       L1b：长 horizon 数字游戏（turn-level 信号试验场）
    compact_env.py     L3：★ 观测压缩 wrapper（SCAN_ARMS 五臂全集 + 锚点白名单）
  rollout/
    schema.py          轨迹 JSONL 模型（兼容 SFT 冷启动回流）
    policy.py          统一 Policy 协议；LLMPolicy 重试→兜底→放弃埋点
    worker.py          薄封装 rollout（逐步 info 快照 + llm_abandoned_flags）
  training/
    grpo.py            组相对优势纯 Python 参考实现
    rewards.py         outcome / turn-level / mixed 三种 reward 口径
    filtering.py       方差阈值 + SNR 自适应过滤（group_keep_mask）
  analysis/
    metrics.py         成功率 / token 效率 / 失败模式聚类
    budget_check.py    ★ 五臂同预算校验器（违例即判对比无效）
    scan.py            五臂扫描引擎（锚点下限 preflight + 锚点存活率）
    diagnostics.py     策略熵 / Echo Trap / 组方差稳定性诊断
  llm/
    provider.py        OpenAI-compatible 最小客户端（指数退避重试，sleep 可注入）
train/                 真实训练路径：env_adapter / snr_reward / grpo_l1a / 配置
notebooks/             失败案例聚类分析（Phase C DoD）
scripts/               plot_curves / serve_checkpoint 一键脚本
```

## 快速上手

```bash
git clone https://github.com/EthyleneC2H4/agentrl-lab.git
cd agentrl-lab
uv sync                # 安装依赖（uv 管理，uv.lock 入库）

uv run pytest -q       # 138 个离线确定性测试全绿（不触网）
uv run ruff check .    # lint 全过
uv run agentrl demo    # 一屏看完：压缩消融 → GRPO 诊断 → SNR 过滤 → 稳定性报告
```

### 五臂扫描

```bash
uv run agentrl scan --env sokoban    # scripted/random 离线即可端到端验证
# 产物：<out>/<env>/ 下各臂轨迹 JSONL + report.json（主表 + 预算门报告；--out 默认 runs/scan）
```

扫描自带两道防线：启动前**锚点下限 preflight**（预算低于锚点 token 总量即拦截，
避免「跑完才发现违例」）；结束后**预算门报告**（bounded 四臂每步 token 必须
精确相等，违例直接判定该对比无效）。

### 真实 LLM 冒烟（免费端点，可选）

```bash
export AGENTRL_LLM_API_KEY=...          # 回退 NVIDIA_API_KEY / OPENAI_API_KEY
uv run agentrl smoke-llm                # 单条真实 LLM rollout 冒烟
uv run agentrl demo --policy llm        # demo 第 3 段改用真实模型
uv run agentrl scan --env countdown --policy llm   # 真实模型五臂预演
```

默认指向 NVIDIA 托管免费端点；也可切换任意 OpenAI-compatible 免费服务：

```bash
export AGENTRL_LLM_BASE_URL=https://opencode.ai/zen/v1
export AGENTRL_LLM_MODEL=laguna-s-2.1-free
# ↑ 实测直答格式遵从度最好的免费档；
#   免费池可用性波动大，全量扫描前先用 smoke-llm 探活
```

> key 只从环境变量读取，绝不入库。无 key 时：`demo --policy llm` 打印提示并回退本地策略；
> `smoke-llm` 与 `scan --policy llm` 打印提示后以非零码退出，而不是伪造一次运行。
> 本项目**禁止接入一切付费 API**——这是硬约束，不是建议。

## 训练路径（需 GPU）

```bash
# 冒烟先行：≤100 step 验证梯度流动
uv run python train/grpo_l1a.py --config train/configs/sokoban_grpo.yaml --smoke
# Phase C：reward 三配置串行消融（消费同一份 GPU 时长）
uv run python train/run_phase_c_ablation.py --base train/configs/countdown_grpo.yaml
```

- 载体：TRL `GRPOTrainer` + LoRA（r=16）+ bf16；vLLM colocate 可选（colocate 参数对齐为
  上卡冒烟首小时事项，见 ROADMAP P0-1）；
- 模型：Qwen2.5-0.5B/1.5B（Apache-2.0），权重经 hf-mirror 提前下载，全程离线加载；
- SNR 过滤以单列合成 reward func 接入（outcome+格式分；死组整组返回 None——TRL 文档化的
  unscorable 语义，待上卡冒烟实测确认），
  `snr_filter: off|variance|snr` 三模式 yaml 开关，语义详见 [`train/README.md`](train/README.md)；
- checkpoint→评测一键脚本：`bash scripts/serve_checkpoint.sh <ckpt_dir>`。

当前状态：**CPU 侧开发已全部收尾**，Phase B–E 为待上卡执行项，
执行序与 Runbook 见 [`ROADMAP.md`](ROADMAP.md)。

## 测试哲学（mock-first）

每个外部依赖（模型 / 端点 / 网络）都有确定性测试替身：

- LLM 测试用 `httpx.MockTransport` 注入假响应，**永不触网**；
- provider 退避睡眠可注入断言（重试序列被逐步钉住，全组测试秒级完成）；
- 收工标准：`uv run pytest -q` 全绿 + `uv run agentrl demo` EXIT=0，二者皆离线达成。

三块招牌不变量（改动前先读对应测试）：同预算严格相等、零梯度组一等公民、
锚点行白名单永不压缩。

## 文档地图

| 文档 | 内容 |
|---|---|
| [`ROADMAP.md`](ROADMAP.md) | 单一事实源：阶段规划、上卡 Runbook、缺陷清单 |
| [`AGENTS.md`](AGENTS.md) | 工程约定与协作细节 |
| [`train/README.md`](train/README.md) | 训练路径说明与 SNR 过滤接线定案 |
| [`docs/REPORT.md`](docs/REPORT.md) | 结果报告骨架（数字待上卡回填） |
| [`notebooks/failure_cases.ipynb`](notebooks/failure_cases.ipynb) | 失败模式聚类分析 |

## License

[MIT](LICENSE)
