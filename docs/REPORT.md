# AgentRL-Lab 稳定性报告（v1.0 骨架）

> 动机-方法-数字-局限四段式；占位数字待 GPU 产出后由 `scripts/plot_curves.py`
> 与 `agentrl scan` 报告回填。**陌生人 15 分钟应能读懂并复现主表。**

## 1. 动机

多轮工具调用 Agentic RL 在稀疏 outcome 奖励下有两个已知痛点：
(a) 组内全对/全错导致 GRPO 优势同质化（零梯度组）；
(b) 长 horizon 工具输出的观测冗余挤占上下文，朴素截断又丢失关键状态。
本实验室用确定性 toy 环境把这两个问题拆成可测量的消融。

## 2. 方法

- L1a Sokoban-mini（6 步参考解）/ L1b Countdown（自采样可解任务）；
- GRPO 组相对优势纯 Python 参考实现 + TRL `GRPOTrainer` 上卡路径
  （`environment_factory` 适配层，LoRA r=16, bf16, vLLM colocate 可选）;
- ★ 观测压缩五臂同预算扫描：structured / naive_truncate / head_only / oracle
  受 ε=0 同预算门约束，off 作成本上界参照；
- 稳定性诊断：策略熵、Echo Trap、组方差序列、SNR 自适应过滤；
- SNR 组过滤训练侧接线：outcome+格式分合成单列 reward func，死组整组返回 None
  （TRL unscorable 语义 = 剔出 baseline 且 advantage 置零）；`snr_filter`
  off/variance/snr 三模式，off 与双列求和逐值等价（详见 `train/README`）。

## 3. 数字（待回填）

| 实验 | 指标 | 数值 | 产物 |
|---|---|---|---|
| Phase B: L1a GRPO ×2 seeds | 最终成功率 / 奖励曲线 | TBD | runs/sokoban_grpo_s*/metrics.csv |
| Phase C: reward 三配置 ×2 seeds | 成功率 / 样本效率对比表 | TBD | runs/phase_c/ + notebooks/failure_cases.ipynb |
| Phase D: 五臂扫描 ×2 seeds | 主表（成功率/token 效率/锚点存活率） | TBD | runs/scan/*/report.json |
| SNR 过滤 on/off | 训练稳定性对照 | TBD | docs/ |

## 4. 局限

- toy 环境外部效度有限：结论以「机制存在性」而非「SOTA」为目标；
- turn-level 过程奖励在 Countdown 中以合法动作比例为代理，非通用 PRM；
- 免费端点模型与本地 0.5B 存在能力差，五臂预演数据与训练后复测需分别报告；
- 免费端点池可用性波动大（2026-08-26 实测冒烟可用、扫描中途整池宕机），
  预演数字必须附探活时间与放弃率（n_abandoned/n_calls）注记方有效。
