# Train —— 真实训练路径（GPU 上卡时启用；不进 wheel）

本目录独立于 `src/agentrl` 库本体：调用 TRL/PEFT 的脚本与配置放这里。
**不自造 trainer**——TRL `GRPOTrainer` 是唯一载体。

## 结构

```
train/
  env_adapter.py            envs.base.Env → TRL environment_factory 适配层（纯 Python，可离线单测）
  snr_reward.py             P1-4 单列合成 reward func + SNR 组过滤（纯 Python，可离线单测）
  grpo_l1a.py               L1a/L1b 训练入口（import trl/torch 延迟到函数内；--smoke ≤100 step）
  run_phase_c_ablation.py   Phase C 串行消融启动器（reward 三配置 × seeds；--dry-run 离线验证）
  configs/
    sokoban_grpo.yaml       L1a 超参
    countdown_grpo.yaml     L1b 超参（reward_mode: outcome|turn|mixed 消融开关）
```

## 设计要点（2026-08 调研结论）

- TRL GRPOTrainer 已原生支持 agent training：`environment_factory` 接一个环境类，
  其公开方法自动注册为工具；`reset()` 返回值作为观测追加到对话；
  `get_reward()` 让环境自有奖励（outcome 口径天然契合）。
  要求 `transformers>=5.2.0`、TRL ≥1.5。
- 因此适配层是 **environment 类**（reset/_outcome_reward/tool 方法），
  而非旧规划的「reward function 适配」；格式奖励并入单列 reward func（见下节）。
- verl agent_loop 从并列备选降级为最后手段（仅当 TRL 路径受阻满 2 天才评估）。

## SNR 过滤接线方案（P1-4 定案，2026-08-26）

Phase E 的「SNR 过滤 on/off 消融」需要的训练侧接线，经 TRL v1.10 源码/文档调研后定案：

**采用：单列合成 reward func 组过滤**（`snr_reward.build_snr_reward_func`）

- TRL 文档化语义：reward func 对某行返回 `None` 且所有奖励列皆 None → 该行进入
  `unscorable_mask`——剔出组 baseline、advantage 强制 0。这就是「丢弃死组」的官方通道；
- 关键约束：多奖励列并存时单列 None 无效（各列 nansum 合成，其余列照常计分）
  → outcome 与格式分**合成单列**后再按组过滤；
- adapter 奖励方法因此命名为 `_outcome_reward`（下划线私有）：避开 `get_reward`
  自动包装产生第二列，也避开公开方法被注册为模型可调用工具；
- 过滤决策复用库本体纯逻辑 `agentrl.training.filtering.group_keep_mask`
  （off/variance/snr 三模式），yaml 开关 `snr_filter`，`off` 时与旧双列求和逐值等价
  （消融对照臂零漂移——代码级逐值断言已测，端到端一致性列入上卡必验④）；
  埋点 `last_stats`（n_groups/n_kept/batch_snr）供诊断。

**否决的备选**：
- TrainerCallback 改 batch/loss —— HF 回调无张量干预通道（只能读 log），不可行；
- 数据集侧预过滤 —— 在线 agentic 分组发生在 trainer 内部（RepeatSampler），
  数据集层无从介入；
- 子类化 GRPOTrainer 改 `_generate_and_score_completions` 私有产物 —— 可行但耦合
  私有实现，版本漂移风险大，仅作兜底。

**上卡冒烟必验项**（并入 P0-1 冒烟清单）：① 整组 None 后日志出现 unscorable 警告
且 `frac_reward_zero_std` 曲线正常；② 死组的 loss 贡献为 0（beta 保持默认 0，
避免 KL 泄漏拉向 ref 策略）；③ 若 None 语义与调研不符 → 启用子类化兜底方案；
④ `mode=off` 的 reward 数值与旧双列求和端到端一致（抽一组日志人工核对，
代码级等价已有单测但真实 TEL 管线未经上卡验证）。
另注意：TRL 已有实验性 `GRPOWithReplayBufferTrainer`（死组换历史好组）与规划中的
async dynamic sampling，v1.0 不引入（不自造边界外的载体），记录备查。

## 使用（需用户批准租卡后）

```bash
# Phase B：L1a 冒烟 → 全长
uv run python train/grpo_l1a.py --config train/configs/sokoban_grpo.yaml --smoke
uv run python train/grpo_l1a.py --config train/configs/sokoban_grpo.yaml

# Phase C：reward 三配置 × 2 种子（串行消费 GPU，避免空转计费）
uv run python train/run_phase_c_ablation.py --base train/configs/countdown_grpo.yaml
```

权重提前经 hf-mirror.com 免费镜像下载至本地，训练全程离线加载。

## Phase D 五臂扫描的两条路径

1. **¥0 预演（推荐先行）**：免费 NVIDIA 端点只做推理——
   `AGENTRL_LLM_API_KEY=... uv run agentrl scan --policy llm`；
2. **训练后复测**：`bash scripts/serve_checkpoint.sh <ckpt_dir>`（P1-7 一键脚本：
   默认 vLLM 原生 LoRA serve，`--merge` 先合并适配器；本机仅做参数校验、需上卡实跑）
   起 OpenAI-compatible 端点，按脚本打印的 export 行设好 `AGENTRL_LLM_BASE_URL/MODEL`
   后同样跑 `agentrl scan --policy llm`。
   两条路径共用同一扫描引擎与同预算闸门（含启动前锚点下限 preflight），结果直接可比。
