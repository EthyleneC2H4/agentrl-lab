# Train —— 真实训练路径（GPU 上卡时启用；不进 wheel）

本目录独立于 `src/agentrl` 库本体：调用 TRL/PEFT 的脚本与配置放这里。
**不自造 trainer**——TRL `GRPOTrainer` 是唯一载体。

## 结构

```
train/
  env_adapter.py            envs.base.Env → TRL environment_factory 适配层（纯 Python，可离线单测）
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
- 因此适配层是 **environment 类**（reset/get_reward/tool 方法），
  而非旧规划的「reward function 适配」；格式奖励只作 trainer-owned 辅助信号。
- verl agent_loop 从并列备选降级为最后手段（仅当 TRL 路径受阻满 2 天才评估）。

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
