# Train —— 真实训练路径（GPU 上卡时启用；不进 wheel）

本目录独立于 `src/agentrl` 库本体：调用 TRL/PEFT 的脚本与配置放这里。
**不自造 trainer**——TRL `GRPOTrainer` 是唯一载体。

## 结构

```
train/
  env_adapter.py        envs.base.Env → TRL environment_factory 适配层（纯 Python，可离线单测）
  grpo_l1a.py           L1a 冒烟/完整训练入口（import trl/torch 延迟到函数内）
  configs/
    sokoban_grpo.yaml   训练超参（seed 固定、wandb 关闭时 CSV 双写）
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
uv run python train/grpo_l1a.py --config train/configs/sokoban_grpo.yaml --smoke  # ≤100 step 冒烟
uv run python train/grpo_l1a.py --config train/configs/sokoban_grpo.yaml          # 全长
```

权重提前经 hf-mirror.com 免费镜像下载至本地，训练全程离线加载。
