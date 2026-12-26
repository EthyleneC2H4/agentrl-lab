<div align="center">

# AgentRL-Lab

**沿着一次多轮工具调用，跟踪动作、状态与奖励。** 用推箱子和数字运算两种环境练习智能体强化学习。

[CPU 演示](#cpu-演示) · [任务清单](data/tasks/v1/manifest.json) · [GPU 手册](docs/guide.zh-CN.md) · [English](README.md) · [![CI](https://github.com/EthyleneC2H4/agentrl-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/EthyleneC2H4/agentrl-lab/actions/workflows/ci.yml)

</div>

## CPU 演示

Countdown 示例给出三个数字，目标是得到 16。两次合法动作完成任务，最终奖励为 1。

```text
[8, 4, 2]   →   [32, 2]   →   [16]
  8 × 4 = 32      32 ÷ 2 = 16
```

```bash
git clone https://github.com/EthyleneC2H4/agentrl-lab.git
cd agentrl-lab
uv sync --locked
uv run agentrl demo
uv run agentrl scan --env sokoban --policy scripted --episodes 1 --seeds 0
```

使用 Python 3.11+ 和 uv。演示无需 GPU 或模型密钥。对照实验会把 JSON 报告与各组轨迹写入 `runs/scan/sokoban/`。

## 当前可以验证什么？

| 环节 | 入口 | 状态 |
| --- | --- | --- |
| 任务生成 | [推箱子](src/agentrl/envs/sokoban_mini.py) · [数字运算](src/agentrl/envs/countdown.py) | 每种环境 3,600 个任务，含[求解器核验](data/tasks/v1/verification.json) |
| 轨迹采集 | [智能体循环](src/agentrl/rollout/agent_loop.py) · [轨迹格式](src/agentrl/rollout/schema.py) | 可运行 CPU 脚本 |
| 奖励与方差 | [GRPO](src/agentrl/training/grpo.py) · [组过滤](src/agentrl/training/filtering.py) | Python 参考实现 |
| 训练 | [GPU 说明](train/README.md) · [实验矩阵](train/run_v1_matrix.py) | 待完成 GPU 训练与检查点评测 |

[实验报告](docs/REPORT.md)列出了预定的对照。当前离线验证覆盖实验协议，尚无正式训练结果。

[离线测试](tests/) · [AI 使用及证据要求](docs/guide.zh-CN.md#ai-使用披露) · [MIT](LICENSE)
