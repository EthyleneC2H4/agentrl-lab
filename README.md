<div align="center">

# AgentRL-Lab

**Follow a multi-turn tool call from action to reward.** Practice agent reinforcement learning with Sokoban and Countdown.

[CPU demo](#cpu-demo) · [Task manifest](data/tasks/v1/manifest.json) · [GPU runbook](docs/guide.md) · [简体中文](README.zh-CN.md) · [![CI](https://github.com/EthyleneC2H4/agentrl-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/EthyleneC2H4/agentrl-lab/actions/workflows/ci.yml)

</div>

## CPU demo

The Countdown example starts with three numbers and a target of 16. Two legal actions reach the target and earn a final reward of 1.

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

Use Python 3.11+ and uv. The demo needs no GPU or model key. The scan writes a JSON report and per-arm trajectories under `runs/scan/sokoban/`.

## What can I run?

| Layer | Entry point | Status |
| --- | --- | --- |
| Task generation | [Sokoban](src/agentrl/envs/sokoban_mini.py) · [Countdown](src/agentrl/envs/countdown.py) | 3,600 tasks per environment, with [solver checks](data/tasks/v1/verification.json) |
| Rollouts | [Agent loop](src/agentrl/rollout/agent_loop.py) · [Trajectory schema](src/agentrl/rollout/schema.py) | Scripted CPU runs |
| Reward and variance | [GRPO](src/agentrl/training/grpo.py) · [Group filtering](src/agentrl/training/filtering.py) | Python reference implementations |
| Training | [GPU instructions](train/README.md) · [Run matrix](train/run_v1_matrix.py) | GPU runs and checkpoint evaluation pending |

The [experiment report](docs/REPORT.md) describes the planned comparisons. The offline checks establish the protocol, and no trained-model results are claimed.

[Offline tests](tests/) · [AI use and run provenance](docs/guide.md#ai-use-disclosure) · [MIT](LICENSE)
