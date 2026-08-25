# AGENTS.md — AgentRL-Lab

## 项目用途
单卡可复现多轮工具调用 Agentic RL 训练实验室 MVP：确定性 toy 环境（Sokoban-mini / Countdown）、观测压缩 wrapper（structured vs 同预算截断对照臂）、GRPO 组相对优势的纯 Python 逻辑参考实现、SNR 轨迹过滤与稳定性诊断。

## 常用命令
```bash
uv sync
uv run pytest -q        # 测试必须离线全绿
uv run ruff check .
uv run agentrl demo
```

## 目录导览
- `src/agentrl/envs/` 环境与压缩 wrapper；`base.py` 是协议源
- `src/agentrl/training/` GRPO/rewards/filtering —— 纯 Python 参考实现，禁止引入 torch
- `src/agentrl/analysis/diagnostics.py` 熵/Echo Trap 诊断
- `tests/` 与模块一一对应；新增功能先补测试

## 代码约定
- Python ≥3.11；类型注解齐全；中文简短 docstring；line-length 100
- 环境实现 `envs.base.Env` 协议；观测一律字符串
- reward 约定：成功 +1.0，其余 0.0（稀疏 outcome 口径）

## Provider 配置（mock-first）
本仓库核心路径零网络依赖。可选真实模型走 OpenAI-compatible provider：
- 免费节点示例：`https://integrate.api.nvidia.com/v1`（NVIDIA 托管免费端点，
  model 如 `nvidia/llama-3.3-nemotron-super-49b-v1`）
- key 只从环境变量读取；缺失时优雅降级 mock 并打印提示
- **严禁硬编码付费服务端点或密钥**

## 边界声明
不自造 trainer / 分布式调度；真实训练接 TRL 或 verl（见 README Roadmap）。
