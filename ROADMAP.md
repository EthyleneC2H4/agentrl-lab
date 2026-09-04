# AgentRL-Lab v1.0 Roadmap

更新时间：2026-09-05。本文是当前唯一执行状态源；历史阶段说明已移除，避免与正式协议冲突。

## 完成定义

v1.0 的完成标准是协议正确且结果可复现，不要求 structured compression、verified progress
或 SNR 必须产生正收益。创建 `v1.0` tag 前必须同时具备：

- 固定 Qwen2.5-0.5B checkpoint revision、本地 greedy 结构化工具调用；
- 每个训练条件恰好 seeds 0/1/2；
- 两环境、三难度、每档 100 个 held-out test 任务的配对五臂评测；
- run manifests、原始 JSONL/CSV、聚合表、95% CI、Holm 校正、曲线和失败 run 记录；
- 不含占位值的最终 `docs/REPORT.md` 与 AI 使用披露；
- Python 3.11/3.12 CI、wheel build 和全部离线 DoD 通过。

## 当前状态

| 阶段 | 状态 | 证据/产物 |
|---|---|---|
| CPU 契约修复 | 完成 | 严格 parser、终止语义、空组/不等长、四组 SNR、无 fallback 正式路径 |
| 固定任务语料 | 完成 | `data/tasks/v1/*.jsonl`、`manifest.json`、`verification.json` |
| 统一 AgentLoop | 完成 | 训练/评测共享 tool specs、完整历史、环境真值 oracle |
| tokenizer 预算 | 完成 | 原始历史入轨迹；动作账本+最新状态经 template/tools 计数；tensor=512 |
| 训练运行时 | CPU 代码完成 | TRL 1.10、LoRA、20-step smoke、resume、增量指标、12-run planner |
| 正式评测/统计 | CPU 代码完成 | 五臂配对 runner、raw artifacts、hierarchical bootstrap、Holm |
| GPU smoke | 待执行 | 用户提供 5090 后开始 |
| 正式训练与评测 | 待执行 | smoke 通过并冻结配置后开始 |
| 报告与 v1.0 tag | 待执行 | 只在所有 manifests 完整且报告无占位后执行 |

## 已关闭的 CPU 阻断项

- 删除无效 `max_prompt_length`；训练依赖进入独立 `train` group 并锁定
  `trl==1.10.0`。
- 训练 adapter 首轮返回真实初始观测；除生命周期 `reset` 外只公开 `move` 或
  `combine`，而 TRL 明确不把 `reset` 放入模型工具 schema。
- 正式训练和评测统一结构化工具调用；旧 `ACTION:` 只作离线/免费端点 smoke。
- 完整消息历史、工具 schema 与 chat template 进入模型 tokenizer 预算；attention mask
  承担 padding。
- 任务从版本化 manifest 加载。Sokoban 最优深度为 6–8/9–12/13–16；Countdown 使用
  4/5/6 个数字且最短解为 3/4/5 步。
- reward 只允许 `outcome` 和 `outcome_plus_verified_progress`；格式或合法动作不再形成成功
  奖励，旧 `turn/mixed` fail fast。
- `generation_batch_size=32`、`num_generations=8`，过滤批次固定四组；完整 SNR 指标增量落盘。
- provider 任一步触发默认动作的 smoke/scan 非零退出；正式本地评测没有
  默认动作 fallback。
- 修复空 reward group、臂间轨迹长度差、未知 policy、非法运算符、worker 截断、策略跨
  episode 复用、Echo Trap 重叠计数与无效测试断言。

## GPU Stage 1：20-step 预检

前置：用户明确提供并授权使用 5090 服务器；本阶段不自动购买或租用服务。

```bash
uv sync --locked --group train
uv run python scripts/verify_task_manifests.py
uv run python scripts/verify_qwen_token_budget.py
uv run python train/grpo_l1a.py \
  --config train/configs/sokoban_grpo.yaml \
  --run-id smoke-sokoban-s0 \
  --smoke

uv run python train/grpo_l1a.py \
  --config train/configs/sokoban_grpo.yaml \
  --run-id smoke-sokoban-s0 \
  --smoke \
  --resume-from-checkpoint runs/smoke-sokoban-s0/checkpoint-10

uv run python scripts/validate_smoke_run.py \
  runs/smoke-sokoban-s0/run_manifest.json
```

必须逐项通过，否则停止，不启动正式矩阵：

- 精确 model/tokenizer revision 与 LoRA 成功加载；
- 结构化 tool call 能驱动共享环境，首轮可见初始状态；
- 一个 filtering batch 恰有四个 group；
- reward variance、advantage std 非零，loss 有限；
- kept/dropped、batch SNR、zero-variance、advantage std 出现在增量 metrics；
- `final-checkpoint` 保存成功，并能从同一 run manifest 的 checkpoint 恢复；
- `use_vllm=false`，不引入 colocate/importance-sampling 额外变量。

## GPU Stage 2：冻结与训练

先运行 9 个不依赖 reward 选择的 SNR-off 条件：

```bash
uv run python train/run_v1_matrix.py --stage base
```

再把 6 个 Countdown complete manifests 显式传给 validation 评测，只使用冻结的
`structured` arm；选定并记录 reward mode 后再启动剩余 3 个 SNR-on run：

```bash
uv run python train/run_v1_evaluation.py \
  <six-countdown-training-manifests> \
  --split validation --envs countdown --arms structured \
  --out-root runs/v1/validation

uv run python train/run_v1_matrix.py \
  --stage snr \
  --snr-reward-mode <outcome-or-outcome_plus_verified_progress>
```

固定训练矩阵共 12 runs：Sokoban outcome ×3；Countdown 两 reward modes ×3；选中 reward
mode 的 SNR-on ×3。每个输出目录唯一且不可覆盖，中断只能绑定原 manifest 恢复。

## GPU Stage 3：正式评测

把 12 个 complete training manifests 显式传给 `train/run_v1_evaluation.py`。规划器对每个
checkpoint 在两个环境上生成配对五臂运行；每个环境固定 300 个 test 任务，臂顺序按任务与
训练 seed 确定性轮换。任何 bounded 输入不是 512 token，或基础设施重试后仍失败，整次 run
标为 invalid。

主指标是 success rate；次指标包括步数、完整 prompt token、压缩率、状态事实存活率、
Echo Trap 与训练日志中的零优势比例。`off` 仅作成本参照，`oracle` 仅作上界。

## Release Stage

只从显式 complete manifests 聚合：

```bash
uv run python scripts/aggregate_v1_results.py \
  <all-evaluation-run-manifests> \
  --out runs/v1/release

uv run --with matplotlib python scripts/plot_curves.py \
  <all-training-run-manifests> \
  --out docs/grpo-curves.png
```

聚合器要求每个 condition/environment/difficulty 都具有 seeds 0/1/2，并生成层次 bootstrap
95% CI；structured 对 naive/head 的差异使用 Holm 校正。结果无论正向、零效应或负向都发布，
不得按 test 结果重新调参。

最后执行全部验收、把 `docs/REPORT.md` 的 `GPU_PENDING` 替换为真实 manifest-derived 数字，
再创建 `v1.0` tag。
