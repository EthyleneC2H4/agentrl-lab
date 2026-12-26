# AgentRL-Lab · 训练协议与 GPU 手册

[返回首页](../README.zh-CN.md) · [English](guide.md)

## 已完成内容

- 版本化任务语料：6×6 单箱 Sokoban 与 4/5/6 数字 Countdown。每个环境、每个难度包含
  1,000 train、100 validation、100 held-out test 任务；精确求解器逐题验证最优深度，
  checksum 与验证报告位于 [`data/tasks/v1`](../data/tasks/v1)。
- 训练和评测共享结构化工具协议。`AgentLoop` 与 schema-v2 轨迹保存完整原始
  assistant/tool 历史；格式错误计为模型失败，基础设施错误只重试一次，仍失败则
  整次 run 无效。
- tokenizer-aware 完整输入预算：checkpoint tokenizer 对 chat template、工具 schema 和历史
  一并计数。bounded arms 在分臂压缩前统一把原始 tool 封装折叠为动作账本+最新状态，
  再通过 attention mask 产生严格 512-token tensor，不向可见文本写入 `[PAD]`。`off` 是
  无预算成本参照，`oracle` 由环境状态真值生成且只作上界。
- 纯 Python GRPO 优势与 variance/SNR 过滤，显式记录 kept/dropped group、batch SNR、
  zero-variance/zero-advantage group、advantage std 和结构化调用率。
- 固定 `trl==1.10.0` 的训练路径：LoRA、20-step smoke、不可覆盖 run manifest、增量
  JSONL/CSV 指标、同 manifest checkpoint resume，以及固定三种子 12-run 正式矩阵。
- 严格本地 checkpoint 五臂评测：配对任务与轮换臂顺序、schema-v2 轨迹、原始 CSV/JSONL、
  状态事实存活率、Echo Trap、hierarchical bootstrap 95% CI、配对差异与 Holm 校正。
- Python 3.11/3.12 离线 CI、ruff、wheel build、demo、配置预检和确定性模型/provider 替身。

## 快速开始

```bash
uv sync --locked
uv run pytest -q
uv run ruff check .
uv run agentrl demo
uv build
```

验收命令本身不需要 API key、GPU 或模型下载；若依赖尚未缓存，首次
`uv sync` 可能访问所配置的 Python 包索引。

旧 `ACTION:` 文本路径仅保留为廉价协议 smoke：

```bash
uv run agentrl scan --env sokoban --policy scripted
```

它不是 v1.0 正式数据。正式结果只接受本地 checkpoint 经结构化 `AgentLoop` 产生的轨迹。

## 目录

```text
src/agentrl/envs/        环境、任务 manifest、结构化工具适配器
src/agentrl/rollout/     AgentLoop、tokenizer 预算、schema-v2 轨迹、旧 worker
src/agentrl/training/    无 torch 的 GRPO/SNR 参考逻辑
src/agentrl/evaluation/  正式 checkpoint runner 与配对统计
src/agentrl/llm/         探索性兼容 provider 与本地 HF backend
train/                   TRL/PEFT 入口、配置、训练/评测矩阵规划器
scripts/                 语料验证、manifest 聚合、曲线绘制
data/tasks/v1/           固定任务、checksum、求解验证报告
docs/REPORT.md           GPU_PENDING 的发布报告模板
```

## GPU 执行手册

GPU 阶段需单独授权。在服务器安装锁定的训练依赖：

```bash
uv sync --locked --group train
uv run python scripts/verify_qwen_token_budget.py

uv run python train/grpo_l1a.py \
  --config train/configs/sokoban_grpo.yaml \
  --run-id smoke-sokoban-s0 \
  --smoke
```

smoke 固定为 20 optimizer steps。只有在模型/LoRA 加载、结构化工具调用、非零 reward 方差、
非零 advantage、四个 GRPO group、有限 loss、checkpoint 保存与恢复全部通过后，才允许启动
全量矩阵。

```bash
uv run python train/grpo_l1a.py \
  --config train/configs/sokoban_grpo.yaml \
  --run-id smoke-sokoban-s0 \
  --smoke \
  --resume-from-checkpoint runs/smoke-sokoban-s0/checkpoint-10

uv run python scripts/validate_smoke_run.py \
  runs/smoke-sokoban-s0/run_manifest.json
```

先启动不依赖 reward 选择的 9 个 SNR-off 基础 run：

```bash
uv run python train/run_v1_matrix.py --stage base
```

随后只在 validation split、固定 structured arm 上评测 6 个 Countdown 候选 checkpoint，
选定 reward mode 后再启动 3 个 SNR-on run：

```bash
uv run python train/run_v1_evaluation.py \
  runs/v1/train/countdown_{outcome,outcome_plus_verified_progress}_snr_off_s{0,1,2}/run_manifest.json \
  --split validation --envs countdown --arms structured \
  --out-root runs/v1/validation

uv run python train/run_v1_matrix.py \
  --stage snr \
  --snr-reward-mode "${SELECTED_REWARD:?Set the reward mode chosen on validation}"
```

最终矩阵固定为：

- Sokoban `outcome`，seeds 0/1/2；
- Countdown `outcome` 与 `outcome_plus_verified_progress`，各 seeds 0/1/2；
- validation 选中 reward mode 的 SNR-on，seeds 0/1/2；SNR-off 复用相应对照 run。

正式评测和聚合只读取明确列出的已完成实验清单。

以下命令使用 Bash。将 `SELECTED_REWARD` 设为验证集选出的奖励模式，确认所有训练清单完成、评测配置冻结后再运行。

```bash
: "${SELECTED_REWARD:?Set the reward mode chosen on validation}"
runs=(
  sokoban_outcome_s{0,1,2}
  countdown_{outcome,outcome_plus_verified_progress}_snr_off_s{0,1,2}
  countdown_"${SELECTED_REWARD}"_snr_on_s{0,1,2}
)
train_files=()
eval_files=()
for run_id in "${runs[@]}"; do
  train_files+=("runs/v1/train/$run_id/run_manifest.json")
  eval_files+=("runs/v1/eval/${run_id}_test_"{sokoban,countdown}/run_manifest.json)
done
uv run python train/run_v1_evaluation.py "${train_files[@]}" &&
  uv run python scripts/aggregate_v1_results.py "${eval_files[@]}" --out runs/v1/release
```

任何脚本都不会扫描“最新 run”，输出目录不可覆盖；配置冻结前不得读取 held-out test split。

## 协议不变量

1. `structured / naive_truncate / head_only / oracle` 每次输入 tensor 都严格为 512 token，
   `max_diff=0`；非 padding 语义 token 单独报告。
2. `off` 只作成本参照，不参与同预算因果推断；`oracle` 只作不可部署的上界。
3. reward 仅允许 `outcome` 与 `outcome_plus_verified_progress`。旧 `turn/mixed` 直接报迁移
   错误；合法动作、格式正确或提前停止都不能单独得到成功奖励。
4. 正式推理固定 greedy + 本地 checkpoint。免费外部端点只作探索性 smoke，默认动作不得混入
   正式数据。
5. v1.0 完成标准是“协议正确且结果可复现”，不预设正向结论。

剩余 GPU 闸门见 [`ROADMAP.md`](../ROADMAP.md)，操作细节见
[`train/README.md`](../train/README.md)。

## AI 使用披露

本项目使用 AI 编码助手进行代码审计、实现、测试与文档整理。所有实验结论必须能由提交的
run manifest 和原始机器可读产物重新生成；没有对应原始数据的 AI 生成数字不得进入报告。

## License

[MIT](../LICENSE)
