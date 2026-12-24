# AgentRL-Lab

**English** · [简体中文](README.zh-CN.md) · [![CI](https://github.com/EthyleneC2H4/agentrl-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/EthyleneC2H4/agentrl-lab/actions/workflows/ci.yml) · [MIT](LICENSE)

Practice multi-turn tool use and reinforcement learning with Sokoban and Countdown. The CPU protocol and offline demo are ready. GPU training and checkpoint evaluation are [still pending](docs/REPORT.md), with no v1.0 training results yet.

```bash
uv sync
uv run agentrl demo
```

Follow a scripted action through the environment’s legality check and inspect its reward. The demo runs locally without a model key.

## What is implemented

- Versioned task corpora: 6×6 single-box Sokoban and 4/5/6-number Countdown, with
  1,000 train, 100 validation, and 100 held-out test tasks per difficulty and environment.
  Exact solvers verify every optimal depth; checksums and the verification report live in
  [`data/tasks/v1`](data/tasks/v1).
- One structured tool protocol for training and evaluation. `AgentLoop` and schema-v2 trajectories
  preserve the full raw assistant/tool message history; malformed calls fail the model episode,
  and infrastructure errors are retried once before invalidating the run.
- Tokenizer-aware input budgeting. The complete chat template, tool schema, and history are
  counted by the checkpoint tokenizer. For bounded arms, raw tool envelopes are normalized to an
  action ledger plus the latest state before arm-specific compression. They produce exactly 512
  tensor tokens through attention-mask padding; no visible `[PAD]` text is inserted. `off` is an
  unbounded cost reference, and `oracle` is an upper bound driven by environment state truth.
- Pure-Python GRPO advantages and variance/SNR filtering, including empty-group checks and
  telemetry for kept/dropped groups, batch SNR, zero-variance/zero-advantage groups, advantage
  standard deviation, and structured-call rate.
- A pinned TRL training path (`trl==1.10.0`) with LoRA, 20-step smoke mode, immutable run
  manifests, incremental JSONL/CSV metrics, manifest-bound checkpoint resume, and a fixed
  12-run, three-seed experiment matrix.
- Strict local-checkpoint evaluation with paired five-arm ordering, schema-v2 trajectories,
  raw CSV/JSONL, state-fact survival, Echo Trap, hierarchical bootstrap confidence intervals,
  paired differences, and Holm correction.
- Offline Python 3.11/3.12 CI, lint, wheel build, demo, config validation, and deterministic
  model/provider test doubles.

## Quick start

```bash
uv sync --locked
uv run pytest -q
uv run ruff check .
uv run agentrl demo
uv build
```

The checks themselves require no API key, GPU, or model download. An initial `uv sync` may access
the configured Python package index when dependencies are not already cached.

The legacy text-action scan remains useful as a cheap protocol smoke test:

```bash
uv run agentrl scan --env sokoban --policy scripted
```

It is not a formal v1.0 result. Formal results only accept local checkpoints through the
structured `AgentLoop`.

## Repository map

```text
src/agentrl/envs/        deterministic environments, task manifests, structured tool adapters
src/agentrl/rollout/     AgentLoop, tokenizer budgeter, schema-v2 trajectories, legacy workers
src/agentrl/training/    pure-Python GRPO and filtering references (no torch)
src/agentrl/evaluation/  strict checkpoint runner and paired statistics
src/agentrl/llm/         OpenAI-compatible smoke provider and local HF checkpoint backend
train/                   TRL/PEFT entry points, configs, training/evaluation matrix planners
scripts/                 corpus verification, manifest aggregation, curve plotting
data/tasks/v1/           frozen manifests, checksums, solver verification report
docs/REPORT.md           release report template; explicitly marked GPU-pending
```

## GPU runbook

GPU execution is a separate authorized stage. Install the locked training group on the server:

```bash
uv sync --locked --group train
uv run python scripts/verify_qwen_token_budget.py

uv run python train/grpo_l1a.py \
  --config train/configs/sokoban_grpo.yaml \
  --run-id smoke-sokoban-s0 \
  --smoke
```

The smoke run is exactly 20 optimizer steps. It must demonstrate model/LoRA loading, structured
tool calls, non-zero reward variance and advantages, four GRPO groups, finite loss, checkpoint
save, and resume before the full matrix is allowed.

```bash
uv run python train/grpo_l1a.py \
  --config train/configs/sokoban_grpo.yaml \
  --run-id smoke-sokoban-s0 \
  --smoke \
  --resume-from-checkpoint runs/smoke-sokoban-s0/checkpoint-10

uv run python scripts/validate_smoke_run.py runs/smoke-sokoban-s0/run_manifest.json
```

Use the actual checkpoint-10 path created inside the smoke run directory.

Run the nine SNR-off base conditions first:

```bash
uv run python train/run_v1_matrix.py --stage base
```

Evaluate the six Countdown candidate checkpoints on `validation` with one frozen arm, select the
reward mode from those manifests, then launch the remaining three runs:

```bash
uv run python train/run_v1_evaluation.py \
  <six-countdown-training-manifests> \
  --split validation --envs countdown --arms structured \
  --out-root runs/v1/validation

uv run python train/run_v1_matrix.py \
  --stage snr \
  --snr-reward-mode outcome_plus_verified_progress
```

The completed matrix contains exactly 12 runs:

- Sokoban `outcome`, seeds 0/1/2;
- Countdown `outcome` and `outcome_plus_verified_progress`, seeds 0/1/2;
- Countdown SNR-on for the validation-selected reward mode, seeds 0/1/2; its SNR-off runs are
  reused from the preceding conditions.

Formal evaluation is planned only from explicitly listed completed training manifests:

```bash
uv run python train/run_v1_evaluation.py \
  <training-run-1>/run_manifest.json \
  <training-run-2>/run_manifest.json \
  <...all-complete-training-manifests...>

uv run python scripts/aggregate_v1_results.py \
  <eval-run-1>/run_manifest.json \
  <eval-run-2>/run_manifest.json \
  <...all-complete-eval-manifests...> \
  --out runs/v1/release
```

No script scans for a “latest” run, no output directory is overwritten, and the held-out test
split must not be opened before the configuration is frozen.

## Protocol invariants

1. `structured`, `naive_truncate`, `head_only`, and `oracle` use an identical 512-token input
   tensor budget (`max_diff=0`). Semantic non-padding tokens are reported separately.
2. `off` is a cost reference and is excluded from same-budget causal claims; `oracle` is an
   upper bound, not a deployable method.
3. Training rewards are `outcome` or `outcome_plus_verified_progress`. Legacy `turn` and
   `mixed` values fail fast. Legal actions, formatting, and early stopping do not independently
   earn success reward.
4. Formal inference is greedy and local. Free external endpoints are exploratory smoke only;
   fallback actions can never enter formal data.
5. v1.0 means protocol-correct and reproducible, not necessarily a positive result.

See [`ROADMAP.md`](ROADMAP.md) for the remaining GPU gates and
[`train/README.md`](train/README.md) for operational details.

## AI-use disclosure

AI coding assistants were used for repository auditing, implementation, tests, and documentation.
All experimental claims must be regenerated from committed manifests and raw artifacts; no
AI-generated numerical result is accepted without the corresponding machine-readable run data.

## License

[MIT](LICENSE)
