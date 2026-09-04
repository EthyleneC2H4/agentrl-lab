# Training and formal evaluation

`train/` contains the GPU path and is not packaged in the wheel. The library core remains free of
torch. TRL, transformers, torch, datasets, accelerate, PEFT, and jmespath are locked in the
separate `train` dependency group.

## Files

```text
env_adapter.py             shared structured tool environments exposed to TRL
snr_reward.py              single reward column plus group variance/SNR filtering
grpo_l1a.py                config validation, trainer construction, run manifests, resume
run_phase_c_ablation.py    legacy two-reward planner; retained for focused experiments
run_v1_matrix.py           fixed 12-run, seeds 0/1/2 training matrix
evaluate_checkpoint.py     one strict local-checkpoint five-arm evaluation
run_v1_evaluation.py       explicit training manifests -> paired cross-environment evaluations
configs/*.yaml             pinned model/training/evaluation templates
```

## Dependency and model contract

```bash
uv sync --locked --group train
```

- TRL is fixed at 1.10.0; the code follows its documented agent-training
  `environment_factory` contract.
- The base model is `Qwen/Qwen2.5-0.5B-Instruct` at revision
  `c89bee90d9f811437d9735454613c35b4a3c4dc8`. Model and tokenizer revisions must match.
- `use_vllm=false` is mandatory for v1.0.
- Each environment exposes only the lifecycle `reset` plus `move` or `combine`; TRL explicitly
  excludes `reset` from the model tool schema. Reward and oracle hooks remain private.
- Config validation can run without importing or downloading a model:

```bash
uv run python train/grpo_l1a.py --config train/configs/sokoban_grpo.yaml --validate-only
uv run python train/grpo_l1a.py --config train/configs/countdown_grpo.yaml --validate-only
uv run python scripts/verify_qwen_token_budget.py
```

## Reward and filtering semantics

Only two reward modes exist:

- `outcome`: 1.0 only when solved, otherwise 0.0;
- `outcome_plus_verified_progress`: outcome plus at most 0.2 solver-verified progress.

`turn` and `mixed` are migration errors. Formatting, legal moves, and early stopping do not earn
success reward.

The SNR reward function is a single TRL reward column. Whole groups return `None` when filtered,
using TRL's unscorable semantics. `generation_batch_size=32` and `num_generations=8` produce four
groups per filtering batch. `max_completion_length` is the total multi-turn completion budget
(including tool results), so it is 4,096 for Sokoban and 1,024 for Countdown rather than a
single-action token cap. Incremental logs include:

```text
snr/n_groups
snr/n_kept
snr/n_dropped
snr/batch_snr
snr/zero_variance_groups
snr/advantage_std
snr/zero_advantage_fraction
snr/structured_call_fraction
```

The first GPU smoke must verify the upstream TRL behavior empirically before full training.

## Run safety and resume

Every run creates `run_manifest.json` before model construction. A non-empty output directory is
never overwritten. The manifest records config hash, task checksum, git SHA, runtime, fixed
revision, status, metrics, tokenizer hash, and final checkpoint. Metrics are appended to JSONL and
refreshed in CSV at every log event.

LoRA final checkpoints remain adapter checkpoints. Formal evaluation detects
`adapter_config.json`, loads its declared base model at the revision pinned by the training
manifest, and then attaches the adapter; it does not silently resolve the latest base revision.

Resume requires all of the following:

- the checkpoint is inside the same output directory;
- the original run manifest exists;
- the effective config hash is unchanged;
- the task manifest contents still match the recorded checksum.

```bash
uv run python train/grpo_l1a.py \
  --config <derived-config.yaml> \
  --resume-from-checkpoint <same-run>/checkpoint-100
```

## Execution order

1. Run the 20-step Sokoban smoke with a unique `--run-id`.
2. Resume the same run from `checkpoint-10`, then run
   `scripts/validate_smoke_run.py <run>/run_manifest.json`. The validator requires finite loss,
   non-zero reward variance/advantage, four groups, kept groups, checkpoint save, and resume proof.
3. Launch the nine SNR-off base runs:

```bash
uv run python train/run_v1_matrix.py --stage base
```

4. Evaluate the six Countdown candidate manifests only on validation with a frozen arm, record the
   selected reward mode, and launch the three SNR-on runs:

```bash
uv run python train/run_v1_evaluation.py \
  <six-countdown-training-manifests> \
  --split validation --envs countdown --arms structured \
  --out-root runs/v1/validation

uv run python train/run_v1_matrix.py \
  --stage snr \
  --snr-reward-mode <outcome-or-outcome_plus_verified_progress>
```

5. Pass all 12 complete training manifests explicitly to the formal test evaluation planner:

```bash
uv run python train/run_v1_evaluation.py <manifest-1> <manifest-2> <...>
```

Each checkpoint is evaluated greedily in both environments, on all three test difficulties, with
five paired arms. `structured`, `naive_truncate`, `head_only`, and `oracle` must produce an exact
512-token input tensor; `off` remains unbounded. A format error is a model failure. A provider or
local generation failure is retried once; a second failure invalidates the entire evaluation run.

The older `scripts/serve_checkpoint.sh` is an exploratory OpenAI-compatible smoke helper only. It
does not produce formal v1.0 data.
