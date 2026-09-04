# AgentRL-Lab v1.0 experiment report

Status: **GPU_PENDING — this is a protocol-complete template, not a results report.**

The `v1.0` tag must not be created while any `GPU_PENDING` marker remains. Every number inserted
here must be traceable to an explicitly listed complete run manifest and raw artifact.

## Research questions

1. Does structured state compression improve task success over same-budget naive/head truncation?
2. Does solver-verified progress improve Countdown training over sparse outcome reward?
3. Does SNR group filtering improve optimization stability under a fixed four-group batch?

No positive direction is required for release. Zero and negative effects are valid outcomes.

## Protocol

- Model: `Qwen/Qwen2.5-0.5B-Instruct`, revision
  `c89bee90d9f811437d9735454613c35b4a3c4dc8`; exact tokenizer hash is recorded per run.
- Training: TRL 1.10.0 GRPO, LoRA r=16, learning rate 1e-4, 1,500 optimizer steps,
  `generation_batch_size=32`, `num_generations=8`, `use_vllm=false`, seeds 0/1/2. Total
  multi-turn completion budgets are 4,096 tokens for Sokoban and 1,024 for Countdown.
- Tasks: versioned `data/tasks/v1` manifests. Each environment/difficulty contains 1,000 train,
  100 validation, and 100 held-out test tasks. Exact solvers verify all optimal depths and split
  isolation in `verification.json`.
- Reward: `outcome`, or `outcome_plus_verified_progress` with progress capped at 0.2.
- Evaluation: local checkpoint, greedy structured tool calling, complete raw history in each
  trajectory, one infrastructure retry, and deterministic paired arm rotation.
- Budget: bounded arms normalize raw tool envelopes to an action ledger plus latest state, then
  count the resulting full chat template and tools. They use a strict 512-token tensor; semantic
  non-padding tokens are reported separately. `off` is a cost reference and `oracle` an upper
  bound.
- Statistics: success rate with 95% hierarchical bootstrap CI. Structured-minus-naive and
  structured-minus-head paired differences use Holm family-wise correction.

TRL agent-environment behavior follows the official
[`GRPOTrainer` documentation](https://huggingface.co/docs/trl/v1.10.0/en/grpo_trainer).

## Training integrity gates

| Gate | Evidence | Result |
|---|---|---|
| 20-step smoke completed | smoke run manifest | GPU_PENDING |
| Four groups per filtering batch | incremental metrics JSONL | GPU_PENDING |
| Non-zero reward variance and advantage | incremental metrics CSV | GPU_PENDING |
| Finite loss | metrics CSV | GPU_PENDING |
| Checkpoint save and manifest-bound resume | run manifest | GPU_PENDING |
| All formal conditions have seeds 0/1/2 | release summary | GPU_PENDING |

## Results

### Training curves

GPU_PENDING. Insert `docs/grpo-curves.png` generated from explicit training manifests with
`scripts/plot_curves.py`.

### Success rate

| Condition | Environment | Difficulty | Arm | Success rate | 95% CI |
|---|---|---|---|---:|---:|
| GPU_PENDING | GPU_PENDING | GPU_PENDING | GPU_PENDING | GPU_PENDING | GPU_PENDING |

### Paired structured-compression effects

| Condition | Environment | Difficulty | Comparison | Delta | 95% CI | Holm p |
|---|---|---|---|---:|---:|---:|
| GPU_PENDING | GPU_PENDING | GPU_PENDING | structured − naive | GPU_PENDING | GPU_PENDING | GPU_PENDING |
| GPU_PENDING | GPU_PENDING | GPU_PENDING | structured − head | GPU_PENDING | GPU_PENDING | GPU_PENDING |

### Cost and stability

| Condition/arm | Steps | Semantic prompt tokens | Compression | State-fact survival | Zero advantage | Echo Trap |
|---|---:|---:|---:|---:|---:|---:|
| GPU_PENDING | GPU_PENDING | GPU_PENDING | GPU_PENDING | GPU_PENDING | GPU_PENDING | GPU_PENDING |

`oracle` must be labeled “upper bound only”; `off` must be labeled “unbounded cost reference only”.

## Failures and exclusions

GPU_PENDING. List every invalid/interrupted/failed run manifest, error, retry outcome, and whether
it was rerun. Never silently exclude a completed seed or replace a test result after looking at it.

## Limitations

- The environments are deterministic toys; results establish mechanism behavior, not broad
  external validity or state-of-the-art performance.
- Qwen2.5-0.5B may have limited tool-call competence; format failures remain model failures.
- Solver-verified progress is environment-specific and is not a general process reward model.
- SNR filtering relies on TRL unscorable-row behavior; the 20-step GPU smoke must verify the
  end-to-end loss contribution before formal runs.
- The `oracle` arm uses state truth unavailable to a deployable agent and is only an upper bound.

## Reproducibility manifest index

GPU_PENDING. Add exact training manifests, evaluation manifests, corpus checksums, aggregate
summary, raw JSONL/CSV, plots, dependency lock hash, git SHA, GPU/CUDA/PyTorch versions, and all
failed-run manifests.

## AI-use disclosure

AI coding assistants were used for repository audit, implementation, tests, and documentation.
Experiment execution, raw metrics, statistical aggregation, and all numerical claims must remain
machine-verifiable from committed or released artifacts. No AI-generated numerical value may be
reported without its source manifest and raw data.
