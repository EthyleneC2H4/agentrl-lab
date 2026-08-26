<p align="right"><b>English</b> | <a href="README.zh-CN.md">简体中文</a></p>

<h1 align="center">🧪 AgentRL-Lab</h1>

<p align="center">
  <strong>A single-GPU, fully reproducible lab for multi-turn tool-calling agentic RL</strong><br>
  Pure-Python algorithm core · TRL-powered training path · five-arm same-budget ablation
</p>

<p align="center">
  <a href="#quick-start"><img alt="python" src="https://img.shields.io/badge/python-3.11%2B-blue"></a>
  <a href="#testing-philosophy-mock-first"><img alt="tests" src="https://img.shields.io/badge/tests-138%20passed-brightgreen"></a>
  <img alt="lint" src="https://img.shields.io/badge/lint-ruff-red">
  <a href="LICENSE"><img alt="license" src="https://img.shields.io/badge/license-MIT-green"></a>
  <img alt="gpu" src="https://img.shields.io/badge/hardware-single%20GPU-orange">
</p>

---

## Why

Multi-turn tool-calling agentic RL with sparse outcome rewards has two well-known pain points:

1. **Advantage homogenization** — when every rollout in a group succeeds or fails together,
   GRPO's group-relative advantages are all zero and the gradient dies;
2. **Observation bloat** — long-horizon tool outputs crowd the context window, while naive
   truncation throws away the state lines that matter.

AgentRL-Lab splits both problems into measurable, reproducible ablations on **deterministic
toy environments** — a three-stage rocket: Sokoban-mini (planning) → Countdown (long horizon)
→ the five-arm observation-compression comparison — our floor: a controlled ablation that
stands on its own even before any GPU run.
Everything runs offline: a green `pytest` needs no network, no GPU, and no API keys.

## Highlights

- **Pluggable pipeline**: `Env → Policy → rollout worker → Trajectory → analysis/training`.
  A new environment only needs the minimal `reset()/step()` protocol; a policy is just a
  callable `policy(obs) -> action` (scripted / random / LLM implementations are hot-swappable).
- **Pure algorithm reference implementation**: the library core (`src/agentrl`) has no torch
  dependency — `grpo.py` does only group-normalized advantage math. The real training path
  lives separately in `train/` (TRL `GRPOTrainer` + LoRA + vLLM colocate) and never ships in the wheel.
- **★ Same-budget five-arm ablation**: four compression arms `structured / naive_truncate /
  head_only / oracle` compared step-by-step under an **exactly equal token budget** (enforced
  by an ε-gate checker), with the uncompressed `off` arm as an exempt cost upper bound —
  compression strategy is the *only* variable.
- **Anchor-line whitelist**: eight categories of critical state lines (POS / URL / ERROR /
  TARGET / STEP / GRID / NUMBERS / ACTION_FORMAT) are never compressed — a lower-bound
  guarantee on retained structured information.
- **Zero-gradient groups as first-class citizens**: identical-reward groups get their
  advantages explicitly zeroed; variance/SNR group filtering plus the training-side TRL wiring
  (dead groups return None for a whole group — TRL's documented unscorable semantics,
  to be confirmed in the first GPU smoke test) model homogenization head-on.
- **Free-models-only discipline**: paid APIs are forbidden. Three sanctioned paths (local
  weights / NVIDIA free endpoint / user-authorized free endpoints); keys enter only via
  environment variables, and missing keys never fake a run — the library degrades to
  deterministic mocks and the CLI tells you what it did.

## Architecture

```mermaid
flowchart LR
    subgraph env["Environments envs/"]
        E1["SokobanMini"]
        E2["Countdown"]
        W["ObservationCompressionWrapper<br/>★ five arms"]
    end
    subgraph pol["Policies rollout/"]
        P["scripted / random / llm<br/>policy(obs)->action"]
    end
    subgraph out["Trajectories & analysis"]
        T["Trajectory JSONL"]
        G["budget_check ε-gate<br/>metrics anchor survival<br/>failure clustering"]
        D["diagnostics<br/>entropy / Echo Trap"]
    end
    subgraph alg["Algorithms training/ (pure Python)"]
        A1["GRPO group-relative advantages"]
        A2["SNR / variance filtering"]
    end
    subgraph trn["Training train/ (TRL, not in wheel)"]
        R["GRPOTrainer + LoRA + vLLM<br/>env_adapter bridge"]
    end
    env --> P --> T --> G & D
    T --> A1 & A2 --> R
```

```
src/agentrl/
  envs/
    base.py            Minimal Env protocol (Gymnasium-like; observations are strings)
    sokoban_mini.py    L1a: 6x6 single-box Sokoban (deterministic sparse reward)
    countdown.py       L1b: long-horizon arithmetic game (turn-level signal testbed)
    compact_env.py     L3: ★ observation-compression wrapper (SCAN_ARMS + anchor whitelist)
  rollout/
    schema.py          Trajectory JSONL models (SFT cold-start compatible)
    policy.py          Unified Policy protocol; LLMPolicy retry → fallback → abandon telemetry
    worker.py          Thin rollout loop (per-step info snapshots + llm_abandoned_flags)
  training/
    grpo.py            Group-relative advantages, pure-Python reference implementation
    rewards.py         outcome / turn-level / mixed reward conventions
    filtering.py       Variance-threshold + adaptive SNR filtering (group_keep_mask)
  analysis/
    metrics.py         Success rate / token efficiency / failure clustering
    budget_check.py    ★ Same-budget checker (a violated gate invalidates the comparison)
    scan.py            Five-arm scan engine (anchor-floor preflight + anchor survival)
    diagnostics.py     Policy entropy / Echo Trap / group-variance stability diagnostics
  llm/
    provider.py        Minimal OpenAI-compatible client (exponential backoff, injectable sleep)
train/                 Real training path: env_adapter / snr_reward / grpo_l1a / configs
notebooks/             Failure-mode clustering analysis (Phase C DoD)
scripts/               plot_curves / one-command checkpoint serving
```

## Quick Start

```bash
git clone https://github.com/EthyleneC2H4/agentrl-lab.git
cd agentrl-lab
uv sync                # install dependencies (uv-managed, uv.lock committed)

uv run pytest -q       # 138 offline deterministic tests, all green (no network)
uv run ruff check .    # lint clean
uv run agentrl demo    # one screen: compression ablation → GRPO diagnostics → SNR filter → stability report
```

### Five-arm scan

```bash
uv run agentrl scan --env sokoban    # scripted/random policies validate the full path offline
# Artifacts land in <out>/<env>/ (default runs/scan/sokoban/):
# per-arm trajectory JSONL + report.json (main table + budget-gate report)
```

The scan ships with two guards: a **preflight anchor-floor probe** (rejects budgets below the
anchor-token lower bound before you waste a run) and the post-run **budget gate** (the four
bounded arms must match token-for-token at every step, or the whole comparison is void).

### Real-LLM smoke test (free endpoints, optional)

```bash
export AGENTRL_LLM_API_KEY=...          # falls back to NVIDIA_API_KEY / OPENAI_API_KEY
uv run agentrl smoke-llm                # one real LLM rollout
uv run agentrl demo --policy llm        # demo stage 3 switches to the real model
uv run agentrl scan --env countdown --policy llm   # real-model five-arm preview
```

Defaults to NVIDIA's hosted free endpoint; any OpenAI-compatible free service works too:

```bash
export AGENTRL_LLM_BASE_URL=https://opencode.ai/zen/v1
export AGENTRL_LLM_MODEL=laguna-s-2.1-free
# ↑ best format compliance among the free tiers we measured;
#   free pools fluctuate — probe with smoke-llm before committing to a full scan
```

> Keys are read from environment variables only and never committed. Without a key,
> `demo --policy llm` falls back to the offline policy with a hint, while `smoke-llm` and
> `scan --policy llm` print a hint and exit non-zero rather than fake a run.
> This project **forbids all paid APIs** — that is a hard constraint, not a suggestion.

## Training path (GPU required)

```bash
# Smoke first: ≤100 steps to verify gradient flow
uv run python train/grpo_l1a.py --config train/configs/sokoban_grpo.yaml --smoke
# Phase C: three-reward-config serial ablation (reuses the same GPU hours)
uv run python train/run_phase_c_ablation.py --base train/configs/countdown_grpo.yaml
```

- Trainer: TRL `GRPOTrainer` + LoRA (r=16) + bf16; vLLM colocate optional (colocate
  parameters get aligned during the first GPU smoke hour — ROADMAP P0-1);
- Models: Qwen2.5-0.5B/1.5B (Apache-2.0), pre-downloaded via the hf-mirror, loaded fully offline;
- SNR filtering plugs in as a single composed reward function (outcome + format score; dead
  groups return None for the whole group — TRL's documented unscorable semantics, verified at
  GPU smoke time), toggled by `snr_filter: off|variance|snr` —
  see [`train/README.md`](train/README.md) for the design rationale;
- Checkpoint → evaluation in one command: `bash scripts/serve_checkpoint.sh <ckpt_dir>`.

Status: **CPU-side development is complete**; Phases B–E await GPU execution.
The execution order and runbook live in [`ROADMAP.md`](ROADMAP.md).

## Testing philosophy (mock-first)

Every external dependency (models / endpoints / network) has a deterministic test double:

- LLM tests inject fake responses via `httpx.MockTransport` — **the network is never touched**;
- Provider backoff sleeps are injectable and asserted step-by-step (retry sequences pinned,
  the whole suite finishes in seconds);
- Definition of done: `uv run pytest -q` green + `uv run agentrl demo` EXIT=0, both offline.

Three signature invariants (read the matching tests before changing code): exact-equal token
budgets, zero-gradient groups as first-class citizens, anchor lines never compressed.

## Documentation map

| Document | Contents |
|---|---|
| [`ROADMAP.md`](ROADMAP.md) | Single source of truth: phases, GPU-day runbook, defect ledger |
| [`AGENTS.md`](AGENTS.md) | Engineering conventions & collaboration details |
| [`train/README.md`](train/README.md) | Training-path guide & SNR-filter wiring design |
| [`docs/REPORT.md`](docs/REPORT.md) | Results-report skeleton (numbers backfilled after GPU runs) |
| [`notebooks/failure_cases.ipynb`](notebooks/failure_cases.ipynb) | Failure-mode clustering analysis |

## License

[MIT](LICENSE)
