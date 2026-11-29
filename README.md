# `rlvr-analysis` — Switch vs. Skill in RLVR

[![CI](https://github.com/wilmeryan/rlvr-analysis/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/wilmeryan/rlvr-analysis/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty)

Codebase for an ongoing **series of experiments and mechanistic interpretability analyses on GRPO / RLVR understanding**—investigating what reinforcement learning with verifiable rewards actually changes inside base language models, when low-rank updates merely surface pre-existing capabilities (*Switch*) versus build genuine multi-step reasoning (*Skill*), and how online policy-gradient updates differ from supervised replay.

## Scope & Research Focus

- **Controlled GRPO / Dr. GRPO Experiments:** Contrasting `r=1` vs. `r=32` PEFT LoRA on `Qwen3-8B-Base` (BF16, `verl` + vLLM) across high-prior `MATH` and official `Knights & Knaves` SAT deduction (`K-and-K/knights-and-knaves` `n=3..6` ID + `n=7,8` & `perturbed-knights-and-knaves` OOD).
- **RLVR Interpretability & Model Diffing:** Pairing `pass@k` coverage curves, rollout failure-mode autopsies, and windowed MLE SFT replay with per-module LoRA weight geometry telemetry, surgical adapter knockouts, and checkpoint-level trajectory analysis.

## Quickstart

```bash
# 1. Local CPU verification & remote Vast.ai watcher (no local GPU required)
uv sync --extra dev
uv run rlvr --help
uv run rlvr env
make test
make lint       # ruff check + ruff format --check + ty check
uv run rlvr train --exp killswitch_kk --dry-run
uv run rlvr watch --instance-id <id> --expected-runs 8 --auto-stop-on-done

# 2. On Vast.ai 1x/2x H100-80GB (official verl + vLLM container)
cp .env.example .env            # Fill credentials & CACHE_ROOT; inspect via `uv run rlvr env`
cp EXPERIMENTS.md.example EXPERIMENTS.md
make setup
make step0-audit                # 10-min template audit -> inspect 30 rollouts
make data TEMPLATE=<winner>
make init-lora                  # Save deterministic Step-0 A_0 adapters (excl lm_head)
make killswitch INFRA=h100_1gpu # 3-hour Kill Switch (< $8)
```

## Environment Variables (`.env`)

All environment variables are loaded and validated automatically via `pydantic-settings` ([`EnvSettings`](rlvr_analysis/config.py); see [`.env.example`](.env.example)). Inspect resolved settings (with secrets masked) via `uv run rlvr env`:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `WANDB_API_KEY` | `None` | Weights & Biases API key (live scalars + sampled eval rollout `wandb.Table`s) |
| `WANDB_ENTITY` | `None` | W&B team or username |
| `WANDB_PROJECT` | `rlvr-analysis` | W&B project name |
| `WANDB_MODE` | `online` | `online` \| `offline` \| `disabled` |
| `HF_TOKEN` | `None` | HuggingFace token (avoids Hub rate limits; required for private sync) |
| `HF_BACKUP_REPO` | `None` | Private HF dataset repo (`user/repo`) for incremental checkpoint & rollout backup |
| `HF_SYNC_ENABLED` | `1` | Auto-sync run artifacts to `HF_BACKUP_REPO` (`1`/`0` or `true`/`false`) |
| `HF_SYNC_INTERVAL_MINUTES` | `5` | Minimum interval between mid-run incremental HF Hub checkpoint syncs |
| `VAST_API_KEY` | `None` | Vast.ai API key for `rlvr watch` polling and optional sweep auto-stop |
| `VAST_INSTANCE_ID` | `CONTAINER_ID` | Vast.ai instance ID (auto-populated from `CONTAINER_ID` inside Vast containers) |
| `VAST_AUTO_STOP` | `0` | Stop Vast.ai instance (preserving disk) when `rlvr sweep` completes (`1`/`0`) |
| `STALL_TIMEOUT_MINUTES` | `25` | Kill hung `verl`/Ray process group & auto-resume if `train.log` stalls > N min |
| `MAX_AUTO_RETRIES` | `2` | Max automatic `resume_mode=auto` restarts on silent stall or transient crash |
| `CACHE_ROOT` | `None` | Base cache dir (e.g. `/workspace/.cache`); auto-derives `HF_HOME`, `TORCH_HOME`, `VLLM_CACHE_ROOT`, `WANDB_DIR`, and `RAY_TMPDIR` unless individually set |
| `CUDA_VISIBLE_DEVICES` | `None` | Optional GPU device pin (e.g. `0` or `0,1`) |
| `VLLM_WORKER_MULTIPROC_METHOD` | `spawn` | Prevents CUDA fork re-init errors inside `vLLM` + `Ray` |
| `TOKENIZERS_PARALLELISM` | `false` | Prevents Rust tokenizer fork deadlocks in Ray/DataLoader workers |
| `HYDRA_FULL_ERROR` | `1` | Emits full stack traces on Hydra errors |
| `PYTHONUNBUFFERED` | `1` | Unbuffered stdout streaming into `runs/<exp>/train.log` |
| `LOG_LEVEL` | `INFO` | Console log level (`DEBUG` \| `INFO` \| `WARNING` \| `ERROR`) |

See [experiments/post1_switch_vs_skill/prereg_spec.md](experiments/post1_switch_vs_skill/prereg_spec.md) for the locked Stage 0 Pre-Registration Spec and [AGENTS.md](AGENTS.md) for engineering invariants.
