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
# 1. Local CPU verification (no GPU required)
uv sync --extra dev
uv run rlvr --help
make test
make lint       # ruff check + ruff format --check + ty check
uv run rlvr train --exp killswitch_kk --dry-run

# 2. On Vast.ai 1x/2x H100-80GB (official verl + vLLM container)
cp .env.example .env            # Add WANDB_API_KEY, HF_TOKEN, HF_BACKUP_REPO
cp EXPERIMENTS.md.example EXPERIMENTS.md
make setup
make step0-audit                # 10-min template audit -> inspect 30 rollouts
make data TEMPLATE=<winner>
make init-lora                  # Save deterministic Step-0 A_0 adapters (excl lm_head)
make killswitch INFRA=h100_1gpu # 3-hour Kill Switch (< $8)
```

See [experiments/post1_switch_vs_skill/prereg_spec.md](experiments/post1_switch_vs_skill/prereg_spec.md) for the locked Stage 0 Pre-Registration Spec and [AGENTS.md](AGENTS.md) for engineering invariants.
