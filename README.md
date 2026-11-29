# `rlvr-analysis` — Switch vs. Skill in RLVR

[![CI](https://github.com/wilmeryan/rlvr-analysis/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/wilmeryan/rlvr-analysis/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty)

Reproducible RLVR research codebase for the 3-post **Switch vs. Skill in RLVR** series:
1. **Post 1 (Capacity & Rollouts):** Unbiased Dr. GRPO (`r=1` vs. `r=32` LoRA) on high-prior `MATH` vs. low-prior `Knights & Knaves` (`Qwen3-8B-Base`, BF16, `verl` + vLLM).
2. **Post 2 (White-Box Causal Model Diffing):** Zero new RL — `cos(a_final, a_0)` rotation, token-level KL vs. entropy, `Δlogit[EOS]=0`, layer-band toggling, static steering vectors, and Online Dr. GRPO vs. MLE SFT replay.
3. **Post 3 (Trajectory Geometry & Early Extrapolation):** Step-0→500 phase transitions, `GRPO-Easy` vs. `GRPO-Hard` denoised cross-seed Gram matrices (shared `A_0`), and discovery bend vs. weight-space barrier.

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
