# `rlvr-analysis` — Switch vs. Skill in RLVR

Reproducible RLVR research codebase for the 3-post **Switch vs. Skill in RLVR** series:
1. **Post 1 (Capacity & Rollouts):** Unbiased Dr. GRPO (`r=1` vs. `r=32` LoRA) on high-prior `MATH` vs. low-prior `Knights & Knaves` (`Qwen3-8B-Base`, BF16, `verl` + vLLM).
2. **Post 2 (White-Box Causal Model Diffing):** Zero new RL — `cos(a_final, a_0)` rotation, token-level KL vs. entropy, `Δlogit[EOS]=0`, layer-band toggling, static steering vectors, and Online Dr. GRPO vs. MLE SFT replay.
3. **Post 3 (Trajectory Geometry & Early Extrapolation):** Step-0→500 phase transitions, `GRPO-Easy` vs. `GRPO-Hard` denoised cross-seed Gram matrices (shared `A_0`), and discovery bend vs. weight-space barrier.

## Quickstart

```bash
# 1. Local CPU verification (no GPU required)
pip install -e ".[dev]"
rlvr --help
make test
make lint
rlvr train --exp killswitch_kk --dry-run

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
