# AGENTS.md — Engineering Invariants for `rlvr-analysis`

This repository houses the reusable RLVR training, evaluation, rollout-autopsy, and causal model-diffing pipeline for the **Switch vs. Skill in RLVR** blog series (Posts 1–3).

> **Local scratchpad & live ops state:** Read `EXPERIMENTS.md` in the repo root (gitignored; see `EXPERIMENTS.md.example`) for active Vast.ai host info, current W&B / HF run links, live spend tracking, and scratch hypotheses. Never commit `EXPERIMENTS.md` or `.env`.

---

## Core Scientific & Implementation Invariants (DO NOT VIOLATE)

1. **Unbiased Dr. GRPO Only (`configs/algo/dr_grpo.yaml`):**
   - `algorithm.adv_estimator=grpo`
   - `algorithm.norm_adv_by_std_in_grpo=False` (`adv = r_i - mean(R)`, never divide by group std)
   - `actor_rollout_ref.actor.loss_agg_mode="seq-mean-token-sum-norm"`
   - `actor_rollout_ref.actor.loss_scale_factor=2048` (MUST stay hardcoded to `MAX_TOKENS`, never dynamic batch max length)
   - `actor_rollout_ref.actor.use_kl_loss=False` (`beta = 0.0`)
   - Pure binary `0/1` outcome rewards (never add format bonus rewards)
   - Strictly on-policy (`ppo_epochs=1`, 1 update per rollout batch)
   - Always log scalar `KL(π_sampler || π_learner)` (`actor_rollout_ref.rollout.calculate_log_probs=True`)

2. **LoRA & White-Box Diffing Contract (`configs/lora/*.yaml`, `rlvr_analysis/train/init_lora.py`):**
   - Model: `Qwen/Qwen3-8B-Base` in BF16 (never QLoRA/4-bit, never `<think>`-RL'd `Qwen3-8B`, never hybrid DeltaNet).
   - `target_modules`: `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]` — **explicitly exclude `lm_head`** so `W_U` remains frozen for Post 2 logit-lens readouts.
   - `lora_alpha=32` fixed across ranks (`r=1` and `r=32`), `B_0=0`.
   - Always initialize Step-0 `A_0` offline (`make init-lora`) and pass via `actor_rollout_ref.model.lora_adapter_path`. Copy `step_0` `A_0` into every run directory before step 1.
   - Keep `actor_rollout_ref.model.lora.merge=False` in `verl` (avoids `adapter_config.json` reset bugs and speeds up vLLM LoRA sync).
   - Seed 1 and Seed 2 share the **exact same Step-0 `A_0`** (only data/rollout seed changes) for Post 3 cross-seed Gram matrices.

3. **Artifact Contract (Posts 2 & 3 Zero-Rerun Guarantee):**
   - Every run writes under `runs/<exp_name>/` (`config_resolved.yaml`, `git_commit.txt`, `wandb_id.txt`, `checkpoints/step_{k}/`, `rollouts_train/step_XXXX.jsonl.gz`, `rollouts_eval/step_XXXX.jsonl`, `metrics.jsonl`).
   - Do **not** dump raw per-token training logprobs into `rollouts_train/*.jsonl.gz` (only scalar `kl_sampler_learner` per step).
   - Strip optimizer state from non-latest milestone checkpoints; keep optimizer only in overwritten `latest/` for Vast.ai resume.

4. **Freeze List Discipline:**
   - Before adding new baselines, losses, datasets, or interpretability scripts, check `experiments/post1/prereg_spec.md` (local-only, gitignored) Section 7 (Freeze List). Do not introduce scope creep into Post 1.

---

## Repo Layout & Workflow

- `configs/` — Hydra config groups (`model/`, `algo/`, `task/`, `lora/`, `infra/`, `logging/`, `exp/`). Hydra `run.dir` is routed to `runs/${exp_name}/hydra` (never root `outputs/`).
- `experiments/<post>/` — Declarative sweeps (`sweep.yaml`) and exploratory `notebooks/` (strip outputs via `make nb-clean` before committing); per-post `prereg_spec.md` and `runbook.md` are kept local-only (gitignored).
- `rlvr_analysis/` — Installable Python package (`cli.py` Typer entrypoint `rlvr`, plus `data/`, `train/`, `eval/`, `autopsy/`, `plots/`).
  - `constants.py` — all enums and literal constants (file names, tokens, env var names, defaults). Add a named constant or enum member here instead of repeating a string literal.
  - `schemas.py` — Pydantic models for every record we write or exchange (dataset rows, `lora_stats.jsonl` / `metrics.jsonl` rows, eval summaries). Field names and order are the on-disk artifact contract; use `BaseModel`, not `dataclass` or ad-hoc dicts.
  - `config.py` — path layout models (`RunPaths`, `WorkspacePaths`, `AdapterPaths`), `EnvSettings`, logging, HF sync.
  - `io_utils.py` — shared JSON / JSONL(.gz) readers and writers and rollout-file discovery.
- `scripts/` — Vast.ai bootstrap (`setup_vast.sh`) and thin shell wrappers (`run_sweep.sh`, `run_in_tmux.sh`, `sync_hf.sh`) delegating to the Typer CLI (`rlvr`).
- `tests/` — CPU suite; must pass (`make test && make lint`) before any commit or GPU launch. `test_pipeline.py` (end-to-end pipeline), `test_templates.py` (locked prompt text, train/eval parity), `test_datasets.py` (build/load, leakage, schema), `test_verifiers.py` (binary reward), `test_invariants.py` (Dr. GRPO / LoRA config guards), `test_rollout_io.py` (rollout dumps, SFT label masking), `test_train_cpu.py` (real `init_lora` + `run_sft_replay` on a tiny offline model; skipped without torch, run via `make test-train-cpu`). Changing locked prompt wording requires updating the digests in `test_templates.py` in the same commit.

## Standard Verification Commands

```bash
make sync                                  # uv sync --extra dev
make test                                  # Fast CPU tests (verifiers, SAT, Hydra, verl dry-run)
make test-train-cpu                        # init-lora + sft-replay end-to-end on a tiny model (CPU torch)
make lint                                  # ruff check + ruff format --check + ty check
make train EXP=killswitch_kk DRY_RUN=1     # Inspect exact resolved verl command
make nb-clean                              # Strip outputs from notebooks before git commit
```
