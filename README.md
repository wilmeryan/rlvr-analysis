# `rlvr-analysis`

[![CI](https://github.com/wilmeryan/rlvr-analysis/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/wilmeryan/rlvr-analysis/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty)
[![Weights & Biases](https://img.shields.io/badge/Weights_%26_Biases-Experiments-FFBE00?logo=weightsandbiases&logoColor=black)](https://forge.coreweave.com/wandb/wilmer/rlvr-analysis/workspace?nw=nwuserwilmer)

An experimental research harness for studying **RLVR (Reinforcement Learning with Verifiable Rewards)**, **continual learning**, **LLM post-training**, and **LoRA dynamics** using rented **Vast.ai** GPUs.

The repo is built to run controlled, reproducible LoRA post-training experiments on base language models and capture checkpoints, rollouts, and weight telemetry along the way—so behavioral evaluation and white-box interpretability analyses can be run offline against saved artifacts. Live experiment runs are tracked on [Weights & Biases](https://forge.coreweave.com/wandb/wilmer/rlvr-analysis/workspace?nw=nwuserwilmer).

## Write-Ups

- **[When LoRA's Random Init and Average Input Show Up in Continual Learning](https://wilmeryan.com/blog/lora-init-continual-learning)** ([code & scripts](studies/lora-init-continual-learning/)) — Subtracting random $A_0$ from Base Labs' 20 sequential Talkie-13B adapters reveals 12x to 26x chance overlap in $\Delta A$, shows the average input $\bar{x}$ carries twice the output energy of $B A_0$ and recovers 29.9% of lost log-prob on its own (86.2% with 64 old-fact input directions), and tests training-time projection across Qwen3-4B, Llama-3.1-8B, and the 15-task O-LoRA benchmark.

| Full $A$ vs. $\Delta A$ Subspace Overlap (Talkie-13B) | Qwen3-4B 5-Seed Retention Across Baselines |
| :---: | :---: |
| ![Full A vs ΔA Subspace Overlap](docs/figures/fig1_a0_dilution_heatmap.png) | ![Qwen3-4B Retention Baselines](docs/figures/fig3_qwen3_retention_4090.png) |

- **[How LoRA's Random Init Shapes Learning and Collapse in GRPO](https://wilmeryan.com/blog/lora-init-grpo)** ([code & scripts](studies/lora-init-grpo/)) — Splitting trained LoRA adapters into $BA_0 + B\Delta A$ on `Qwen/Qwen3-8B-Base` shows how random $A_0$ hides what GRPO learns, how a near-constant mean-input ($\bar{x}$) offset carries both reasoning and late collapse, and how Step-0 gradient initialization with a smaller step on $B$ holds through 500 steps.

| $BA_0$ vs. $B\Delta A$ Test-Time Surgery | $\Delta A$ vs. Full-FT Alignment | 500-Step PG-LoRA vs. Matched Kaiming |
| :---: | :---: | :---: |
| ![BA0 vs BΔA Surgery](docs/figures/fig1_surgery.png) | ![ΔA vs Full-FT Alignment](docs/figures/fig2_fullft_alignment.png) | ![500-Step PG-LoRA vs Matched Kaiming](docs/figures/fig7_long_horizon_500.png) |

## What It's For

- **RLVR & Post-Training Experiments:** Running modular, reproducible on-policy RL (GRPO-family) and supervised post-training baselines on base models with deterministic binary verifiers and locked configs.
- **LoRA Dynamics & Interpretability:** Saving deterministic Step-0 adapters, milestone checkpoints, and rollouts to inspect how low-rank updates evolve over training—pairing batched `vLLM` evaluations (`pass@k`, failure-mode tagging) and rollout diffing with offline LoRA weight and trajectory analyses without re-running RL.
- **Vast.ai Cloud GPU Workflow:** Driving the full lifecycle on ephemeral Vast.ai GPUs from a local laptop—searching offers, provisioning containers, bootstrapping environments, running detached `tmux` sweeps with stall detection & auto-resume, watching progress remotely, and auto-stopping idle instances.
- **Zero-Loss Artifact Capture:** Streaming live metrics and sampled rollout tables to Weights & Biases while incrementally backing up checkpoints and compressed rollouts to a private Hugging Face Hub repo so nothing is lost when instances are stopped.

## How the Stack Chains Together

```mermaid
flowchart LR
    subgraph Local["Local Machine (CPU)"]
        CLI["Typer CLI (rlvr) + Hydra/OmegaConf"]
        Env["Pydantic EnvSettings (.env)"]
        Ops["Vast.ai API + SSH + Watcher"]
        CLI --> Env --> Ops
    end

    subgraph Vast["Vast.ai GPU Container (verl + vLLM)"]
        Data["HF Datasets + PyArrow Parquet + Verifiers"]
        Init["PEFT Step-0 LoRA Init"]
        Train["verl + Ray + vLLM + PyTorch (RLVR / SFT)"]
        Data --> Train
        Init --> Train
    end

    subgraph Storage["Tracking & Artifact Backup"]
        WB["Weights & Biases (Scalars + Rollout Tables)"]
        HF["Hugging Face Hub (Checkpoints + Rollouts)"]
    end

    subgraph Analysis["Offline Eval & Interpretability"]
        Eval["vLLM Batched Eval (pass@k + Failure Modes)"]
        Interp["Rollout Diffs + LoRA Weight & Trajectory Analysis"]
        Plots["NumPy + Pandas + Matplotlib"]
        Eval --> Interp --> Plots
    end

    Ops -- "provision / bootstrap / tmux" --> Vast
    Train -- "live telemetry" --> WB
    Train -- "incremental sync" --> HF
    HF -- "pull artifacts" --> Analysis
    Vast -- "saved checkpoints & rollouts" --> Analysis
```

### Tech Stack

| Layer | Technologies | Role |
| :--- | :--- | :--- |
| **CLI & Config** | `Typer`, `Hydra`, `OmegaConf`, `Pydantic`, `pydantic-settings` | Single `rlvr` CLI, composable YAML experiment configs, strict on-disk schemas, and validated `.env` loading |
| **Cloud GPU Ops** | `Vast.ai` REST API, `SSH`, `tmux`, official `verl` + `vLLM` Docker images | Offer search, instance launch, remote bootstrap, detached sweeps, stall-watchdog auto-resume, and auto-stop |
| **Data & Verifiers** | `Hugging Face datasets`, `PyArrow`, `math-verify`, `SymPy` | Deterministic Parquet dataset builders and programmatic `0/1` outcome verifiers |
| **Post-Training** | `verl`, `Ray`, `vLLM`, `PyTorch`, `transformers`, `PEFT` | Distributed on-policy RLVR rollouts & updates plus supervised replay on BF16 LoRA adapters |
| **Tracking & Sync** | `Weights & Biases`, `huggingface-hub` | Live metrics, sampled rollout tables, and incremental mid-run checkpoint/rollout backup |
| **Eval & Interpretability** | `vLLM`, `safetensors`, `NumPy`, `Pandas`, `Matplotlib` | Batched checkpoint evaluation, rollout autopsies, LoRA weight diffing, and trajectory analysis |
| **Dev & CI** | `uv`, `pytest`, `ruff`, `ty`, GitHub Actions | Fast CPU unit & tiny-model training tests (no local GPU needed), linting, formatting, and type checking |

## Repository Layout

```text
configs/          # Hydra config groups (model/, algo/, task/, lora/, infra/, logging/, exp/)
rlvr_analysis/
  cli.py          # Unified `rlvr` Typer CLI (train, sweep, eval, autopsy, vast, watch, sync, ...)
  ops.py          # Vast.ai lifecycle automation, SSH runners, and remote stall/cost watcher
  config.py       # Pydantic EnvSettings, workspace path layout, and HF Hub sync
  schemas.py      # Pydantic contracts for datasets, rollouts, telemetry, and eval summaries
  data/           # Parquet builders, prompt templates, and deterministic verifiers
  train/          # Step-0 LoRA init, Hydra-to-verl launcher, telemetry, and SFT replay
  eval/           # Batched vLLM evaluation, pass@k sampling, and failure-mode tagging
  autopsy/        # Offline rollout diffing and LoRA checkpoint trajectory analysis
  plots/          # Figure generation scripts
scripts/          # Vast.ai bootstrap (`setup_vast.sh`) and thin shell wrappers
studies/          # Self-contained scripts, datasets, and result JSONs for published write-ups
  lora-init-grpo/                # Surgery, x_bar bias, PG-LoRA flip, and figure scripts (Post 1)
  lora-init-continual-learning/  # Talkie-13B audit, Qwen3-4B / 15-task runs, and figures (Post 2)
tests/            # CPU test suite (config invariants, verifiers, IO, Vast ops, tiny-model train)
```

## Quickstart

### 1. Local Setup (CPU-only — dev, dry-runs & Vast.ai control)

No local GPU is required to run tests, validate configs, inspect resolved `verl` commands, or manage Vast.ai instances:

```bash
uv sync --extra dev
uv run rlvr --help
uv run rlvr env                         # Inspect resolved .env settings (secrets masked)

make test                               # Fast CPU test suite
make test-train-cpu                     # End-to-end LoRA init + SFT replay on a tiny CPU model
make lint                               # ruff check + ruff format --check + ty check

# Preview an exact resolved verl launch command without touching a GPU
uv run rlvr train --dry-run

# Provision, run, and monitor a Vast.ai GPU instance from your machine
uv run rlvr vast --help
uv run rlvr watch --instance-id <id> --auto-stop-on-done
```

### 2. Remote GPU Workflow (Vast.ai `verl` + `vLLM` container)

```bash
cp .env.example .env                    # Fill credentials & CACHE_ROOT; verify via `uv run rlvr env`

make setup                              # Verify GPU/disk, install package, auth W&B + HF Hub
make data                               # Build deterministic Parquet datasets
make init-lora                          # Initialize & archive deterministic Step-0 LoRA adapters
make train                              # Launch a single run (or use `uv run rlvr sweep` for multi-run manifests)

# Offline evaluation & interpretability on saved checkpoints/rollouts
make eval CKPT=<path-to-adapter>
make autopsy
make plots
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
| `VAST_API_KEY` | `None` | Vast.ai API key for `rlvr vast`, `rlvr watch` polling, and optional sweep auto-stop |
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

See [AGENTS.md](AGENTS.md) for engineering invariants and development guidelines.
