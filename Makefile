SHELL := /bin/bash
UV ?= uv
HAS_UV := $(shell command -v $(UV) 2>/dev/null)
# Prefer container python3 when a GPU runtime (verl/vllm) is already installed in it
# (e.g., Vast.ai Docker images where `uv` may also be on PATH) so we don't spawn an empty .venv.
HAS_GPU_RUNTIME := $(shell python3 -c "import importlib.util as u; raise SystemExit(0 if (u.find_spec('verl') or u.find_spec('vllm')) else 1)" 2>/dev/null && echo 1)
USE_UV ?= $(if $(and $(HAS_UV),$(if $(HAS_GPU_RUNTIME),,1)),1,0)
PYTHON ?= $(if $(filter 1 true TRUE,$(USE_UV)),$(UV) run python,python3)
RUFF ?= $(if $(filter 1 true TRUE,$(USE_UV)),$(UV) run ruff,ruff)
TY ?= $(if $(filter 1 true TRUE,$(USE_UV)),$(UV) run ty,ty)
RLVR ?= $(PYTHON) -m rlvr_analysis.cli

# `.env` is loaded & validated directly by `rlvr_analysis.config.EnvSettings` (pydantic-settings),
# never via Make `include .env` + `export` (which would export blank optional keys like
# `CUDA_VISIBLE_DEVICES=""` or `HF_HOME=""` and override the shell environment).

INFRA ?= h100_1gpu
TEMPLATE ?= qwen_math
EXP ?= post1_kk_r32
SEED ?= 1
DRY_RUN ?= 0
OVERRIDES ?=
RUN ?= post1_kk_r32_s1
CKPT ?=
TASK ?= kk
SWEEP ?= experiments/post1_switch_vs_skill/sweep.yaml
NAME ?= rlvr_job
CMD ?=

.PHONY: help sync setup test test-gpu test-train-cpu lint typecheck format nb-clean smoke-test data init-lora \
        step0-audit train killswitch lr-sweep matrix sft-replay eval autopsy plots \
        svd-tracks svd-bridge svd-plots sync-up sync-down tmux-cmd

help:
	@$(RLVR) --help

sync:
	$(UV) sync --extra dev

setup:
	bash scripts/setup_vast.sh

test:
	$(PYTHON) -m pytest -m "not gpu" -v

test-gpu:
	$(PYTHON) -m pytest -m "gpu" -v

# End-to-end init-lora + sft-replay on a tiny offline model, in a throwaway CPU-only torch env
test-train-cpu:
	$(UV) run --index https://download.pytorch.org/whl/cpu \
		--with torch --with transformers --with peft --with safetensors --with tokenizers \
		python -m pytest tests/test_train_cpu.py -v

lint:
	$(RUFF) check rlvr_analysis tests
	$(RUFF) format --check rlvr_analysis tests
	$(TY) check

typecheck:
	$(TY) check

format:
	$(RUFF) check --fix rlvr_analysis tests
	$(RUFF) format rlvr_analysis tests

nb-clean:
	$(RLVR) nb-clean

smoke-test:
	$(RLVR) smoke-test --infra $(if $(filter h100_1gpu,$(INFRA)),gpu_24gb,$(INFRA)) $(if $(filter 1 true TRUE,$(DRY_RUN)),--dry-run,) $(OVERRIDES)

data:
	$(RLVR) data --task all --template $(TEMPLATE)

init-lora:
	$(RLVR) init-lora --rank all

step0-audit:
	$(RLVR) step0-audit $(OVERRIDES)

train:
	$(RLVR) train --exp $(EXP) --seed $(SEED) --infra $(INFRA) $(if $(filter 1 true TRUE,$(DRY_RUN)),--dry-run,) $(OVERRIDES)

killswitch:
	$(RLVR) sweep --file $(SWEEP) --phase killswitch --infra $(INFRA) $(if $(filter 1 true TRUE,$(DRY_RUN)),--dry-run,)

lr-sweep:
	$(RLVR) sweep --file $(SWEEP) --phase lr_sweep --infra $(INFRA) $(if $(filter 1 true TRUE,$(DRY_RUN)),--dry-run,)

matrix:
	$(RLVR) sweep --file $(SWEEP) --phase matrix --infra $(INFRA) $(if $(filter 1 true TRUE,$(DRY_RUN)),--dry-run,)

sft-replay:
	$(RLVR) sft-replay --source-run $(RUN) --rank all $(OVERRIDES)

eval:
	$(RLVR) eval --task $(TASK) $(if $(CKPT),--adapter $(CKPT),) $(OVERRIDES)

autopsy:
	$(RLVR) autopsy --task $(TASK) $(OVERRIDES)

plots:
	$(RLVR) plots $(OVERRIDES)

svd-tracks:
	$(RLVR) svd-tracks --run $(RUN) $(OVERRIDES)

svd-bridge:
	$(RLVR) eval-svd-bridge --task $(TASK) --adapter $(CKPT) $(OVERRIDES)

svd-plots:
	$(RLVR) svd-plots --run $(RUN) $(OVERRIDES)

sync-up:
	$(RLVR) sync --mode push

sync-down:
	$(RLVR) sync --mode pull

tmux-cmd:
	$(RLVR) tmux --name "$(NAME)" --cmd "$(CMD)"
