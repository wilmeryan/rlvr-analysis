SHELL := /bin/bash
PYTHON ?= python3
RLVR ?= $(PYTHON) -m rlvr_analysis.cli

# Load .env automatically if present
ifneq (,$(wildcard .env))
include .env
export
endif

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

.PHONY: help setup test test-gpu lint format nb-clean smoke-test data init-lora step0-audit \
        train killswitch lr-sweep matrix sft-replay eval autopsy plots \
        sync-up sync-down tmux-cmd

help:
	@$(RLVR) --help

setup:
	bash scripts/setup_vast.sh

test:
	$(PYTHON) -m pytest tests/test_pipeline.py -m "not gpu" -v

test-gpu:
	$(PYTHON) -m pytest tests/test_pipeline.py -m "gpu" -v

lint:
	ruff check rlvr_analysis tests
	ruff format --check rlvr_analysis tests

format:
	ruff check --fix rlvr_analysis tests
	ruff format rlvr_analysis tests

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

sync-up:
	$(RLVR) sync --mode push

sync-down:
	$(RLVR) sync --mode pull

tmux-cmd:
	$(RLVR) tmux --name "$(NAME)" --cmd "$(CMD)"
