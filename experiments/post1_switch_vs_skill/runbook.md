# Post 1 Execution Runbook — Switch vs. Skill in RLVR

> Tracked execution ledger for Post 1. Record locked decisions (template winner, Kill Switch pass/fail, chosen LRs, final W&B run links). Put live Vast.ai host IPs, SSH commands, and scratchpad notes in local gitignored `EXPERIMENTS.md`.

## Phase 0 — Local Verification (Before Renting GPU)
```bash
make test
make lint
make train EXP=killswitch_kk DRY_RUN=1
```

## Phase 1 — Vast.ai Bootstrap & 10-Min Step-0 Template Audit
```bash
cp .env.example .env   # Fill WANDB_API_KEY, HF_TOKEN, HF_BACKUP_REPO
make setup
make step0-audit
```
- **Winning MATH template:** _TBD_ (`pass@1`: ___, `pass@8`: ___, `parse_fail`: ___)
- **Winning K&K template:** _TBD_ (`1-shot n=2?`: ___, `pass@1`: ___, `pass@8`: ___, `parse_fail`: ___)
- **Manual audit (15 rollouts/task):** `___ / 30` grading bugs (must be `0/30`).

Regenerate locked parquets & Step-0 `A_0` adapters:
```bash
make data TEMPLATE=<winner>
make init-lora
```

## Phase 2 — 3-Hour Kill Switch (< $8)
```bash
make killswitch INFRA=h100_1gpu
```
- [ ] **Gate 1:** Template & verifier sanity (`parse_fail < 15%`, 0/30 grading bugs)
- [ ] **Gate 2:** `verl` Dr. GRPO invariants, `step_10` PEFT `adapter_config.json`, bitwise `A_0`, `KL(π_sampler || π_learner) < 0.02`
- [ ] **Gate 3:** `K&K` +8pp by step 50, `MATH` +4pp by step 30, `zero_var_group_frac < 65%`, `<= 75 s/step`, HF sync + SFT dry-run verified

## Phase 3 — LR Sweep & Core 2×2 × 2-Seed Matrix
```bash
make tmux-cmd NAME=lr_sweep CMD="make lr-sweep INFRA=h100_1gpu"
```
- **Locked LR (`r=32`):** _TBD_
- **Locked LR (`r=1`):** _TBD_

Update `configs/lora/r32.yaml` and `configs/lora/r1.yaml`, then launch full resumable matrix:
```bash
make tmux-cmd NAME=post1_matrix CMD="make matrix INFRA=h100_1gpu"
```

## Phase 4 — Unconditional Day-4 SFT Replay, Stress Evals, Autopsy & Figures
```bash
# 1. Windowed MLE SFT replay (4,096 unfiltered rollouts -> fresh r=1 & r=32 from step_0 A_0)
make sft-replay RUN=post1_kk_r32_s1
make sft-replay RUN=post1_math_r32_s1

# 2. Multi-k pass@1..64, official 600-puzzle test (3ppl..8ppl), perturbed K&K stress set, and 4096-token truncation check
python3 -m rlvr_analysis.cli eval --task kk --n-samples 64
python3 -m rlvr_analysis.cli eval --task kk --adapter runs/post1_kk_r32_s1/checkpoints/step_500 --n-samples 64
python3 -m rlvr_analysis.cli eval --task kk --adapter runs/post1_kk_r1_s1/checkpoints/step_500 --n-samples 64
python3 -m rlvr_analysis.cli eval --task kk --adapter runs/post1_kk_r32_s1/checkpoints/step_500 --full-test
python3 -m rlvr_analysis.cli eval --task kk --adapter runs/post1_kk_r1_s1/checkpoints/step_500 --full-test
python3 -m rlvr_analysis.cli eval --task kk --adapter runs/post1_kk_r32_s1/checkpoints/step_500 --val-file data/processed/kk_val_perturbed.parquet
python3 -m rlvr_analysis.cli eval --task kk --adapter runs/post1_kk_r1_s1/checkpoints/step_500 --val-file data/processed/kk_val_perturbed.parquet
python3 -m rlvr_analysis.cli eval --task kk --adapter runs/post1_kk_r32_s1/checkpoints/step_500 --max-tokens 4096

# 3. RL's Razor cross-task forgetting check (Online RL vs. MLE SFT Replay)
python3 -m rlvr_analysis.cli eval --task math --adapter runs/post1_kk_r32_s1/checkpoints/step_500 --full-math500
python3 -m rlvr_analysis.cli eval --task math --adapter runs/post1_kk_sft_last_window_r32_from_post1_kk_r32_s1_s1/checkpoints/final --full-math500

# 4. Zero-retraining vLLM LoRA knockouts & CPU weight-alignment diff (Post 1 -> Post 2 bridge)
python3 -m rlvr_analysis.cli eval --task kk --adapter runs/post1_kk_r32_s1/checkpoints/step_500 --lora-mask drop_attn
python3 -m rlvr_analysis.cli eval --task kk --adapter runs/post1_kk_r32_s1/checkpoints/step_500 --lora-mask drop_mlp
python3 -m rlvr_analysis.cli lora-diff --ckpt-a runs/post1_kk_r32_s1/checkpoints/step_500 --ckpt-b runs/post1_kk_sft_last_window_r32_from_post1_kk_r32_s1_s1/checkpoints/final

make autopsy
make plots
make sync-up
```
