# Stage 0 Pre-Registration Spec — Post 1: Switch vs. Skill in RLVR

**Series:** Switch vs. Skill in RLVR (Post 1 of 3 — Capacity & Rollouts)  
**Status:** Locked before GPU spend  
**Repo:** `rlvr-analysis` (Hydra + `Makefile` + `verl`, built once and reused across Posts 1–3 with zero RL re-runs)

---

## 1. The Hook (1 Sentence)
Does rank-1 LoRA match rank-32 on high-prior mathematical reasoning (`MATH`, a behavioral *Switch* inside base `pass@16`) while hitting a capacity or search ceiling on low-prior, multi-step logical deduction (`Knights & Knaves`, a genuine *Skill* extending past base `pass@16` and out-of-distribution to `n=7`)?

## 2. Locked Model, Stack & Hard Compute Cap
- **Model:** `Qwen/Qwen3-8B-Base` (BF16, clean GQA+SwiGLU Transformer; no `<think>` RL prior, no QLoRA, no hybrid DeltaNet).
- **Compute & Stack:** Vast.ai `1× H100-80GB` (optionally `2× H100-80GB` via `infra=h100_2gpu` for ~2× wall-clock speed at equal GPU-hr cost) running pinned official `verl` + vLLM container; **W&B** live logging (grouped by `exp_group`, persistent `wandb_run_id` for Vast.ai auto-resume) + **private HF Hub repo** auto-backup after every checkpoint.
- **Hard Compute Cap:** **\$150** for Post 1 (~65–80 Vast.ai H100-hrs); **\$450** total across Posts 1–3 (\$550 reserve under \$1,000 ceiling for Paper Upgrade Gate).

## 3. Experimental Matrix & Locked Hyperparameters
- **Core 2×2 × 2 Seeds (8 RL runs):** `{MATH, K&K}` × `{LoRA r=1, LoRA r=32}`
  - **Shared `A_0` across seeds:** Seed 1 and Seed 2 load the *exact same* offline-initialized Step-0 `A_0` adapter (`actor_rollout_ref.model.lora_adapter_path`), varying only data/rollout seed (directly enables Post 3's denoised cross-seed Gram matrices).
  - **LoRA Config:** `target_modules=[q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]` (**explicitly exclude `lm_head`** so `W_U` stays frozen for Post 2 logit lens), `lora_alpha=32` fixed across ranks, `B_0=0`, `lora_dropout=0.0`, `actor_rollout_ref.model.lora.merge=False`, AdamW (`β1=0.9, β2=0.95, wd=0.0, grad_clip=1.0`), 10-step linear warmup + constant LR.
- **Datasets & Splits:**
  - **`MATH` (Switch-heavy):** Train on Hendrycks `MATH` (`7,500` prompts, `L1–5`), **200 steps** (`save_freq=10`). Eval every 25 steps on fixed stratified 200-prompt `MATH-500` (`50 L1–2`, `75 L3–4`, `75 L5`); full `MATH-500` + `pass@1..64` at step 0 and final.
  - **`Knights & Knaves` (Skill-heavy):** Official Xie et al. (`arXiv:2410.23123`) benchmark (`K-and-K/knights-and-knaves`, used by *Logic-RL* & *ProRL*). Train on all **4,000 official puzzles** (`1,000` each for `3ppl..6ppl`; `500` steps × `32` prompts/step = 4 epochs), **500 steps** (`save_freq=10`). Eval every 25 steps on fixed stratified 200-prompt official test subset (`50 3ppl`, `50 4ppl`, `50 5ppl/6ppl` [25 each], `50 OOD 7ppl`, zero overlap with train), plus Step-0 & Final full official test (`kk_test_full.parquet`: all `600` test puzzles across `3ppl..8ppl`), official Xie et al. perturbed stress set (`kk_val_perturbed.parquet` from `K-and-K/perturbed-knights-and-knaves`: `150` puzzles across `random_pair`, `flip_role`, and `perturbed_leaf` on `6ppl, 7ppl`), `pass@1..64`, and `MAX_EVAL_TOKENS=4096` truncation check.
- **Unbiased Dr. GRPO (`verl` exact flags):**
  - `algorithm.adv_estimator=grpo`, `algorithm.norm_adv_by_std_in_grpo=False` (`adv = r - mean(R)`)
  - `actor_rollout_ref.actor.loss_agg_mode="seq-mean-token-sum-norm"`, `actor_rollout_ref.actor.loss_scale_factor=2048`
  - `actor_rollout_ref.actor.use_kl_loss=False` (`β = 0.0`), strictly on-policy (`ppo_epochs=1`, 1 update/batch, `clip_ratio=0.2`), `actor_rollout_ref.rollout.calculate_log_probs=True` (logs scalar `KL(π_sampler || π_learner)`).
  - `prompts_per_step=32`, `G=8` (`256` rollouts/step), `MAX_TOKENS=2048`, `temp=1.0`, `top_p=1.0`.
- **Verifiers & Step-0 Template Audit:**
  - Pure binary `0/1` outcome reward (zero format bonus): `math-verify` (SymPy on `\boxed{...}`) for `MATH`; deterministic exact-assignment SAT parser over all `n` characters (+ unrewarded `parse_ok` flag) for `K&K` and perturbed `K&K` (`random_pair`, `flip_role`, `perturbed_leaf`).
  - 10-min Step-0 audit on 200 `MATH` + 200 `K&K` (+ 25 `OOD n=8` saturation check) testing `No template` vs. `Qwen-Math` vs. `R1 <think>`. Pre-registered rule: select highest base `pass@8` among templates with `parse_fail < 15%` (prepend 1 fixed `n=2` format example for `K&K` if zero-shot `parse_fail > 15%`).
- **LR 3-Point Sanity Check (60 steps each, ~6 H100-hrs):** `r=32 ∈ {3e-5, 1e-4, 3e-4}`; `r=1 ∈ {1e-5, 3e-5, 1e-4}`.
- **Unconditional Day-4 Follow-Up (~15 min):** Windowed MLE SFT replay (`last_window=16` steps = `4,096` unfiltered right+wrong rollouts: `D_485..500` on `K&K` and `D_185..200` on `MATH`, matching Sheng et al. `2611.33102` scale) into fresh `r=1` and `r=32` adapters from the exact same `step_0` `A_0`, plus cross-task *RL's Razor* forgetting eval (`K&K` RL vs. SFT on `MATH-500` and vice versa).

## 4. Saved Artifact Contract (Zero Re-Runs for Posts 2 & 3)
Every run saves to `runs/<exp_name>/` (live-pruned mid-run and auto-synced to private HF Hub via `scripts/sync_hf.sh`):
1. **PEFT Checkpoints (adapters only; optimizer state only in overwritten `latest/`):** `step_0` (`A_0`) + `MATH: {10, 20, 50, 100, 150, 200}` / `K&K: {10, 20, 50, 80, 100, 150, 200, 300, 400, 500}`.
2. **Per-Module LoRA Geometry Telemetry (`lora_stats.jsonl`):** Computed every `save_freq=10` steps across all `36 × 7 = 252` modules (`norm_B`, `norm_A_delta`, `cos_A_A0`, `subspace_overlap_A0`, `norm_BA`, `sigma_1`, `stable_rank`) before intermediate FSDP shards are pruned.
3. **Training Rollout Archive (`rollouts_train/step_XXXX.jsonl.gz`):** Every step (~60 MB gzipped/500 steps), fields `{step, prompt_id, difficulty, prompt, completion, reward, parse_ok, completion_len, stop_reason}` (no per-token logprobs).
4. **Eval Rollouts, Token IDs & Metrics (`rollouts_eval/`, `runs/evals/`, `train.log`, `metrics.jsonl`):** Fixed 200-prompt eval every 25 steps + Step-0 & Final `pass@{1,2,4,8,16,32,64}` curves, exact `prompt_token_ids` + `token_ids` on `sample_idx=0` (for zero-drift Post 2 teacher-forced probes), `failure_mode ∈ {correct, doom_loop, max_tokens, clean_wrong}`, `len_correct`, `len_incorrect`, `all_zero_group_frac`, `all_one_group_frac`, `zero_var_group_frac`, `kl_sampler_learner`, `entropy`, `grad_norm`.

## 5. The 4 Headline Figures (Sketched First)
1. **Fig 1 (Hero):** Side-by-side `MATH` (0–200) vs. `K&K` (0–500) eval `pass@1` curves for `r=1` vs. `r=32` (2-seed mean + shaded band) against dashed **Base `pass@1`**, **Base `pass@16`**, and **Base `pass@64`**.
2. **Fig 2 (Difficulty & OOD):** Stratified bars (`Base@1`, `Base@16`, `Base@64`, `r=1`, `r=32`) across `MATH` (`L1–2`, `L3–4`, `L5`) and `K&K` (`n=3`, `n=4`, `n=5/6`, **`OOD n=7`**, **`OOD n=8`**, **Perturbed `K&K`** [`random_pair`, `flip_role`, `perturbed_leaf`]).
3. **Fig 3 (Rollout Dynamics & Autopsy):** Left: `len_correct(step)` vs. `len_incorrect(step)`; Right: stacked 3-way failure-mode shift (`Step 0 → 50 → Final`) + 2–3 annotated side-by-side flipped transcripts (`Base → r=1 → r=32`).
4. **Fig 4 (Search vs. Representation Capacity & RL's Razor):** `K&K` & `MATH` comparing Online Dr. GRPO (`r=1`, `r=32`) vs. Windowed MLE SFT Replay (`r=1_SFT`, `r=32_SFT` on `4,096` rollouts) on target accuracy + cross-task *RL's Razor* retention.

## 6. The 3-Hour Kill Switch (< \$8 Spend Before Full Sweep)
Run Step-0 audit (10 min) + `r=32` smoke runs (50 steps `K&K`, 30 steps `MATH`). **All 3 gates must PASS:**
- **Gate 1 (Template & Verifier):** Winning template `parse_fail < 15%`; `MATH` base `pass@1 ≥ 35%` / `pass@8 ≥ 60%`; `K&K` base `pass@1 ≥ 8%` / `pass@8 ≥ 25%`; **0/30** grading bugs on 15 manually audited rollouts per task.
- **Gate 2 (`verl` Plumbing):** Unit test confirms `adv = r - mean(R)` and fixed `loss_scale_factor=2048` invariant to micro-batch size; `step_10` `adapter_config.json` preserves `r=32, alpha=32`, excludes `lm_head`, and `step_0` `A_0` matches `init_lora.py` bit-for-bit; `KL(π_sampler || π_learner) < 0.02`.
- **Gate 3 (Signal & Throughput):** Eval `pass@1` rises **≥ +8 pp** on `K&K` (step 50) and **≥ +4 pp** on `MATH` (step 30); `zero_var_group_frac < 65%` on `K&K`; `len_incorrect` does not run away toward `2048` without accuracy gain; step time `≤ 75 s/step` on `1× H100`; HF Hub sync + `run_sft_replay.py` dry-run verified.

## 7. Freeze List (Strictly Out of Scope for Post 1)
No `TinyLoRA`, no format reward bonus, no `β > 0` KL leash, no DAPO dynamic sampling/curriculum, no Full FT, no 2nd model family (`OLMo-3`/`Llama-3.1` wait for Paper Upgrade Gate), no per-token logprobs in training JSONLs, no Post 2/3 white-box hook code until Post 1 plots are locked.
