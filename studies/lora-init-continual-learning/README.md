# When LoRA's Random Init and Average Input Show Up in Continual Learning

Code, synthetic fact dataset, saved JSON results, and plotting scripts for **[When LoRA's Random Init and Average Input Show Up in Continual Learning](https://wilmeryan.com/blog/lora-init-continual-learning)** — following up on Base Labs' continual-learning posts and [Qwen3-4B paper](https://arxiv.org/abs/2607.11020v3).

| Full $A$ vs. $\Delta A$ Subspace Overlap (Talkie-13B) | Qwen3-4B 5-Seed Retention Across Baselines (RTX 4090) |
| :---: | :---: |
| ![Full A vs ΔA Subspace Overlap](../../docs/figures/fig1_a0_dilution_heatmap.png) | ![Qwen3-4B Retention Baselines](../../docs/figures/fig3_qwen3_retention_4090.png) |

## Key Findings

- **Random $A_0$ hides shared subspaces in $\Delta A$:** Across Base Labs' 20 Talkie-13B adapters (late MLPs), full-$A$ overlap sits at chance (`0.0025`), while subtracting $A_0$ raises overlap to **26x chance** within a topic and **12x chance** across unrelated topics.
- **$\bar{x}$ drives interference, and broader prompt subspaces drive more:** On earlier-fact prompts, the rank-1 $\bar{x}$ piece of $\Delta A$ carries **46.7%** of $\|\Delta W x\|_2^2$ vs. 22.5% for $B A_0$. Projecting $\bar{x}$ out of a competing Talkie-13B write recovers 29.9% of lost log-probability (vs. 0.2% random), while projecting 64 old-fact input directions recovers **86.2%** (flipping 4 of 10 rankings).
- **Training-time input projection is noisy and model-dependent:** Blocking the top 16 old-fact input directions averages **72.0%** on Qwen3-4B (vs. 58.9% plain/random, 5 seeds on one RTX 4090), barely moves Llama-3.1-8B (61.8% vs. 58.9%, 3 seeds), and trades forgetting for immediate accuracy on the 15-task O-LoRA benchmark (+0.35 pp final). Simply freezing random $A_0$ keeps **84.8%** on Qwen3-4B and 81.4% on Llama-3.1-8B.

## File Map

| File | Section / Artifact in the post |
| :--- | :--- |
| `talkie_audit_v2.py` | **Sections 1 & 2 (Figure 1, Table 1):** Re-draws $A_0$ from Base Labs' released Talkie-13B seeds, computes full-$A$ vs. $\Delta A$ subspace overlap $\frac{1}{r}\|Q_i^\top Q_j\|_F^2$, measures $B A_0$ vs. $B \Delta A_\parallel$ vs. $B \Delta A_\perp$ output energy, and runs FP32 hook edits ($\Delta W' = \Delta W(I - V V^\top)$) across the 10 forgotten facts |
| `build_qwen3_facts_v2.py` | Generates the 20 synthetic facts (`qwen3_facts_v2.json`) used for sequential Qwen3-4B and Llama-3.1-8B training |
| `qwen3_facts_v2.json` | The locked 20-fact synthetic dataset (5 evaluation questions per fact, 0% base accuracy on Qwen3-4B) |
| `train_qwen3_olora.py` | **Section 1 & Figure 2:** Sequential Qwen3-4B plain LoRA and tighter 7-projection O-LoRA runs (5 paired seeds on RTX 4090) |
| `train_qwen3_clean.py` | **Section 3:** Sequential LoRA runner implementing training-time projection $A_{\text{eff}} = A(I - V V^\top)$ across random, full-$A$, $\Delta A$, and old-input bases |
| `train_qwen3_rerun_arms.py` | **Section 3 (Figure 2):** Single-machine RTX 4090 5-seed runs for random, full-$A$, $\Delta A$, and old-input projection arms |
| `train_qwen3_init_ablation.py` | **Section 3 (Sidenote & frozen-$A_0$ control):** Single-$\bar{x}$ (GSM prompts) projection check and frozen random $A_0$ control on Qwen3-4B and Llama-3.1-8B |
| `train_long_seq_15.py` | **Sections 1 & 3:** Public 15-task O-LoRA benchmark (`down_proj` $A$ vs. $\Delta A$ overlap, plus forgetting vs. immediate-accuracy tradeoff under old-input projection) |
| `make_blog_figures.py` | Generates Figure 1 (`fig1_a0_dilution_heatmap`) from `talkie_audit_v2_results.json` |
| `make_fig3_4090.py` | Generates Figure 2 (`fig3_qwen3_retention_4090`) from `qwen3_olora_results.json`, `rerun_a.json`, and `rerun_b.json` |
| `talkie_audit_v2_results.json` | Saved Talkie-13B overlap, $\bar{x}$ energy decomposition, and FP32 edit results (Table 1 & Figure 1) |
| `qwen3_olora_results.json`, `rerun_a.json`, `rerun_b.json` | Saved single-machine RTX 4090 5-seed Qwen3-4B results (Figure 2) |

## Quick Usage

### 1. Reproduce figures from saved JSONs (CPU-only)

```bash
cd studies/lora-init-continual-learning
uv run python make_fig3_4090.py
```

### 2. Re-run GPU experiments

Install GPU dependencies (`uv sync --extra gpu`), then run from `studies/lora-init-continual-learning/`:

```bash
# 1. Talkie-13B overlap, x_bar energy decomposition, and FP32 surgical edits
#    (pass the directory containing Base Labs' released Talkie-13B adapters & seeds)
uv run python talkie_audit_v2.py --adapters <path-to-talkie-adapters> --output talkie_audit_v2_results.json

# 2. Qwen3-4B sequential plain LoRA & 7-projection O-LoRA (5 seeds)
uv run python train_qwen3_olora.py --facts qwen3_facts_v2.json --output qwen3_olora_results.json

# 3. Qwen3-4B training-time projection baselines (5 seeds)
uv run python train_qwen3_rerun_arms.py --facts qwen3_facts_v2.json --arms proj_random_k16 full_a_proj_k16 --output rerun_a.json
uv run python train_qwen3_rerun_arms.py --facts qwen3_facts_v2.json --arms da_olora_k16 proj_inputs_k16 --output rerun_b.json

# 4. Frozen random A_0 control (pass --model meta-llama/Llama-3.1-8B for Llama)
uv run python train_qwen3_init_ablation.py --facts qwen3_facts_v2.json --output qwen3_init_ablation_results.json

# 5. Public 15-task O-LoRA benchmark
uv run python train_long_seq_15.py --benchmark-dir <path-to-olora-benchmark> --output long_seq_15_results.json
```
