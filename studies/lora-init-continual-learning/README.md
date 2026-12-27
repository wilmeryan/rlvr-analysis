# When LoRA's Random Init and Average Input Show Up in Continual Learning

Code, synthetic fact dataset, and plotting scripts for [When LoRA's Random Init and Average Input Show Up in Continual Learning](https://wilmeryan.com/blog/lora-init-continual-learning).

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
| `make_fig3_4090.py` | Generates Figure 2 (`fig3_qwen3_retention_4090`) from the RTX 4090 5-seed result JSONs |

## Quick Usage

Install the repo with GPU dependencies (`uv sync --extra gpu`), then run individual scripts from this directory:

```bash
# 1. Talkie-13B overlap, x_bar energy decomposition, and FP32 surgical edits
uv run python talkie_audit_v2.py

# 2. Qwen3-4B sequential plain LoRA, O-LoRA, and projection baselines (5 seeds)
uv run python train_qwen3_olora.py
uv run python train_qwen3_rerun_arms.py

# 3. 15-task O-LoRA benchmark
uv run python train_long_seq_15.py

# 4. Regenerate Figure 1 and Figure 2
uv run python make_blog_figures.py
uv run python make_fig3_4090.py
```
