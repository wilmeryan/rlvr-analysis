# How LoRA's Random Init Shapes Learning and Collapse in GRPO

Code, configs, and analysis scripts for **[How LoRA's Random Init Shapes Learning and Collapse in GRPO](https://wilmeryan.com/blog/lora-init-grpo)** (`Qwen/Qwen3-8B-Base`, KL-free Dr. GRPO on MATH and Knights & Knaves).

| $BA_0$ vs. $B\Delta A$ Test-Time Surgery | $\Delta A$ vs. Full-FT Alignment | 500-Step PG-LoRA vs. Matched Kaiming |
| :---: | :---: | :---: |
| ![BA0 vs BΔA Surgery](../../docs/figures/fig1_surgery.png) | ![ΔA vs Full-FT Alignment](../../docs/figures/fig2_fullft_alignment.png) | ![500-Step PG-LoRA vs Matched Kaiming](../../docs/figures/fig7_long_horizon_500.png) |

## Key Findings

- **Tiny $\Delta A$ carries the skill on K&K:** Even with >99% of $\|A\|_F^2$ still in random $A_0$ at $r=1$ (>90% at $r=32$), evaluating $B \Delta A$ alone keeps **84.4%** on K&K while $B A_0$ alone drops to 64.2%.
- **$\Delta A$ builds a bias from the average layer input $\bar{x}$:** Adding just that $\bar{x}$ direction on top of $B A_0$ lifts $r=1$ accuracy from 64.2% to **85.5%**.
- **Removing $\bar{x}$ reverses most of late collapse:** When KL-free K&K runs crash to 6.3% ($r=1$) and 15.5% ($r=32$), deleting the $\bar{x}$ direction from $\Delta A$ without retraining restores 79.2% and 81.8%.
- **Step-0 PG-LoRA + decoupled $\eta_B$ holds through 500 steps:** Initializing $A_0$ from a Step-0 policy gradient and decoupling $\eta_B$ keeps K&K accuracy at **92.5%** test (97.3% at 4096 tokens) through Step 500.

## Training & Configs

All Dr. GRPO RLVR training runs use the main `rlvr` CLI and Hydra configs at the repo root (`../../configs/exp/`):

- **Core runs (`Qwen/Qwen3-8B-Base`, `r=1` and `r=32` on MATH and K&K):**
  - `configs/exp/post1_kk_r1.yaml`, `configs/exp/post1_kk_r32.yaml`
  - `configs/exp/post1_math_r1.yaml`, `configs/exp/post1_math_r32.yaml`
  - `configs/exp/post2_kk_fullft.yaml` (Full-FT reference)
- **Initialization & LR decoupling variants:**
  - `configs/exp/post2_kk_r1_pglora0p1.yaml`, `configs/exp/post2_kk_r32_pglora0p1.yaml`
  - `configs/exp/post2_kk_r1_atten0p1.yaml`, `configs/exp/post2_kk_r32_atten0p1.yaml`, `configs/exp/post2_kk_r32_atten0p3.yaml`
  - `configs/exp/post2_kk_r32_lr3e5.yaml` (matched-LR control)
  - `rlvr_analysis/train/init_lora.py` (deterministic Step-0 $A_0$ and Step-0 PG-LoRA initialization)
  - `rlvr_analysis/train/optimizers.py` (decoupled $\eta_A / \eta_B$ optimizer)

## Analysis, Surgery & Evaluation Scripts (`scripts/`)

| Script | What it reproduces in the post |
| :--- | :--- |
| `scripts/fable_geometry_audit.py` | $\|A_0\|_F^2$ vs. $\|\Delta A\|_F^2$ decomposition, Full-FT alignment ($\cos(\Delta A, \Delta W_{\text{FullFT}})$), and $\bar{x}$ alignment across layers |
| `scripts/measure_activation_ratio.py` | Forward-pass activation ratio $\|B \Delta A x\| / \|B A_0 x\|$ and $\bar{x}$ projection energy |
| `scripts/fable_vllm_evals.py` | Test-time $B A_0$ vs. $B \Delta A$ surgery, layer knockouts, and $\bar{x}$-removal collapse rescue |
| `scripts/xbar_constant_bias_vllm.py` | Constant-bias offset test (adding $\bar{x}$ direction on top of $B A_0$) |
| `scripts/pglora_flip_xbar_vllm.py` | PG-LoRA $B A_0$ vs. $B \Delta A$ reversal and $\bar{x}$ removal from $A_0$ |
| `scripts/scale_headroom_vllm.py` | Inference-scale $\gamma$ sweeps and residual-stream headroom checks |
| `scripts/make_blog_figures.py` | Regenerates the post figures from saved eval/audit JSON artifacts |
