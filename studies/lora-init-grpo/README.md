# How LoRA's Random Init Shapes Learning and Collapse in GRPO

Code and analysis scripts for [How LoRA's Random Init Shapes Learning and Collapse in GRPO](https://wilmeryan.com/blog/lora-init-grpo).

## Training & Configs

All Dr. GRPO RLVR training runs use the main `rlvr` CLI and Hydra configs at the repo root:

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
