"""Generate the full 11-figure blog suite (Figures 1 to 8 and A1 to A3; PNG + SVG, 300 dpi).

Most figures read artifacts/blog_bundle.json. Figure A3 reads artifacts/train_rollout_stages.json
(built by `extract_train_rollout_stages.py`). Figure A1 also reads per-layer `lora_stats.jsonl` telemetry from the cached Hugging Face dataset `wilyan/rlvr-analysis-artifacts`
(falling back to an authenticated download via `HF_TOKEN` from `.env` if not already cached).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
BUNDLE = REPO_ROOT / "artifacts" / "blog_bundle.json"
PASS_C_GEOM = REPO_ROOT / "artifacts" / "fable_pass_c_geom.json"
VLLM_EVALS = REPO_ROOT / "artifacts" / "fable_vllm_evals.json"
PASS_C_VLLM = REPO_ROOT / "artifacts" / "fable_pass_c_vllm.json"
PASS_D_VLLM = REPO_ROOT / "artifacts" / "fable_pass_d_vllm.json"
GEOM_AUDIT = REPO_ROOT / "artifacts" / "fable_geometry_audit.json"
PGLORA_XBAR = REPO_ROOT / "artifacts" / "pglora_flip_xbar_vllm.json"
ROLLOUT_CACHE = REPO_ROOT / "artifacts" / "rollout_dynamics_cache.json"
TRAIN_ROLLOUTS = REPO_ROOT / "artifacts" / "train_rollout_stages.json"
OUT_DIR = REPO_ROOT / "experiments" / "post2" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HF_DATASET = "wilyan/rlvr-analysis-artifacts"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 9.0,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#64748B",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "text.color": "#0F172A",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E1",
        "legend.fontsize": 7.8,
        "figure.facecolor": "white",
    }
)

# Unified conflict-free palette across all figures:
# - LoRA factor surgery ONLY (Figs 1, 4B, 8, A1-A): Full = NAVY, B A_0 = AMBER, B Delta-A = TEAL
# - Rank comparisons (Figs 2, 5):                  r=32 = NAVY, r=1 = BLUE
# - Mean-input offset removal (Fig 3):             Full = NAVY, x-bar removed = BLUE
# - Collapsed layer knockouts (Fig 4A):            Full = NAVY, L24-35 dropped = MUTED, L12-23 dropped = BLUE
# - Error decomposition (Fig A3):                  Clean wrong = OCHRE, Hit cap = CORAL
# - Run families (Figs 6, 7, A2):
#     PG-LoRA (decoupled LR)   = GREEN
#     0.1x PG-LoRA (equal LR)  = BLUE
#     PG-LoRA (equal LR, 3e-5) = MAGENTA (dashed)
#     1.0x Kaiming (default)   = CORAL
#     Kaiming (decoupled LR)   = PURPLE
#     0.1x Kaiming (equal LR)  = SLATE (dotted)
#     Full-FT (2e-6)           = NAVY (dashed)
# - Input directions (x-bar energy fig):           x-bar = BLUE, top centered PC = SLATE, rest = LIGHT
C_NAVY = "#1E293B"
C_TEAL = "#0D9488"
C_TEAL_DARK = "#0F766E"
C_AMBER = "#D97706"
C_AMBER_DARK = "#B45309"
C_OCHRE = "#CA8A04"
C_OCHRE_DARK = "#854D0E"
C_GREEN = "#15803D"
C_GREEN_DARK = "#166534"
C_MAGENTA = "#BE185D"
C_CORAL = "#E11D48"
C_BLUE = "#2563EB"
C_BLUE_DARK = "#1D4ED8"
C_PURPLE = "#7C3AED"
C_SLATE = "#475569"
C_MUTED = "#94A3B8"


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / stem}.{{png,svg}}")


def kk_step0_val(runs: dict) -> tuple[float, int]:
    """Mean Step-0 `kk_val_200` accuracy across K&K training runs (identical base policy, B_0 = 0)."""
    vals = [
        100.0 * float(d["val_200"]["0"])
        for name, d in runs.items()
        if "_kk_" in name and "cont" not in name and "0" in d.get("val_200", {})
    ]
    return float(np.mean(vals)), len(vals)


def load_lora_stats(run_key: str) -> list[dict]:
    """Load per-module `lora_stats.jsonl` from local HF cache (or download with HF_TOKEN)."""
    from huggingface_hub import hf_hub_download

    rel = f"runs/{run_key}/lora_stats.jsonl"
    try:
        path = hf_hub_download(HF_DATASET, rel, repo_type="dataset", local_files_only=True)
    except Exception:
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env")
        tok = os.environ.get("HF_TOKEN")
        path = hf_hub_download(HF_DATASET, rel, repo_type="dataset", token=tok)
    with open(path) as f:
        return [json.loads(line) for line in f]


def make_fig1(bundle: dict, vllm_evals: dict) -> None:
    """Figure 1: Overall weight surgery (MATH vs K&K, including matched-LR r=32) and pre-saturation trajectory."""
    ev = bundle["evals"]
    ps = vllm_evals["presat_surgery"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.8, 3.7), gridspec_kw={"width_ratios": [1.32, 1.0]}, sharey=True
    )

    groups = [
        "MATH r=1\n3e-5, St 200\n(avg@8)",
        "K&K r=1\n3e-5, St 200\n(avg@8)",
        "K&K r=32\n3e-5, St 200\n(avg@1)",
        "K&K r=32\n1e-4, St 150\n(avg@8)",
    ]
    full_vals = [
        ev["math_post1_math_r1_s1_step_200_full_t0p6_n8"]["accuracy_by_bucket"]["overall"] * 100,
        ev["kk_post1_kk_r1_s1_step_200_full_t0p6_n8"]["accuracy_by_bucket"]["overall"] * 100,
        bundle["runs"]["post2_kk_r32_lr3e5_s1"]["val_200"]["200"] * 100,
        ev["kk_post1_kk_r32_s1_step_150_full_t0p6_n8"]["accuracy_by_bucket"]["overall"] * 100,
    ]
    a0_vals = [
        ev["math_post1_math_r1_s1_step_200_a0_only_t0p6_n8"]["accuracy_by_bucket"]["overall"] * 100,
        ev["kk_post1_kk_r1_s1_step_200_a0_only_t0p6_n8"]["accuracy_by_bucket"]["overall"] * 100,
        ev["kk_post2_kk_r32_lr3e5_s1_step_200_a0_only_n1"]["accuracy_by_bucket"]["overall"] * 100,
        ev["kk_post1_kk_r32_s1_step_150_a0_only_t0p6_n8"]["accuracy_by_bucket"]["overall"] * 100,
    ]
    da_vals = [
        ev["math_post1_math_r1_s1_step_200_da_only_t0p6_n8"]["accuracy_by_bucket"]["overall"] * 100,
        ev["kk_post1_kk_r1_s1_step_200_da_only_t0p6_n8"]["accuracy_by_bucket"]["overall"] * 100,
        ev["kk_post2_kk_r32_lr3e5_s1_step_200_da_only_n1"]["accuracy_by_bucket"]["overall"] * 100,
        ev["kk_post1_kk_r32_s1_step_150_da_only_t0p6_n8"]["accuracy_by_bucket"]["overall"] * 100,
    ]

    x = np.arange(len(groups))
    w = 0.25
    b1 = ax1.bar(x - w, full_vals, width=w, color=C_NAVY, label=r"Full adapter $B(A_0 + \Delta A)$")
    b2 = ax1.bar(x, a0_vals, width=w, color=C_AMBER, label=r"$B A_0$ alone (initial $A_0$)")
    b3 = ax1.bar(x + w, da_vals, width=w, color=C_TEAL, label=r"$B \Delta A$ alone (learned $\Delta A$)")

    ax1.axvline(0.5, color=C_MUTED, linestyle=":", linewidth=1.1)
    (l_mbase,) = ax1.plot(
        [-0.42, 0.42], [60.0, 60.0], color=C_SLATE, linestyle="--", linewidth=1.15, label="MATH base (60.0%)"
    )

    kk_base, kk_base_n = kk_step0_val(bundle["runs"])
    ax1.plot([0.58, 3.42], [kk_base, kk_base], color=C_SLATE, linestyle=":", linewidth=1.2)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.2,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.7,
                color=C_NAVY,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=7.3)
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Within-2048 Validation Accuracy (%)")
    ax1.set_title("A. Random $A_0$ suffices on MATH, not on K&K", fontsize=8.9, pad=6)
    ax1.set_axisbelow(True)

    # Panel B: Pre-saturation trajectory at r=1 (Steps 50, 100, 150, 200) + training reward
    steps_ps = [50, 100, 150, 200]
    r1_full_s = [
        ps["r1_st50_full"]["overall"]["acc"] * 100,
        ps["r1_st100_full"]["overall"]["acc"] * 100,
        ps["r1_st150_full"]["overall"]["acc"] * 100,
        ev["kk_post1_kk_r1_s1_step_200_full_t0p6_n8"]["accuracy_by_bucket"]["overall"] * 100,
    ]
    r1_da_s = [
        ps["r1_st50_da_only"]["overall"]["acc"] * 100,
        ps["r1_st100_da_only"]["overall"]["acc"] * 100,
        ps["r1_st150_da_only"]["overall"]["acc"] * 100,
        ev["kk_post1_kk_r1_s1_step_200_da_only_t0p6_n8"]["accuracy_by_bucket"]["overall"] * 100,
    ]
    r1_a0_s = [
        ps["r1_st50_a0_only"]["overall"]["acc"] * 100,
        ps["r1_st100_a0_only"]["overall"]["acc"] * 100,
        ps["r1_st150_a0_only"]["overall"]["acc"] * 100,
        ev["kk_post1_kk_r1_s1_step_200_a0_only_t0p6_n8"]["accuracy_by_bucket"]["overall"] * 100,
    ]

    # 10-step smoothed training reward (Steps 40-200) drawn behind the three surgery curves
    m_r1 = bundle["runs"]["post1_kk_r1_s1"]["metrics"]
    rew_by_st = {int(r["step"]): float(r["reward_mean"]) * 100.0 for r in m_r1 if int(r["step"]) <= 200}
    rew_xs = list(range(45, 201, 5))
    rew_ys = [
        float(np.mean([rew_by_st[s] for s in range(max(1, st - 4), min(200, st + 5) + 1) if s in rew_by_st]))
        for st in rew_xs
    ]
    ax2.plot(rew_xs, rew_ys, color="#64748B", lw=1.45, ls="--", zorder=2)

    ax2.fill_between(steps_ps, r1_a0_s, r1_da_s, color=C_TEAL, alpha=0.11, zorder=1)
    ax2.plot(steps_ps, r1_full_s, marker="o", lw=2.0, ms=4.5, color=C_NAVY, zorder=4)
    ax2.plot(steps_ps, r1_da_s, marker="s", lw=2.0, ms=4.3, color=C_TEAL, zorder=4)
    ax2.plot(steps_ps, r1_a0_s, marker="^", lw=2.0, ms=4.8, color=C_AMBER, zorder=4)
    (l_base,) = ax2.plot(
        [45, 200],
        [kk_base, kk_base],
        lw=1.2,
        linestyle=":",
        color=C_SLATE,
        label=f"K&K Step-0 ({kk_base:.1f}%)",
        zorder=2,
    )

    # Clean direct end-labels on the right edge (no intermediate number clutter)
    ax2.text(204, rew_ys[-1] + 2.5, f"Train reward ({rew_ys[-1]:.0f}%)", ha="left", va="center", fontsize=7.0, color=C_SLATE, style="italic")
    ax2.text(204, r1_full_s[-1] + 0.5, f"Full ({r1_full_s[-1]:.1f}%)", ha="left", va="center", fontsize=7.1, color=C_NAVY)
    ax2.text(204, r1_da_s[-1] - 2.0, f"$B\\Delta A$ ({r1_da_s[-1]:.1f}%)", ha="left", va="center", fontsize=7.1, color=C_TEAL_DARK)
    ax2.text(204, r1_a0_s[-1], f"$BA_0$ ({r1_a0_s[-1]:.1f}%)", ha="left", va="center", fontsize=7.1, color=C_AMBER_DARK)

    ax2.annotate(
        "",
        xy=(150, r1_da_s[2] - 1.5),
        xytext=(150, r1_a0_s[2] + 1.5),
        arrowprops={"arrowstyle": "<->", "color": C_TEAL, "lw": 1.2},
    )
    ax2.text(
        155,
        0.5 * (r1_da_s[2] + r1_a0_s[2]),
        "+19.8 pp",
        fontsize=7.3,
        color=C_TEAL_DARK,
        ha="left",
        va="center",
        bbox={"facecolor": "#F0FDFA", "edgecolor": C_TEAL, "pad": 1.3},
    )

    ax2.set_xticks(steps_ps)
    ax2.set_xlim(42, 268)
    ax2.tick_params(labelleft=True)
    ax2.set_xlabel("Training Step (K&K r=1, 3e-5)")
    ax2.set_title(r"B. $B \Delta A$ pulls ahead while reward is still climbing", fontsize=8.8, pad=6)
    ax2.set_axisbelow(True)

    handles, labels = ax1.get_legend_handles_labels()
    handles.append(l_base)
    labels.append(f"K&K Step-0 ({kk_base:.1f}%)")
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.06),
        ncol=5,
        framealpha=0.95,
        fontsize=7.1,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=1.5)
    save_fig(fig, "fig1_surgery")


def make_fig2(
    bundle: dict,
    pass_c_vllm: dict,
    pass_d_vllm: dict,
    geom_audit: dict,
) -> None:
    """Figure 3: (A) Centered vs. raw middle-MLP output ratio; (B) Add-back accuracy onto B A_0."""
    ev = bundle["evals"]
    c2m = pass_c_vllm["c2_mech"]
    c2b = pass_c_vllm["c2_bonus"]
    d1 = pass_d_vllm["d1_r32_split"]
    traj = geom_audit["trajectories"]
    step0_val, _ = kk_step0_val(bundle["runs"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.0, 4.05), gridspec_kw={"width_ratios": [1.0, 1.18]}
    )

    # Panel A: Output ratio ||B dA x|| / ||B A0 x|| in L12-23 MLPs, raw vs. mean input x-bar removed.
    # Uses the exact same r=32 checkpoint (1e-4, Step 150) shown in Panel B.
    cats_a = [
        "K&K r=1\n(3e-5, Step 200)",
        "K&K r=32\n(1e-4, Step 150)",
        "MATH r=1\n(3e-5, Step 200)",
    ]
    raw_ratios = [
        traj["r1_kaiming_3e5"]["200"]["l12_23_mlp"]["rms_bda_over_ba0"]["mean"],
        traj["r32_kaiming_1e4"]["150"]["l12_23_mlp"]["rms_bda_over_ba0"]["mean"],
        traj["math_r1_kaiming"]["200"]["l12_23_mlp"]["rms_bda_over_ba0"]["mean"],
    ]
    cent_ratios = [
        traj["r1_kaiming_3e5"]["200"]["l12_23_mlp"]["c_rms_bda_over_ba0"]["mean"],
        traj["r32_kaiming_1e4"]["150"]["l12_23_mlp"]["c_rms_bda_over_ba0"]["mean"],
        traj["math_r1_kaiming"]["200"]["l12_23_mlp"]["c_rms_bda_over_ba0"]["mean"],
    ]

    xa = np.arange(len(cats_a))
    wa = 0.34
    ba1 = ax1.bar(xa - wa / 2, raw_ratios, width=wa, color=C_NAVY, label=r"Raw inputs (with $\bar{x}$)")
    ba2 = ax1.bar(
        xa + wa / 2, cent_ratios, width=wa, color=C_BLUE, label=r"Centered inputs ($\bar{x}$ removed)"
    )
    ax1.axhline(1.0, color=C_SLATE, ls="--", lw=1.0, alpha=0.8, zorder=1)
    ax1.text(2.44, 1.07, "equal (1.0x)", ha="right", va="bottom", fontsize=6.9, color=C_SLATE)

    for bars in (ba1, ba2):
        for bar in bars:
            h = bar.get_height()
            y_pos = max(h + 0.12, 1.07) if 0.80 <= h <= 0.98 else h + 0.07
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                f"{h:.2f}x",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=C_NAVY,
            )

    ax1.set_xticks(xa)
    ax1.set_xticklabels(cats_a, fontsize=7.4)
    ax1.set_ylim(0, 3.65)
    ax1.set_yticks([0.0, 1.0, 2.0, 3.0])
    ax1.set_ylabel(r"Output Ratio $\|B \Delta A x\| / \|B A_0 x\|$")
    ax1.set_title(r"A. Centering $\bar{x}$ erases $\Delta A$'s lead at $r=1$, not at $r=32$", fontsize=8.3, pad=6)
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=1, framealpha=0.95, fontsize=7.3
    )
    ax1.set_axisbelow(True)

    # Panel B: Add-back accuracy onto B A_0 on kk_val_200
    cats_b = [
        "K&K r=1\n(3e-5, Step 200)",
        "K&K r=32\n(1e-4, Step 150)",
    ]
    a0_vals = [
        ev["kk_post1_kk_r1_s1_step_200_a0_only_t0p6_n8"]["accuracy_by_bucket"]["overall"] * 100.0,
        ev["kk_post1_kk_r32_s1_step_150_a0_only_t0p6_n8"]["accuracy_by_bucket"]["overall"] * 100.0,
    ]
    plus_perp_vals = [
        c2m["r1_st200_full_perp"]["overall"]["acc"] * 100.0,
        d1["r32_st150_full_perp"]["overall"]["acc"] * 100.0,
    ]
    plus_par_vals = [
        c2b["r1_st200_full_par"]["overall"]["acc"] * 100.0,
        d1["r32_st150_full_par"]["overall"]["acc"] * 100.0,
    ]
    full_vals = [
        c2m["r1_st200_full_calib"]["overall"]["acc"] * 100.0,
        d1["r32_st150_full"]["overall"]["acc"] * 100.0,
    ]

    xb = np.arange(len(cats_b))
    wb = 0.19
    C_TEAL_LIGHT = "#5EEAD4"
    bb1 = ax2.bar(xb - 1.5 * wb, a0_vals, width=wb, color=C_AMBER, label=r"$B A_0$ alone")
    bb2 = ax2.bar(
        xb - 0.5 * wb,
        plus_perp_vals,
        width=wb,
        color=C_TEAL_LIGHT,
        edgecolor=C_TEAL_DARK,
        linewidth=0.7,
        label=r"$B(A_0 + \Delta A_\perp)$",
    )
    bb3 = ax2.bar(
        xb + 0.5 * wb, plus_par_vals, width=wb, color=C_TEAL, label=r"$B(A_0 + \Delta A_\parallel)$ (offset)"
    )
    bb4 = ax2.bar(xb + 1.5 * wb, full_vals, width=wb, color=C_NAVY, label=r"Full $B(A_0 + \Delta A)$")

    ax2.axhline(step0_val, color=C_SLATE, ls="--", lw=1.0, alpha=0.8, zorder=4)
    ax2.text(
        0.5,
        step0_val + 2.0,
        f"Step-0\n({step0_val:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=6.8,
        color=C_SLATE,
        zorder=5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.0},
    )

    for bars in (bb1, bb2, bb3, bb4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.9,
                color=C_NAVY,
            )

    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats_b, fontsize=7.5)
    ax2.set_xlim(-0.52, 1.52)
    ax2.set_ylim(0, 108)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Within-2048 Validation Accuracy (%)")
    ax2.set_title(r"B. The offset recovers most of the gap at $r=1$", fontsize=8.3, pad=6)
    ax2.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, framealpha=0.95, fontsize=7.3
    )
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig2_fullft_alignment")


def make_fig3(bundle: dict) -> None:
    """Figure 2: Causal layer and module knockouts grouped cleanly by block vs module."""
    ev = bundle["evals"]
    labels = [
        "Full adapter",
        "Drop L24-35",
        "Drop L0-11",
        "Keep only L12-23",
        "Drop L12-23 (middle)",
        "Drop attention",
        "Drop MLP",
    ]
    r32_vals = [
        88.0,
        ev["kk_post1_kk_r32_s1_step_150_drop_layers_24_35_n1"]["accuracy_by_bucket"]["overall"]
        * 100,
        ev["kk_post1_kk_r32_s1_step_150_drop_layers_0_11_n1"]["accuracy_by_bucket"]["overall"]
        * 100,
        ev["kk_post1_kk_r32_s1_step_150_keep_layers_12_23_n1"]["accuracy_by_bucket"]["overall"]
        * 100,
        ev["kk_post1_kk_r32_s1_step_150_drop_layers_12_23_n1"]["accuracy_by_bucket"]["overall"]
        * 100,
        ev["kk_post1_kk_r32_s1_step_150_drop_attn_n1"]["accuracy_by_bucket"]["overall"] * 100,
        ev["kk_post1_kk_r32_s1_step_150_drop_mlp_n1"]["accuracy_by_bucket"]["overall"] * 100,
    ]
    r1_vals = [
        86.5,
        ev["kk_post1_kk_r1_s1_step_200_drop_layers_24_35_n1"]["accuracy_by_bucket"]["overall"]
        * 100,
        ev["kk_post1_kk_r1_s1_step_200_drop_layers_0_11_n1"]["accuracy_by_bucket"]["overall"] * 100,
        ev["kk_post1_kk_r1_s1_step_200_keep_layers_12_23_n1"]["accuracy_by_bucket"]["overall"]
        * 100,
        ev["kk_post1_kk_r1_s1_step_200_drop_layers_12_23_n1"]["accuracy_by_bucket"]["overall"]
        * 100,
        ev["kk_post1_kk_r1_s1_step_200_drop_attn_n1"]["accuracy_by_bucket"]["overall"] * 100,
        ev["kk_post1_kk_r1_s1_step_200_drop_mlp_n1"]["accuracy_by_bucket"]["overall"] * 100,
    ]

    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    y = np.arange(len(labels))
    h = 0.36
    b32 = ax.barh(
        y - h / 2, r32_vals, height=h, color=C_NAVY, label="Rank-32 (Step 150, full 88.0%)"
    )
    b1 = ax.barh(y + h / 2, r1_vals, height=h, color=C_BLUE, label="Rank-1 (Step 200, full 86.5%)")

    ax.axhline(0.5, color=C_MUTED, linestyle=":", linewidth=1.0)
    ax.axhline(4.5, color=C_MUTED, linestyle=":", linewidth=1.0)

    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.4)
    ax.set_xlabel("Within-2048 Validation Accuracy (avg@1, %)")
    ax.set_title("L12-23 carry most of the gain; MLPs matter more than attention", fontsize=9.4, pad=6)

    for bar, val in zip(b32, r32_vals, strict=True):
        ax.text(
            val + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=7.6,
            color=C_NAVY,
        )
    for bar, val in zip(b1, r1_vals, strict=True):
        ax.text(
            val + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=7.6,
            color=C_BLUE_DARK,
        )

    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, framealpha=0.95, fontsize=7.7
    )
    ax.set_axisbelow(True)
    save_fig(fig, "fig3_layer_knockouts")


def make_figA1(bundle: dict) -> None:
    """Figure A1: r=32 weight-norm growth across Steps 170 to 250."""
    mlp_mods = ("gate_proj", "up_proj", "down_proj")
    attn_mods = ("q_proj", "k_proj", "v_proj", "o_proj")

    def build_one(
        run_key: str,
        rank: int,
        alpha_over_r: float,
        norm_a0: float,
        ref_step: int,
        stem: str,
        title_a: str,
        title_b: str,
        ylim_a: float,
        yticks_a: list[float],
        ylabel_a: str,
        ylim_b: float,
        yticks_b: list[float],
        ylabel_b: str,
    ) -> None:
        rows = load_lora_stats(run_key)
        run = bundle["runs"][run_key]
        steps_l = sorted({int(r["step"]) for r in rows if 10 <= int(r["step"]) <= 250})

        def track(lo: int, hi: int, mods: tuple[str, ...], kind: str = "bda") -> list[float]:
            ys = []
            for st in steps_l:
                vals = [
                    alpha_over_r * r["norm_B"] * (r["norm_A_delta"] if kind == "bda" else norm_a0)
                    for r in rows
                    if int(r["step"]) == st and lo <= int(r["layer"]) <= hi and r["module"] in mods
                ]
                ys.append(float(np.mean(vals)))
            return ys

        ba0_raw = track(12, 23, mlp_mods, "ba0")
        bda_raw = track(12, 23, mlp_mods, "bda")
        idx_ref = steps_l.index(ref_step)
        ba0_ref, ba0_end = ba0_raw[idx_ref], ba0_raw[-1]
        bda_ref, bda_end = bda_raw[idx_ref], bda_raw[-1]

        mid_mlp = track(12, 23, mlp_mods, "bda")
        late_mlp = track(24, 35, mlp_mods, "bda")
        early_mlp = track(0, 11, mlp_mods, "bda")
        mid_attn = track(12, 23, attn_mods, "bda")

        val_pts = sorted(
            (int(k), float(v) * 100.0) for k, v in run["val_200"].items() if int(k) <= 250
        )
        val_steps = [x[0] for x in val_pts]
        val_accs = [x[1] for x in val_pts]

        mark_steps = sorted({50, 100, 150, ref_step, 200, 250})
        mark_idx = [steps_l.index(s) for s in mark_steps if s in steps_l]
        ba0_pct = round((ba0_end / ba0_ref - 1.0) * 100)
        bda_pct = round((bda_end / bda_ref - 1.0) * 100)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.85), facecolor="white")
        fig.subplots_adjust(wspace=0.44, top=0.88, bottom=0.25, left=0.07, right=0.92)

        def style_left(ax: plt.Axes, title: str) -> list:
            ax.axvspan(ref_step, 250, color="#FEF2F2", alpha=0.85, zorder=0)
            ax.axvline(ref_step, color=C_MUTED, ls="--", lw=1.0, zorder=1)
            (line_v,) = ax.plot(
                val_steps,
                val_accs,
                color=C_BLUE,
                lw=2.0,
                marker="o",
                ms=3.8,
                mfc="white",
                mew=1.4,
                mec=C_BLUE,
                label="K&K val acc (%)",
                zorder=5,
            )
            ax.set_title(title, fontsize=9.1, pad=6)
            ax.set_xlabel("RLVR Training Step")
            ax.set_ylabel("Validation Accuracy (avg@1, %)", color=C_BLUE)
            ax.set_xlim(0, 266)
            ax.set_ylim(0, 115)
            ax.set_xticks([0, 50, 100, 150, 200, 250])
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.spines["left"].set_color(C_BLUE)
            ax.spines["left"].set_linewidth(1.1)
            ax.tick_params(axis="y", colors=C_BLUE)
            ax.set_axisbelow(True)
            return [line_v]

        # Panel A: raw middle-MLP norms with colored Step ref -> 250 diffs
        lines_a = style_left(ax1, title_a)
        ax1_r = ax1.twinx()
        ax1_r.grid(False)
        (a2,) = ax1_r.plot(
            steps_l,
            ba0_raw,
            color=C_AMBER,
            lw=2.1,
            marker="o",
            ms=3.5,
            markevery=mark_idx,
            label=r"Random $B A_0$",
            zorder=4,
        )
        (a1,) = ax1_r.plot(
            steps_l,
            bda_raw,
            color=C_TEAL,
            lw=2.3,
            marker="s",
            ms=3.5,
            markevery=mark_idx,
            label=r"Learned $B\Delta A$",
            zorder=4,
        )
        ax1_r.set_ylabel(ylabel_a, color=C_NAVY)
        ax1_r.set_ylim(0, ylim_a)
        ax1_r.set_yticks(yticks_a)
        ax1_r.spines["top"].set_visible(False)
        ax1_r.spines["left"].set_visible(False)
        ax1_r.spines["right"].set_visible(True)
        ax1_r.spines["right"].set_color("#334155")
        ax1_r.spines["right"].set_linewidth(1.0)
        ax1_r.tick_params(axis="y", colors="#334155")

        mid_x = 0.5 * (ref_step + 250)
        ax1_r.text(
            mid_x,
            ba0_end + 0.03 * ylim_a,
            f"+{ba0_pct}%\n({ba0_ref:.2f}" + r"$\to$" + f"{ba0_end:.2f})",
            color=C_AMBER_DARK,
            fontsize=6.5,
            fontweight="bold",
            ha="center",
            va="bottom",
            linespacing=1.15,
        )
        ax1_r.text(
            mid_x - (2 if ref_step == 200 else 6),
            bda_end + 0.03 * ylim_a,
            f"+{bda_pct}%\n({bda_ref:.2f}" + r"$\to$" + f"{bda_end:.2f})",
            color=C_TEAL_DARK,
            fontsize=6.5,
            fontweight="bold",
            ha="center",
            va="bottom",
            linespacing=1.15,
        )
        lines_a.extend([a2, a1])
        ax1_r.legend(
            lines_a,
            [ln.get_label() for ln in lines_a],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.19),
            ncol=2,
            fontsize=7.2,
        )

        # Panel B: per-block learned term (neutral dark right spine)
        lines_b = style_left(ax2, title_b)
        ax2_r = ax2.twinx()
        ax2_r.grid(False)
        (l1,) = ax2_r.plot(
            steps_l,
            mid_mlp,
            color=C_CORAL,
            lw=2.3,
            marker="o",
            ms=3.5,
            markevery=mark_idx,
            label="Middle MLPs (L12-23)",
            zorder=4,
        )
        (l2,) = ax2_r.plot(
            steps_l,
            late_mlp,
            color="#7F1D1D",
            lw=1.5,
            ls="--",
            alpha=0.8,
            label="Late MLPs (L24-35)",
            zorder=3,
        )
        (l3,) = ax2_r.plot(
            steps_l,
            early_mlp,
            color=C_PURPLE,
            lw=1.5,
            ls="-.",
            alpha=0.9,
            label="Early MLPs (L0-11)",
            zorder=3,
        )
        (l4,) = ax2_r.plot(
            steps_l, mid_attn, color=C_MUTED, lw=1.7, ls=":", label="Middle attn (L12-23)", zorder=3
        )
        ax2_r.set_ylabel(ylabel_b, color=C_NAVY)
        ax2_r.set_ylim(0, ylim_b)
        ax2_r.set_yticks(yticks_b)
        ax2_r.spines["top"].set_visible(False)
        ax2_r.spines["left"].set_visible(False)
        ax2_r.spines["right"].set_visible(True)
        ax2_r.spines["right"].set_color("#334155")
        ax2_r.spines["right"].set_linewidth(1.0)
        ax2_r.tick_params(axis="y", colors="#334155")
        lines_b.extend([l1, l2, l3, l4])
        ax2_r.legend(
            lines_b,
            [ln.get_label() for ln in lines_b],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.19),
            ncol=2,
            fontsize=7.0,
        )

        save_fig(fig, stem)

    build_one(
        run_key="post1_kk_r32_s1",
        rank=32,
        alpha_over_r=1.0,
        norm_a0=np.sqrt(32.0 / 3.0),
        ref_step=170,
        stem="figA1_r32_collapse_dynamics",
        title_a=r"A. $B A_0$ (+26%) hides faster $B \Delta A$ growth (+62%)",
        title_b="B. Rank-32 growth spreads across MLP blocks",
        ylim_a=3.75,
        yticks_a=[0.0, 0.9, 1.8, 2.7, 3.6],
        ylabel_a=r"Middle-MLP Product Bound ($\|\cdot\|_F$)",
        ylim_b=0.56,
        yticks_b=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        ylabel_b=r"Mean $(\alpha/r)\|B\|_F\|\Delta A\|_F$",
    )


def make_fig4(bundle: dict, vllm_evals: dict, pass_c_vllm: dict) -> None:
    """Figure 4: (A) Test-time edits to collapsed Step-250 adapters; (B) inference scaling cliff."""
    ev = bundle["evals"]
    ss = vllm_evals["swap_and_scale"]
    c2b = pass_c_vllm["c2_bonus"]

    def acc(key: str) -> float:
        return 100.0 * float(ev[key]["accuracy_by_bucket"]["overall"])

    r1, r32 = "post1_kk_r1_s1", "post1_kk_r32_s1"
    rows = [
        ("Pre-collapse healthy\n(Step 150 / 200)", 88.6, 90.2),
        ("Full collapsed adapter", 6.31, 15.5),
        (
            "Drop layers 24 to 35",
            acc(f"kk_{r1}_step_250_drop_layers_24_35_n1"),
            acc(f"kk_{r32}_step_250_drop_layers_24_35_n1"),
        ),
        (
            "Drop layers 12 to 23",
            acc(f"kk_{r1}_step_250_drop_layers_12_23_n1"),
            acc(f"kk_{r32}_step_250_drop_layers_12_23_n1"),
        ),
        (
            r"Keep only $B \Delta A$",
            acc(f"kk_{r1}_step_250_da_only_n1"),
            acc(f"kk_{r32}_step_250_da_only_n1"),
        ),
        (
            r"Keep only $B A_0$",
            acc(f"kk_{r1}_step_250_a0_only_n1"),
            acc(f"kk_{r32}_step_250_a0_only_n1"),
        ),
        (
            r"Remove only $\bar{x}$ from $\Delta A$",
            c2b["r1_st250_full_perp"]["overall"]["acc"] * 100.0,
            81.8,
        ),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.2, 4.25), gridspec_kw={"width_ratios": [1.15, 1.0]}, facecolor="white"
    )

    # Panel A: Horizontal bars for pre-collapse reference + 6 test-time edits at both ranks
    y = np.arange(len(rows))
    h = 0.36
    r1_vals = [r[1] for r in rows]
    r32_vals = [r[2] for r in rows]

    ax1.axhspan(-0.5, 0.5, color="#F8FAFC", alpha=0.95, zorder=0)
    ax1.axhline(0.5, color="#94A3B8", linestyle="--", linewidth=0.85, alpha=0.85, zorder=1)
    ax1.axhspan(5.5, 6.5, color="#EFF6FF", alpha=0.95, zorder=0)
    ax1.axhline(5.5, color=C_BLUE, linestyle=":", linewidth=0.9, alpha=0.65, zorder=1)
    b32 = ax1.barh(y - h / 2, r32_vals, height=h, color=C_NAVY, label="Rank-32 (Step 250; ref. Step 150)", zorder=3)
    b1 = ax1.barh(y + h / 2, r1_vals, height=h, color=C_BLUE, label="Rank-1 (Step 250; ref. Step 200)", zorder=3)
    b32[0].set_alpha(0.55)
    b1[0].set_alpha(0.55)

    for bar, v in zip(b32, r32_vals, strict=True):
        ax1.text(v + 1.1, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=7.1, color=C_NAVY)
    for bar, v in zip(b1, r1_vals, strict=True):
        ax1.text(v + 1.1, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=7.1, color=C_BLUE_DARK)

    from matplotlib.patches import Patch

    ax1.invert_yaxis()
    ax1.set_xlim(0, 108)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=7.8)
    ax1.set_xlabel("Within-2048 Validation Accuracy (%)")
    ax1.set_title("A. Removing one direction restores most accuracy", fontsize=8.7, pad=6)
    ax1.legend(
        handles=[
            Patch(facecolor=C_NAVY, label="Rank-32 (Step 250; ref. Step 150)"),
            Patch(facecolor=C_BLUE, label="Rank-1 (Step 250; ref. Step 200)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.48, -0.18),
        ncol=1,
        fontsize=7.1,
        framealpha=0.95,
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.grid(axis="y", visible=False)
    ax1.set_axisbelow(True)

    # Panel B: Inference-time scaling cliff (same palette & boxed callouts as other figures)
    scales = [0.40, 0.50, 0.60, 0.70, 0.85, 1.0]
    r1_acc = [81.87, 81.13, 74.00, 38.69, 7.75, 6.31]
    r32_acc = [77.06, 77.19, 72.62, 62.38, 35.75, 15.31]

    st200_scales = [0.50, 0.70, 1.00, 1.50]
    st200_acc = [
        ss["r1_st200_scale_0p5"]["overall"]["acc"] * 100,
        ss["r1_st200_scale_0p7"]["overall"]["acc"] * 100,
        88.25,
        ss["r1_st200_scale_1p5"]["overall"]["acc"] * 100,
    ]

    ax2.plot(
        st200_scales,
        st200_acc,
        marker="^",
        ms=5.0,
        lw=1.9,
        ls="--",
        color=C_SLATE,
        label="Rank-1 Step 200 (healthy)",
        zorder=4,
    )
    ax2.plot(scales, r1_acc, marker="o", ms=4.8, lw=2.1, color=C_BLUE, label="Rank-1 Step 250 (collapsed)", zorder=5)
    ax2.plot(scales, r32_acc, marker="s", ms=4.5, lw=2.0, color=C_NAVY, label="Rank-32 Step 250 (collapsed)", zorder=5)

    ax2.annotate(
        "1.5x healthy: 78.5%\n(no cliff)",
        xy=(1.50, 78.5),
        xytext=(1.30, 63.0),
        arrowprops={"arrowstyle": "->", "color": C_SLATE, "lw": 0.9},
        fontsize=6.6,
        ha="center",
        va="center",
        color=C_SLATE,
        bbox={"facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "pad": 1.3},
    )
    ax2.annotate(
        "0.7x: 38.7%",
        xy=(0.70, 38.7),
        xytext=(0.51, 28.0),
        arrowprops={"arrowstyle": "->", "color": C_BLUE_DARK, "lw": 0.9},
        fontsize=6.6,
        ha="center",
        va="center",
        color=C_NAVY,
        bbox={"facecolor": "white", "edgecolor": "#CBD5E1", "pad": 1.2, "alpha": 0.95},
    )

    ax2.set_xlim(0.35, 1.58)
    ax2.set_ylim(0, 102)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel(r"Inference-Time Adapter Scale ($\gamma$)")
    ax2.set_ylabel("Within-2048 Validation Accuracy (%)")
    ax2.set_title("B. Collapsed adapters recover only when cut roughly in half", fontsize=8.4, pad=6)
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.36), fontsize=6.7, framealpha=0.95)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig4_collapse_edits")


def make_figA3(stages: dict) -> None:
    """Figure A3: training-rollout error split around collapse (256 rollouts per sampled step)."""
    panels = [
        ("r32_1e4", r"A. $r=32$, 1e-4", (209, 55.0), (234, 62.0)),
        ("r1_3e5", r"B. $r=1$, 3e-5", (221, 25.5), (229, 88.0)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.3), sharey=True)
    for ax, (key, title, s1, s2) in zip(axes, panels, strict=True):
        pts = sorted((int(k), v) for k, v in stages[key].items() if 150 <= int(k) <= 250)
        xs = [p[0] for p in pts]
        ax.plot(xs, [p[1]["clean"] for p in pts], "-o", ms=3.8, lw=2.0, color=C_OCHRE, label="Finished, wrong answer")
        ax.plot(xs, [p[1]["cap"] for p in pts], "-s", ms=3.8, lw=2.0, color=C_CORAL, label="Hit 2048-token cap")
        ax.text(*s1, "Stage 1", color=C_OCHRE_DARK, ha="center", fontsize=8.6, weight="bold")
        ax.text(*s2, "Stage 2", color=C_CORAL, ha="center", fontsize=8.6, weight="bold")
        ax.set_xlim(146, 252)
        ax.set_ylim(-2, 102)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_xticks([150, 175, 200, 225, 250])
        ax.tick_params(labelleft=True)
        ax.set_xlabel("Training step")
        ax.set_title(title, fontsize=9.3, pad=6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Share of Training Rollouts (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=2, fontsize=7.8)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=1.6)
    save_fig(fig, "figA3_training_rollout_errors")


def make_figE1(bundle: dict) -> None:
    """Figure E1: 250-step 2x2 Step-0 initialization ablation (r=1 and r=32 vs Full-FT)."""
    runs = bundle["runs"]

    def get_val(name: str, max_step: int = 250) -> tuple[list[int], list[float]]:
        pts = sorted(
            (int(k), float(v) * 100.0)
            for k, v in runs[name]["val_200"].items()
            if int(k) <= max_step
        )
        return [p[0] for p in pts], [p[1] for p in pts]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)

    for name, label, color, ls, lw, alpha, ms, zo in [
        ("post2_kk_r1_atten0p1_s1", "0.1x Kaiming (equal LR)", C_SLATE, ":", 1.6, 0.80, 0.0, 2),
        ("post1_kk_r1_s1", "1.0x Kaiming (default)", C_CORAL, "-", 1.65, 0.85, 0.0, 3),
        ("post2_kk_r1_pglora0p1_s1", "0.1x PG-LoRA (equal LR)", C_BLUE, "-", 2.45, 1.0, 3.6, 5),
    ]:
        xs, ys = get_val(name, 250)
        if ms > 0:
            ax1.plot(xs, ys, label=label, color=color, ls=ls, lw=lw, alpha=alpha, marker="o", ms=ms, zorder=zo)
        else:
            ax1.plot(xs, ys, label=label, color=color, ls=ls, lw=lw, alpha=alpha, zorder=zo)
            ax1.plot(xs[-1], ys[-1], marker="o", ms=4.2, color=color, alpha=alpha, zorder=zo + 1)

    ax1.annotate(
        "+21.0 pp vs. 1.0x Kaiming",
        xy=(50, 78.5),
        xytext=(66, 92.5),
        arrowprops={"arrowstyle": "->", "color": C_BLUE_DARK, "lw": 1.0},
        fontsize=7.2,
        color=C_BLUE_DARK,
        bbox={"facecolor": "#EFF6FF", "edgecolor": C_BLUE, "pad": 1.5},
    )
    ax1.set_xlim(0, 260)
    ax1.set_ylim(0, 104)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel(r"Training Step (Dr. GRPO, $\beta = 0$)")
    ax1.set_ylabel("Within-2048 Validation Accuracy (avg@1, %)")
    ax1.set_title("A. Rank-1: PG-LoRA removes the early cold start", fontsize=9.1, pad=6)
    ax1.legend(loc="lower left", fontsize=7.5)
    ax1.set_axisbelow(True)

    for name, label, color, ls, lw, alpha, ms, zo in [
        ("post2_kk_fullft_lr2e6_s1", "Full-FT (2e-6)", C_NAVY, "--", 1.4, 0.65, 0.0, 2),
        ("post2_kk_r32_atten0p1_s1", "0.1x Kaiming (equal LR)", C_SLATE, ":", 1.6, 0.80, 0.0, 3),
        ("post1_kk_r32_s1", "1.0x Kaiming (default)", C_CORAL, "-", 1.65, 0.85, 0.0, 4),
        ("post2_kk_r32_pglora0p1_s1", "0.1x PG-LoRA (equal LR)", C_BLUE, "-", 2.45, 1.0, 3.6, 5),
    ]:
        xs, ys = get_val(name, 250)
        if ms > 0:
            ax2.plot(xs, ys, label=label, color=color, ls=ls, lw=lw, alpha=alpha, marker="o", ms=ms, zorder=zo)
        else:
            ax2.plot(xs, ys, label=label, color=color, ls=ls, lw=lw, alpha=alpha, zorder=zo)
            if name == "post2_kk_r32_atten0p1_s1":
                ax2.plot(xs[-1], ys[-1], marker="X", ms=5.4, color=color, alpha=0.95, zorder=zo + 2)
                ax2.annotate(
                    "stopped",
                    xy=(xs[-1], ys[-1]),
                    xytext=(xs[-1] + 10, ys[-1] - 11),
                    fontsize=6.5,
                    color=C_SLATE,
                    arrowprops={"arrowstyle": "-", "color": C_SLATE, "lw": 0.7},
                    zorder=zo + 2,
                )
            else:
                ax2.plot(xs[-1], ys[-1], marker="o", ms=4.2, color=color, alpha=alpha, zorder=zo + 1)

    ax2.set_xlim(0, 260)
    ax2.tick_params(labelleft=True)
    ax2.set_xlabel(r"Training Step (Dr. GRPO, $\beta = 0$)")
    ax2.set_title("B. Rank-32: 0.1x Kaiming fails; 0.1x PG-LoRA holds to Step 250", fontsize=8.5, pad=6)
    ax2.legend(loc="lower left", fontsize=7.4)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "figE1_2x2_init_250")


def make_fig7(bundle: dict, rollout_cache: dict, pass_c_vllm: dict) -> None:
    """Figure 7 (survival and @4096 accuracy by puzzle size) and Figure A2 (stable rank)."""
    runs = bundle["runs"]
    dyn = rollout_cache["eval_dynamics"]
    kr_srank_ext = {int(k): float(v) for k, v in rollout_cache["kaiming_rev_srank"].items()}
    c3 = pass_c_vllm["c3_tok4096"]

    def stitch(
        legs: list[tuple[str, int]], key: str, subfield: str | None = None
    ) -> tuple[list[int], list[float]]:
        pts: dict[int, float] = {}
        for i, (run, offset) in enumerate(legs):
            if run not in runs:
                continue
            for k, v in runs[run][key].items():
                if i > 0 and int(k) == 0:
                    continue
                pts[offset + int(k)] = float(v[subfield]) if subfield else float(v) * 100.0
        xs = sorted(pts)
        return xs, [pts[s] for s in xs]

    pg_rev = [
        ("post2_kk_r32_pglora1p0_revloraplus_adamw_s1", 0),
        ("post2_kk_r32_pglora1p0_revloraplus_adamw_cont250_s1", 250),
        ("post2_kk_r32_pglora1p0_revloraplus_adamw_cont400_s1", 400),
    ]
    kaiming_rev = [("post2_kk_r32_kaiming_revloraplus_adamw_s1", 0)]
    pg_eq = [("post2_kk_r32_pglora1p0_lr3e5_s1", 0)]
    pg_0p1 = [("post2_kk_r32_pglora0p1_s1", 0), ("post2_kk_r32_pglora0p1_cont250_s1", 250)]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.2, 3.85), gridspec_kw={"width_ratios": [1.32, 1.0]}, facecolor="white"
    )

    # Panel A: Steps 0-500 validation accuracy (3 main-text recipes only)
    for legs, label, color, ls, lw, alpha, ms, zo in [
        (pg_eq, "PG-LoRA (equal LR, 3e-5)", C_MAGENTA, "--", 1.75, 0.90, 0.0, 3),
        (pg_rev, "PG-LoRA (decoupled LR)", C_GREEN, "-", 2.45, 1.0, 3.3, 5),
    ]:
        xs, ys = stitch(legs, "val_200")
        if ms > 0:
            ax1.plot(xs, ys, label=label, color=color, ls=ls, lw=lw, alpha=alpha, marker="o", ms=ms, zorder=zo)
        else:
            ax1.plot(xs, ys, label=label, color=color, ls=ls, lw=lw, alpha=alpha, zorder=zo)
            ax1.plot(xs[-1], ys[-1], marker="o", ms=4.2, color=color, alpha=alpha, zorder=zo + 1)

    # Box 2 Kaiming (decoupled LR) Steps 0-500 (from rollout_cache eval_dynamics)
    kr_pts = sorted((int(k), float(v["acc"])) for k, v in dyn["kaiming_rev"].items())
    ax1.plot(
        [p[0] for p in kr_pts],
        [p[1] for p in kr_pts],
        label=r"Kaiming (decoupled LR, random $A_0$)",
        color=C_PURPLE,
        ls="-",
        lw=2.1,
        alpha=0.92,
        marker="s",
        ms=3.1,
        zorder=4,
    )
    ax1.axhline(
        94.0, color=C_NAVY, ls="--", lw=1.1, alpha=0.55, label="Full-FT peak (94.0%, Step 200)"
    )
    for rstep in (250, 400):
        ax1.axvline(rstep, color=C_SLATE, ls=":", lw=0.85, alpha=0.55, zorder=1)
    ax1.text(254, 102.5, "Adam\nrestart", fontsize=5.9, color=C_SLATE, ha="left", va="top")
    ax1.text(404, 102.5, "Adam\nrestart", fontsize=5.9, color=C_SLATE, ha="left", va="top")
    ax1.annotate(
        "Kaiming (decoupled LR)\n16.0% → 7.5% val",
        xy=(475, 16.0),
        xytext=(375, 29.0),
        arrowprops={"arrowstyle": "->", "color": C_PURPLE, "lw": 1.0},
        fontsize=6.8,
        color=C_PURPLE,
        ha="center",
        bbox={"facecolor": "#F5F3FF", "edgecolor": C_PURPLE, "pad": 1.4},
    )

    ax1.set_xlim(0, 514)
    ax1.set_ylim(0, 104)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel(r"Training Step (Dr. GRPO, $\beta = 0$)")
    ax1.set_ylabel("Within-2048 Val Acc (avg@1, %)")
    ax1.set_title(
        r"A. Same LRs, different $A_0$: PG-LoRA holds, Kaiming collapses",
        fontsize=8.7,
        pad=6,
    )
    ax1.legend(loc="lower left", ncol=1, fontsize=6.6, framealpha=0.94)
    ax1.set_axisbelow(True)

    # Also export standalone single-panel Figure 7 for Section 6
    fig_s6, ax_s6 = plt.subplots(figsize=(7.8, 3.65), facecolor="white")
    kai_def = [("post1_kk_r32_s1", 0)]
    for legs, label, color, ls, lw, alpha, ms, zo in [
        (kai_def, "Kaiming (default, 1e-4)", C_CORAL, "--", 1.75, 0.85, 0.0, 2),
        (pg_eq, "PG-LoRA (equal LR, 3e-5)", C_GREEN, "--", 1.75, 0.58, 0.0, 3),
        (pg_rev, "PG-LoRA (decoupled LR)", C_GREEN, "-", 2.5, 1.0, 3.4, 5),
    ]:
        xs, ys = stitch(legs, "val_200")
        if ms > 0:
            ax_s6.plot(xs, ys, label=label, color=color, ls=ls, lw=lw, alpha=alpha, marker="o", ms=ms, zorder=zo)
        else:
            ax_s6.plot(xs, ys, label=label, color=color, ls=ls, lw=lw, alpha=alpha, zorder=zo)
            ax_s6.plot(xs[-1], ys[-1], marker="o", ms=4.2, color=color, alpha=min(1.0, alpha + 0.25), zorder=zo + 1)
    ax_s6.plot(
        [p[0] for p in kr_pts],
        [p[1] for p in kr_pts],
        label=r"Kaiming (decoupled LR, random $A_0$)",
        color=C_PURPLE,
        ls="-",
        lw=2.15,
        alpha=0.92,
        marker="s",
        ms=3.2,
        zorder=4,
    )
    ax_s6.axhline(
        94.0,
        color=C_NAVY,
        ls=":",
        lw=1.1,
        alpha=0.55,
        label="Full-FT peak (94.0%, Step 200)",
    )
    ax_s6.annotate(
        "PG-LoRA equal LR\novershoots (60.5%)",
        xy=(250, 60.5),
        xytext=(272, 56.0),
        arrowprops={"arrowstyle": "->", "color": C_GREEN_DARK, "lw": 0.9},
        fontsize=6.8,
        color=C_GREEN_DARK,
        ha="left",
        va="center",
        bbox={"facecolor": "#F0FDF4", "edgecolor": C_GREEN, "pad": 1.3},
    )
    ax_s6.annotate(
        "default Kaiming\ncrashes (20.0%)",
        xy=(250, 20.0),
        xytext=(272, 20.0),
        arrowprops={"arrowstyle": "->", "color": C_CORAL, "lw": 0.9},
        fontsize=6.8,
        color=C_CORAL,
        ha="left",
        va="center",
        bbox={"facecolor": "#FFF1F2", "edgecolor": C_CORAL, "pad": 1.3},
    )
    ax_s6.annotate(
        "decoupled Kaiming\ncrashes (7.5%)",
        xy=(500, 7.5),
        xytext=(412, 24.0),
        arrowprops={"arrowstyle": "->", "color": C_PURPLE, "lw": 0.95},
        fontsize=6.8,
        color=C_PURPLE,
        ha="center",
        va="center",
        bbox={"facecolor": "#F5F3FF", "edgecolor": C_PURPLE, "pad": 1.3},
    )
    ax_s6.set_xlim(0, 518)
    ax_s6.set_ylim(0, 105)
    ax_s6.set_yticks([0, 20, 40, 60, 80, 100])
    ax_s6.set_xlabel(r"Training Step (Dr. GRPO, $\beta = 0$, single seed)")
    ax_s6.set_ylabel("Within-2048 Val Acc (avg@1, %)")
    ax_s6.set_title(
        "Decoupled PG-LoRA holds to Step 500 while default and matched Kaiming crash",
        fontsize=8.9,
        pad=7,
    )
    ax_s6.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.18),
        ncol=3,
        fontsize=6.9,
        framealpha=0.95,
        columnspacing=1.0,
    )
    ax_s6.set_axisbelow(True)
    fig_s6.tight_layout()
    save_fig(fig_s6, "fig7_long_horizon_curves")

    # Panel B: 4096-token test accuracy by puzzle size (3-8 people, 7-8 shaded OOD)
    buckets = ["n=3", "n=4", "n=5", "n=6", "n=7_ood", "n=8_ood"]
    sizes = np.array([3, 4, 5, 6, 7, 8])

    def by_size(key: str) -> list[float]:
        bd = c3[key]["by_difficulty"]
        return [float(bd[b]["acc"]) * 100.0 for b in buckets]

    ax2.axvspan(6.5, 9.05, color="#F1F5F9", alpha=0.9, zorder=0)
    ax2.axvline(6.5, color=C_MUTED, ls=":", lw=1.0, zorder=1)
    ax2.text(7.75, 71.2, "OOD sizes", ha="center", va="bottom", fontsize=6.9, color=C_SLATE, style="italic")

    # Matched Step-250 pair FIRST in legend (thick with markers + 1-SE binomial error bars through markers at n=8)
    pg_y = by_size("kk_full_pgrev_st250_4096")
    kr_y = by_size("kk_full_kaiming_rev_st250_4096")
    ax2.plot(
        sizes,
        pg_y,
        color=C_GREEN,
        lw=2.4,
        marker="o",
        ms=4.2,
        label="PG-LoRA (decoupled LR, St 250)",
        zorder=5,
    )
    ax2.plot(
        sizes,
        kr_y,
        color=C_PURPLE,
        lw=2.1,
        marker="s",
        ms=3.8,
        label="Kaiming (decoupled LR, St 250)",
        zorder=4,
    )
    # Background family lines (thin, semi-transparent)
    for i, k in enumerate(["kk_full_pgrev_st500_4096", "kk_full_pg0p1_st250_4096"]):
        ax2.plot(
            sizes,
            by_size(k),
            color=C_GREEN,
            lw=1.15,
            alpha=0.45,
            label="Other PG-LoRA ckpts (2)" if i == 0 else None,
            zorder=2,
        )
    for i, k in enumerate(["kk_full_r1_st200_4096", "kk_full_lr3e5_st350_4096", "kk_full_lr1e4_st150_4096"]):
        ax2.plot(
            sizes,
            by_size(k),
            color=C_PURPLE,
            lw=1.05,
            alpha=0.38,
            label="Other Kaiming runs (3)" if i == 0 else None,
            zorder=2,
        )

    # 1-SE binomial error bars directly through the n=8 markers (N=100 puzzles)
    for val, col in [(pg_y[-1], C_GREEN_DARK), (kr_y[-1], C_PURPLE)]:
        se = float(np.sqrt((val / 100.0) * (1.0 - val / 100.0) / 100.0) * 100.0)
        ax2.errorbar(8.0, val, yerr=se, fmt="none", ecolor=col, elinewidth=1.15, capsize=2.8, zorder=6)

    # +12 pp bracket cleanly to the right of x=8
    ax2.annotate(
        "",
        xy=(8.18, pg_y[-1] - 0.5),
        xytext=(8.18, kr_y[-1] + 0.5),
        arrowprops={"arrowstyle": "<->", "color": C_GREEN_DARK, "lw": 1.1},
        zorder=6,
    )
    ax2.text(
        8.26,
        0.5 * (pg_y[-1] + kr_y[-1]),
        "+12 pp",
        ha="left",
        va="center",
        fontsize=6.9,
        color=C_GREEN_DARK,
        bbox={"facecolor": "#F0FDF4", "edgecolor": C_GREEN, "pad": 1.1},
        zorder=7,
    )

    ax2.set_xlim(2.75, 9.05)
    ax2.set_ylim(70, 103)
    ax2.set_xticks(sizes)
    ax2.set_yticks([70, 80, 90, 100])
    ax2.set_xlabel("Puzzle Size (Number of People)")
    ax2.set_ylabel("Test Accuracy @ 4096 Tokens (%)")
    ax2.set_title("B. Aligned $A_0$ widens the gap on harder puzzles", fontsize=8.7, pad=6)
    ax2.legend(loc="lower left", fontsize=6.5)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "figE2_long_horizon_500")

    # Appendix A2: L12-23 down_proj stable rank through Step 500
    fig_sr, ax3 = plt.subplots(figsize=(6.4, 3.3), facecolor="white")
    for legs, label, color, ls, lw, alpha, zo in [
        ([("post2_kk_r32_atten0p1_s1", 0)], "0.1x Kaiming", C_SLATE, ":", 1.6, 0.78, 2),
        (pg_0p1, "0.1x PG-LoRA", C_BLUE, "-", 1.6, 0.82, 3),
        (pg_rev, "PG-LoRA (decoupled LR)", C_GREEN, "-", 2.45, 1.0, 5),
    ]:
        xs, ys = stitch(legs, "lora_l12_23_down", "srank")
        ax3.plot(xs, ys, label=label, color=color, ls=ls, lw=lw, alpha=alpha, zorder=zo)

    kr_xs0, kr_ys0 = stitch(kaiming_rev, "lora_l12_23_down", "srank")
    kr_all = dict(zip(kr_xs0, kr_ys0, strict=True))
    kr_all.update(kr_srank_ext)
    kr_xs = sorted(kr_all)
    ax3.plot(
        kr_xs,
        [kr_all[s] for s in kr_xs],
        label="Kaiming (decoupled LR)",
        color=C_PURPLE,
        ls="-",
        lw=1.8,
        alpha=0.90,
        zorder=4,
    )

    ax3.set_xlim(0, 512)
    ax3.set_ylim(0.5, 10.2)
    ax3.set_yticks([2, 4, 6, 8, 10])
    ax3.set_xlabel("Training Step")
    ax3.set_ylabel("L12-23 down_proj Stable Rank")
    ax3.set_title("PG-LoRA (decoupled LR) settles at higher stable rank", fontsize=9.0, pad=6)
    ax3.legend(loc="upper right", fontsize=7.4)
    ax3.set_axisbelow(True)
    fig_sr.tight_layout()
    save_fig(fig_sr, "figA2_stable_rank")


def make_fig5(bundle: dict, pass_c_vllm: dict, pglora_xbar: dict) -> None:
    """Figure 6: (A) Surgery flip (random A_0 vs PG-LoRA); (B) probing x-bar inside PG-LoRA's A_0."""
    ev, runs = bundle["evals"], bundle["runs"]
    c2m = pass_c_vllm["c2_mech"]
    px = pglora_xbar["evals"]

    def acc(key: str) -> float:
        return 100.0 * float(ev[key]["accuracy_by_bucket"]["overall"])

    def val(run: str, step: int) -> float:
        return 100.0 * float(runs[run]["val_200"][str(step)])

    kai_rev = "post2_kk_r32_kaiming_revloraplus_adamw_s1"
    pg_r32 = "post2_kk_r32_pglora1p0_revloraplus_adamw_s1"

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.2, 3.85), gridspec_kw={"width_ratios": [1.18, 1.0]}, facecolor="white"
    )

    # Panel A: 3-group surgery bars (matched decoupled-LR pair at St 200 + PG-LoRA St 500)
    groups = [
        (
            "r=32 Kaiming\nSt 200",
            val(kai_rev, 200),
            acc(f"kk_{kai_rev}_step_200_a0_only_n1"),
            acc(f"kk_{kai_rev}_step_200_da_only_n1"),
        ),
        (
            "r=32 PG-LoRA\nSt 200",
            val(pg_r32, 200),
            acc(f"kk_{pg_r32}_step_200_a0_only_n1"),
            acc(f"kk_{pg_r32}_step_200_da_only_n1"),
        ),
        (
            "r=32 PG-LoRA\nSt 500",
            c2m["pgrev_st500_full"]["overall"]["acc"] * 100.0,
            c2m["pgrev_st500_a0_only"]["overall"]["acc"] * 100.0,
            c2m["pgrev_st500_da_only"]["overall"]["acc"] * 100.0,
        ),
    ]
    labels = [g[0] for g in groups]
    full_vals, a0_vals, da_vals = ([g[i] for g in groups] for i in (1, 2, 3))
    base_val, _ = kk_step0_val(runs)

    x = np.arange(len(labels))
    w = 0.25
    ax1.axvspan(-0.46, 1.46, color="#F1F5F9", alpha=0.95, zorder=0)
    ax1.text(
        0.5,
        111.5,
        "matched LR pair (only $A_0$ differs)",
        ha="center",
        va="top",
        fontsize=6.8,
        color=C_SLATE,
        style="italic",
        bbox={"facecolor": "white", "edgecolor": "#CBD5E1", "pad": 1.2},
    )
    b1 = ax1.bar(x - w, full_vals, width=w, color=C_NAVY, label=r"Full $B(A_0 + \Delta A)$")
    b2 = ax1.bar(x, a0_vals, width=w, color=C_AMBER, label=r"$B A_0$ alone")
    b3 = ax1.bar(x + w, da_vals, width=w, color=C_TEAL, label=r"$B \Delta A$ alone")

    ax1.axhline(
        base_val,
        color=C_SLATE,
        ls="--",
        lw=1.0,
        alpha=0.85,
        label=f"Step-0 ({base_val:.1f}%)",
    )
    ax1.axvline(0.5, color=C_MUTED, ls=":", lw=1.1)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.3,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                color=C_NAVY,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylim(0, 114)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Within-2048 Validation Accuracy (%)")
    ax1.set_title(r"A. Changing only $A_0$ flips which half carries learning", fontsize=8.4, pad=6)
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, framealpha=0.95, fontsize=6.9
    )
    ax1.grid(axis="x", visible=False)
    ax1.set_axisbelow(True)

    # Panel B: Probing x-bar inside PG-LoRA's A_0 at Step 200 (avg@2)
    probe_rows = [
        (r"$B A_0$ intact", px["pg_st200_a0_only"]["overall"]["acc"] * 100.0, C_AMBER),
        ("Remove random dir\n(matched norm)", px["pg_st200_a0_ctrl"]["overall"]["acc"] * 100.0, C_SLATE),
        (r"Remove $\bar{x}$ from $A_0$", px["pg_st200_a0_noxbar"]["overall"]["acc"] * 100.0, C_BLUE),
        (r"Keep only $\bar{x}$ in $A_0$", px["pg_st200_a0_xbaronly"]["overall"]["acc"] * 100.0, "#93C5FD"),
    ]
    py = np.arange(len(probe_rows))
    pvals = [r[1] for r in probe_rows]
    pcols = [r[2] for r in probe_rows]

    bars_b = ax2.barh(py, pvals, height=0.52, color=pcols, edgecolor="white", linewidth=0.7, zorder=3)
    ax2.axvline(base_val, color=C_SLATE, ls="--", lw=1.0, alpha=0.85, zorder=2)
    ax2.text(
        base_val + 1.2,
        3.42,
        f"Step-0 ({base_val:.1f}%)",
        ha="left",
        va="bottom",
        fontsize=6.6,
        color=C_SLATE,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
    )

    for bar, v in zip(bars_b, pvals, strict=True):
        ax2.text(
            v + 1.4,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.1f}%",
            va="center",
            fontsize=7.3,
            color="#0F172A",
        )

    ax2.invert_yaxis()
    ax2.set_xlim(0, 108)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_yticks(py)
    ax2.set_yticklabels([r[0] for r in probe_rows], fontsize=7.6)
    ax2.set_xlabel("Within-2048 Validation Accuracy (%)")
    ax2.set_title(r"B. Removing $\bar{x}$ from PG-LoRA's $A_0$ costs 15.0 pp", fontsize=8.4, pad=6)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.grid(axis="y", visible=False)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig5_pglora_reversal")


def make_xbar_energy_alignment(geom_audit: dict) -> None:
    """Section 4 figure: base-model input energy split and r=1 Delta A alignment (L12-23 up/gate)."""
    kk_up = geom_audit["input_moments"]["kk"]["l12_23_up_proj"]
    math_up = geom_audit["input_moments"]["math"]["l12_23_up_proj"]

    kk_mean = 100.0 * kk_up["mean_energy_frac"]["mean"]
    kk_top1_tot = 100.0 * kk_up["cent_top1_frac"]["mean"] * (1.0 - kk_up["mean_energy_frac"]["mean"])
    kk_rest = 100.0 - kk_mean - kk_top1_tot

    math_mean = 100.0 * math_up["mean_energy_frac"]["mean"]
    math_top1_tot = (
        100.0 * math_up["cent_top1_frac"]["mean"] * (1.0 - math_up["mean_energy_frac"]["mean"])
    )
    math_rest = 100.0 - math_mean - math_top1_tot

    def upgate(run: dict, key: str) -> float:
        return 0.5 * (run["l12_23_up_proj"][key]["mean"] + run["l12_23_gate_proj"][key]["mean"])

    kk_run = geom_audit["pc_alignment"]["kk"]["kk_r1_st200_da"]
    math_run = geom_audit["pc_alignment"]["math"]["math_r1_st200_da"]
    kk_cos_xbar, kk_cos_pc1 = upgate(kk_run, "cap_xbar"), upgate(kk_run, "cap_cent_pc1")
    math_cos_xbar, math_cos_pc1 = upgate(math_run, "cap_xbar"), upgate(math_run, "cap_cent_pc1")

    c_light = "#E2E8F0"
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.2, 2.75), gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.34}
    )

    y_pos = np.array([1.0, 0.0])
    means = np.array([kk_mean, math_mean])
    top1s = np.array([kk_top1_tot, math_top1_tot])
    rests = np.array([kk_rest, math_rest])
    h = 0.50

    ax1.barh(
        y_pos,
        means,
        height=h,
        color=C_BLUE,
        edgecolor="white",
        linewidth=0.8,
        label=r"Mean input $\bar{x}$",
    )
    ax1.barh(
        y_pos,
        top1s,
        left=means,
        height=h,
        color=C_SLATE,
        edgecolor="white",
        linewidth=0.8,
        label="Top varying dir (SVD)",
    )
    ax1.barh(
        y_pos,
        rests,
        left=means + top1s,
        height=h,
        color=c_light,
        edgecolor="#CBD5E1",
        linewidth=0.6,
        label="Remaining variation",
    )

    for y, m, t, r in zip(y_pos, means, top1s, rests):
        ax1.text(m / 2.0, y, f"{m:.1f}%", ha="center", va="center", color="white", fontsize=8.0)
        ax1.text(
            m + t + r / 2.0,
            y,
            f"{r:.1f}%",
            ha="center",
            va="center",
            color="#334155",
            fontsize=8.0,
        )
        ax1.annotate(
            f"{t:.1f}%",
            xy=(m + t / 2.0, y + h / 2.0),
            xytext=(m + t / 2.0 + 3.5, y + h / 2.0 + 0.14),
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=C_SLATE,
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.7, shrinkA=0, shrinkB=0),
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(["K&K\n(L12-23 up/gate)", "MATH\n(L12-23 up/gate)"])
    ax1.set_xlim(0, 100)
    ax1.set_ylim(-0.48, 1.58)
    ax1.set_xlabel("Share of total input energy (%)")
    ax1.set_title(r"A. $\bar{x}$ outweighs the top varying direction", loc="left", pad=8)
    ax1.grid(axis="y", visible=False)
    ax1.set_axisbelow(True)

    x_pos = np.array([0.0, 1.0])
    w = 0.32
    b1 = ax2.bar(
        x_pos - w / 2.0,
        [kk_cos_xbar, math_cos_xbar],
        width=w,
        color=C_BLUE,
        edgecolor="white",
        linewidth=0.7,
        label=r"Mean input $\bar{x}$",
    )
    b2 = ax2.bar(
        x_pos + w / 2.0,
        [kk_cos_pc1, math_cos_pc1],
        width=w,
        color=C_SLATE,
        edgecolor="white",
        linewidth=0.7,
        label="Top varying dir (SVD)",
    )

    for bar in list(b1) + list(b2):
        v = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.018,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#0F172A",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6),
        )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["K&K\n(L12-23 up/gate)", "MATH\n(L12-23 up/gate)"])
    ax2.set_ylim(0, 0.72)
    ax2.set_ylabel(r"Mean $|\cos|$ with $\Delta A$ ($r=1$)")
    ax2.set_title(r"B. $\Delta A$ aligns with $\bar{x}$ on K&K, not on MATH", loc="left", pad=8)
    ax2.grid(axis="x", visible=False)
    ax2.set_axisbelow(True)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.02),
        ncol=3,
        handlelength=1.2,
        columnspacing=1.4,
    )
    fig.subplots_adjust(left=0.14, right=0.98, top=0.84, bottom=0.28)
    save_fig(fig, "xbar_energy_alignment")


def main() -> None:
    bundle = json.loads(BUNDLE.read_text())
    pass_c_geom = json.loads(PASS_C_GEOM.read_text())
    vllm_evals = json.loads(VLLM_EVALS.read_text())
    pass_c_vllm = json.loads(PASS_C_VLLM.read_text())
    pass_d_vllm = json.loads(PASS_D_VLLM.read_text())
    geom_audit = json.loads(GEOM_AUDIT.read_text())
    rollout_cache = json.loads(ROLLOUT_CACHE.read_text())
    pglora_xbar = json.loads(PGLORA_XBAR.read_text())

    make_fig1(bundle, vllm_evals)
    make_fig2(bundle, pass_c_vllm, pass_d_vllm, geom_audit)
    make_xbar_energy_alignment(geom_audit)
    make_fig3(bundle)
    make_figA1(bundle)
    make_fig4(bundle, vllm_evals, pass_c_vllm)
    make_fig5(bundle, pass_c_vllm, pglora_xbar)
    make_fig7(bundle, rollout_cache, pass_c_vllm)
    make_figE1(bundle)
    make_figA3(json.loads(TRAIN_ROLLOUTS.read_text()))


if __name__ == "__main__":
    main()
