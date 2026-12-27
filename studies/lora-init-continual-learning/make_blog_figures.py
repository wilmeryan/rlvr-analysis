#!/usr/bin/env python3
"""Generate 3 crisp, collegial, publication-grade blog figures (PNG + SVG) audited by Claude Opus 5.6."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#1a1a1a",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

SHORT_TOPIC = {
    "award_recipient": "Award",
    "competition_venue": "Venue",
    "event_date": "Date",
    "final_score": "Score",
    "gold_medal_count": "Medals",
    "host_city": "Host city",
    "individual_winner": "Individual",
    "record_measurement": "Record",
    "tournament_winner": "Tournament",
    "winning_time": "Time",
}


def save_both(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "svg"):
        out = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.16)
    print(f"[OK] Saved {OUT_DIR / (stem + '.png')} (+ .svg)")


def make_fig1(talkie: dict) -> None:
    p1 = talkie["part1_exact_philox_da"]
    fact_ids = p1["fact_ids"]
    relations = p1["relations"]
    lm = p1["late_mlps_L30_39"]
    M_full = np.array(lm["full_subspace"], dtype=float)
    M_da = np.array(lm["da_subspace"], dtype=float)

    counts = {r: relations.count(r) for r in set(relations)}
    order = sorted(range(len(fact_ids)), key=lambda i: (-counts[relations[i]], relations[i], fact_ids[i]))
    ord_rels = [relations[i] for i in order]

    seen: dict[str, int] = {}
    tick_labels = []
    for r in ord_rels:
        seen[r] = seen.get(r, 0) + 1
        base = SHORT_TOPIC.get(r, r)
        tick_labels.append(f"{base} {seen[r]}" if counts[r] > 1 else base)

    M_full_ord = M_full[np.ix_(order, order)].copy()
    M_da_ord = M_da[np.ix_(order, order)].copy()
    np.fill_diagonal(M_full_ord, np.nan)
    np.fill_diagonal(M_da_ord, np.nan)

    same_f, diff_f, same_d, diff_d = [], [], [], []
    n = len(order)
    for i in range(n):
        for j in range(i + 1, n):
            if ord_rels[i] == ord_rels[j]:
                same_f.append(M_full_ord[i, j])
                same_d.append(M_da_ord[i, j])
            else:
                diff_f.append(M_full_ord[i, j])
                diff_d.append(M_da_ord[i, j])

    boundaries = []
    idx = 0
    while idx < n:
        r = ord_rels[idx]
        j = idx
        while j < n and ord_rels[j] == r:
            j += 1
        if j - idx >= 2:
            boundaries.append((idx, j))
        idx = j

    cmap = plt.cm.magma_r.copy()
    cmap.set_bad(color="#ececec")

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.7), gridspec_kw={"wspace": 0.27})
    vmax = 0.11

    panels = [
        (
            axes[0],
            M_full_ord,
            "Full A  (A = A₀ + ΔA)\n"
            f"Same topic: {np.mean(same_f):.4f} (1.1x chance)\n"
            f"Different topic: {np.mean(diff_f):.4f} (1.0x chance)",
        ),
        (
            axes[1],
            M_da_ord,
            "Update alone  (ΔA = A − A₀)\n"
            f"Same topic: {np.mean(same_d):.4f} (26x chance)\n"
            f"Different topic: {np.mean(diff_d):.4f} (12x chance)",
        ),
    ]

    for ax, mat, title in panels:
        im = ax.imshow(mat, vmin=0.0, vmax=vmax, cmap=cmap, interpolation="nearest", aspect="equal")
        ax.set_title(title, fontsize=9.8, pad=8, linespacing=1.35)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(tick_labels, rotation=90, fontsize=8.8)
        ax.set_yticklabels(tick_labels, fontsize=8.8)
        ax.set_xlabel("Fact adapter j (grouped by topic)", fontsize=9.2, labelpad=6)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        for s, e in boundaries:
            rect = plt.Rectangle((s - 0.5, s - 0.5), e - s, e - s, fill=False, edgecolor="#0ea5e9", linewidth=1.4)
            ax.add_patch(rect)

    axes[0].set_ylabel("Fact adapter i (grouped by topic)", fontsize=9.2, labelpad=6)

    # Match colorbar height exactly to the heatmap boxes
    fig.canvas.draw()
    pos1 = axes[1].get_position()
    cax = fig.add_axes([pos1.x1 + 0.018, pos1.y0, 0.018, pos1.height])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Pairwise subspace overlap  (mean cos² θ; higher = more overlap)", fontsize=9.0, labelpad=18)
    chance = 0.0025
    cbar.ax.axhline(chance, color="#0ea5e9", linewidth=2.2)
    cbar.ax.text(
        1.25, chance + 0.003, "chance\n(0.0025)",
        transform=cbar.ax.get_yaxis_transform(), fontsize=7.2, color="#0284c7", va="bottom",
    )

    fig.suptitle(
        "Subtracting the initialization reveals overlap between LoRA adapters",
        fontsize=12.6, fontweight="bold", x=0.48, y=1.07,
    )
    fig.text(
        0.48, 1.02,
        "20 Talkie-13B adapters released by Base Labs (late MLPs, layers 30 to 39, zero-indexed), same metric and color scale.",
        ha="center", fontsize=9.2, color="#444444",
    )
    fig.text(
        0.48, -0.14,
        "Blue boxes mark pairs on the same topic (11 same-topic pairs, 179 different-topic pairs). Diagonal blanked.",
        ha="center", fontsize=8.3, color="#555555",
    )

    save_both(fig, "fig1_a0_dilution_heatmap")
    plt.close(fig)


def make_fig2(talkie: dict) -> None:
    p3 = talkie["part3_fp32_unmasking"]
    rows_spec = [
        ("remove_random_k16", "Remove 16 random directions"),
        ("remove_xbar", "Remove 1 direction (average input)"),
        ("remove_unrelated_inputs_k16", "Remove 16 unrelated-question directions"),
        ("remove_old_inputs_k16", "Remove 16 old-question directions"),
        ("remove_old_inputs_k64", "Remove 64 old-question directions"),
        ("full_delete", "Delete the whole later write"),
    ]

    labels, gains, wins, new_losses = [], [], [], []
    fact_keys = list(p3.keys())
    base_old = np.mean([p3[k]["final"]["old_true_logp"] for k in fact_keys])
    full_old = np.mean([p3[k]["full_delete"]["old_true_logp"] for k in fact_keys])
    denom = full_old - base_old

    for key, label in rows_spec:
        old_mean = np.mean([p3[k][key]["old_true_logp"] for k in fact_keys])
        gain_pct = 100.0 * (old_mean - base_old) / denom
        w = sum(1 for k in fact_keys if p3[k][key]["old_true_logp"] > p3[k][key]["old_comp_logp"])
        loss_new = max(0.0, float(np.mean([p3[k]["final"]["new_true_logp"] - p3[k][key]["new_true_logp"] for k in fact_keys])))
        labels.append(label)
        gains.append(gain_pct)
        wins.append(w)
        new_losses.append(loss_new)

    y = np.arange(len(labels))
    colors = ["#94a3b8", "#38bdf8", "#60a5fa", "#2563eb", "#1d4ed8", "#334155"]

    fig, (ax1, ax_mid, ax2) = plt.subplots(
        1, 3, figsize=(12.2, 4.7), sharey=True,
        gridspec_kw={"width_ratios": [1.35, 0.52, 1.0], "wspace": 0.08},
    )

    # Panel 1: Old-fact score regained (%)
    ax1.set_axisbelow(True)
    bars1 = ax1.barh(y, gains, color=colors, height=0.58, edgecolor="none", zorder=3)
    ax1.set_xlim(0, 120)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel("Score regained (%): 0 = no edit, 100 = later write deleted", fontsize=9.1, labelpad=6)
    ax1.set_ylabel("What we remove from the competing later write", fontsize=9.2, labelpad=8)
    ax1.set_title("How much of the old answer's score comes back", fontsize=10.0, fontweight="bold", pad=10)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.1)
    ax1.invert_yaxis()
    ax1.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    for bar, g in zip(bars1, gains):
        ax1.text(g + 2.2, bar.get_y() + bar.get_height() / 2, f"{g:.1f}%", va="center", fontsize=8.8, color="#111827")

    # Middle aligned text column: Cost to new fact (zero gridlines cutting through!)
    ax_mid.set_xlim(0, 1)
    ax_mid.axis("off")
    ax_mid.set_title("Cost to new fact\n(nats, lower = better)", fontsize=9.1, fontweight="bold", pad=6)
    for yi, nl in zip(y, new_losses):
        if nl > 10:
            txt = f"{nl:.2f} (erased)"
            ax_mid.text(0.5, yi, txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#b91c1c")
        else:
            ax_mid.text(0.5, yi, f"{nl:.2f}", ha="center", va="center", fontsize=8.8, color="#334155")

    # Panel 2: How often the old answer wins (of 10)
    ax2.set_axisbelow(True)
    bars2 = ax2.barh(y, wins, color=colors, height=0.58, edgecolor="none", zorder=3)
    ax2.set_xlim(0, 12.2)
    ax2.set_xticks([0, 2, 4, 6, 8, 10])
    ax2.set_xlabel("Facts won by the old answer (out of 10)", fontsize=9.1, labelpad=6)
    ax2.set_title("How often the old answer wins", fontsize=10.0, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax2.tick_params(axis="y", length=0)
    for bar, w in zip(bars2, wins):
        ax2.text(w + 0.25, bar.get_y() + bar.get_height() / 2, f"{w} / 10", va="center", fontsize=8.8, color="#111827")

    fig.suptitle(
        "Removing a few input directions brings back much of an old fact's score, but often not the answer",
        fontsize=11.6, fontweight="bold", y=1.06,
    )
    fig.text(
        0.5, 0.99,
        "An old answer can regain most of its score and still trail the still-intact newer answer.",
        ha="center", fontsize=9.1, color="#444444",
    )
    fig.text(
        0.5, -0.08,
        "Talkie-13B, 10 forgotten facts (only the competing later write is edited). Score = mean log-prob over 5 questions; nats = log-prob units (23 nats means the new fact is gone).\n"
        "Five facts share one later write; on the other five, removing 64 directions costs the new fact 1.22 nats on average (vs 0.61 over all 10).",
        ha="center", fontsize=7.8, color="#555555", linespacing=1.35,
    )

    save_both(fig, "fig2_surgery_partial_restore")
    plt.close(fig)


def make_fig3(qwen: dict) -> None:
    runs = [r for r in qwen["runs"] if r["regime"] == "varied"]
    arms_spec = [
        ("standard", "Standard\nLoRA", "#64748b"),
        ("proj_random_k16", "Block 16\nrandom dirs", "#94a3b8"),
        ("full_a_proj_k16", "Block 16\nFull-A dirs", "#f59e0b"),
        ("da_olora_k16", "Block 16\nΔA dirs", "#0ea5e9"),
        ("proj_inputs_k16", "Block 16\nold-input dirs", "#1d4ed8"),
    ]

    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    xs = np.arange(len(arms_spec))

    for i, (arm_key, label, color) in enumerate(arms_spec):
        vals = sorted([r["final_earlier19_acc"] * 100.0 for r in runs if r["arm"] == arm_key])
        mean_v = float(np.mean(vals))
        # Center dots vertically on tick x=i; only nudge horizontally when two dots are within 2.5% vertically
        x_pos = np.full(len(vals), float(i))
        for k in range(1, len(vals)):
            if abs(vals[k] - vals[k - 1]) < 2.5:
                # Pairwise symmetric nudge around x=i
                if x_pos[k - 1] == float(i):
                    x_pos[k - 1] = i - 0.055
                    x_pos[k] = i + 0.055
                else:
                    x_pos[k] = i - 0.055 if x_pos[k - 1] > i else i + 0.055
        ax.scatter(
            x_pos, vals, color=color, s=56, alpha=0.88,
            edgecolors="white", linewidth=0.8, zorder=3,
        )
        ax.hlines(mean_v, i - 0.22, i + 0.22, colors="#111827", linewidth=2.4, zorder=4)
        # Place mean label cleanly to the RIGHT of the mean bar so ZERO dots are ever covered!
        ax.text(
            i + 0.26, mean_v, f"{mean_v:.1f}%",
            ha="left", va="center", fontsize=9.2, color="#111827", zorder=5,
        )

    ax.set_xticks(xs)
    ax.set_xticklabels([a[1] for a in arms_spec], fontsize=9.1)
    ax.set_xlim(-0.55, 4.78)
    ax.set_ylim(35, 92)
    ax.set_xlabel("Subspace projected out during each new fact's training  (A_eff = A(I − VVᵀ))", fontsize=9.4, labelpad=8)
    ax.set_ylabel("Accuracy on earlier 19 facts after writing fact #20 (%)", fontsize=9.4, labelpad=6)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Blocking old-fact inputs keeps 79% retention; full A and ΔA are not clearly better than random",
        fontsize=11.4, fontweight="bold", y=1.03,
    )
    fig.text(
        0.5, 0.935,
        "Qwen3-4B trained sequentially on 20 new facts (0% base accuracy, 5 paired seeds).\n"
        "Old inputs vs random: +19.4 pp (95% CI: 12.2 to 26.5, 5/5 seeds).",
        ha="center", fontsize=8.8, color="#444444", linespacing=1.35,
    )
    fig.text(
        0.5, -0.05,
        "Each dot is one paired seed (n=5); black bars show 5-seed means. Immediate new-fact accuracy is 98.4% to 99.8% across all arms.",
        ha="center", fontsize=8.0, color="#555555",
    )

    save_both(fig, "fig3_qwen3_retention")
    plt.close(fig)


def main() -> None:
    with open(ROOT / "talkie_audit_v2_results.json") as f:
        talkie = json.load(f)
    with open(ROOT / "qwen3_clean_results.json") as f:
        qwen = json.load(f)
    make_fig1(talkie)
    make_fig2(talkie)
    make_fig3(qwen)


if __name__ == "__main__":
    main()
