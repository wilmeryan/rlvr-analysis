#!/usr/bin/env python3
"""Section 3 figure: single-machine (RTX 4090) accuracy on the first 19 facts across 5 seeds."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FILES = ["rerun_a.json", "rerun_b.json", "qwen3_olora_results.json"]
ARMS = [
    ("standard", "Plain\nLoRA"),
    ("proj_random_k16", "Block\nrandom"),
    ("full_a_proj_k16", "Block\nold A"),
    ("da_olora_k16", "Block\nold ΔA"),
    ("olora", "O-LoRA\npenalty"),
    ("proj_inputs_k16", "Block\nold inputs"),
]
INK, MUTED, ACCENT = "#191919", "#666666", "#d95f02"


def load(files: list[str]) -> dict[str, list[float]]:
    out: dict[str, dict[int, float]] = {}
    for name in files:
        for r in json.loads((ROOT / name).read_text())["runs"]:
            if r["regime"] == "varied" and r["seed"] < 5:
                out.setdefault(r["arm"], {})[r["seed"]] = 100 * r["final_earlier19_acc"]
    return {arm: [v[s] for s in sorted(v)] for arm, v in out.items()}


def main() -> None:
    plt.rcParams.update(
        {"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"]}
    )
    runs = load(FILES)
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for i, (arm, _) in enumerate(ARMS):
        vals = runs[arm]
        assert len(vals) == 5, (arm, vals)
        mean = sum(vals) / len(vals)
        ax.scatter(
            [i] * 5,
            vals,
            s=56,
            color=ACCENT,
            marker="D",
            edgecolors="white",
            linewidth=1.1,
            zorder=3,
        )
        ax.hlines(mean, i - 0.24, i + 0.24, color=INK, linewidth=2.2, zorder=4)
        ax.text(i + 0.28, mean, f"{mean:.1f}%", va="center", fontsize=9.0, color=INK)
        print(f"{arm:18s}: {mean:.1f}%  {[round(v, 1) for v in vals]}")

    ax.scatter([], [], s=56, color=ACCENT, marker="D", edgecolors="white", label="Individual seed (n = 5)")
    ax.plot([], [], color=INK, linewidth=2.2, label="5-seed mean")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0, 1.11),
        ncols=2,
        frameon=False,
        fontsize=9.0,
        handletextpad=0.4,
    )
    ax.set_xticks(range(len(ARMS)), [label for _, label in ARMS], fontsize=9.0, color=INK)
    ax.set_xlim(-0.5, len(ARMS) - 0.3)
    ax.set_ylim(30, 90)
    ax.set_ylabel("Earlier-19 fact accuracy (%)", fontsize=9.5, color=INK)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    fig.suptitle(
        "Blocking old inputs raises Qwen3-4B retention, with wide seed variance",
        x=0.07,
        y=1.01,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
        color=INK,
    )
    (ROOT / "figures").mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(
            ROOT / "figures" / f"fig3_qwen3_retention_4090.{ext}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.14,
        )


if __name__ == "__main__":
    main()
