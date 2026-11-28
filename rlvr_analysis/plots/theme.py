"""Shared publication Matplotlib/SVG theme (clean typography, restrained palette)."""

from __future__ import annotations

import matplotlib.pyplot as plt

PALETTE = {
    "r32": "#1f5a99",  # deep cobalt
    "r1": "#d95f02",  # warm vermilion
    "base": "#666666",  # slate gray
    "sft": "#2a9d8f",  # muted teal
    "correct": "#2a9d8f",
    "doom_loop": "#d62828",
    "max_tokens": "#f4a261",
    "clean_wrong": "#8d99ae",
}


def apply_theme() -> None:
    """Apply consistent Baseten/Thinking-Machines-style SVG plotting defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Inter", "Helvetica", "Arial"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "svg.fonttype": "none",
        }
    )
