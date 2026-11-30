"""Publication-grade 3-panel bridge figure (`fig5_svd_tracks_bridge.{svg,png}`).

Panel A: Directional lock-in `|cos(u_k(t), u_k(T))|` for Track 1 vs. Tracks {2, 3, 8}
         and top-k subspace stability, overlaid with `zero_var_group_frac(t)`.
Panel B: Layer-band spectral collapse (`track1_energy_frac(t)` & `r_eff(t)`) across
         Early, Middle, and Late depth bands (`o_proj` / `down_proj` highlighted).
Panel C: Per-problem bridge tradeoff (`full`, `chord_0p4`, `mute_track1_all`,
         `mute_track1_mid`, `oracle_routed`) across `routine_solved` vs. `trap_0of8`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import hydra
import matplotlib
import numpy as np
import pandas as pd
from omegaconf import DictConfig

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rlvr_analysis.config import RunPaths, WorkspacePaths, get_logger, is_null_like, optional_path
from rlvr_analysis.constants import (
    CONFIGS_DIR,
    DEFAULT_SOURCE_RUN,
    FIG5_SVD_BRIDGE_STEM,
    HYDRA_CONFIG_NAME,
    POST1_FIGURES_DIR,
    RESIDUAL_WRITING_MODULES,
    SUMMARY_FILENAME,
    SVD_BRIDGE_DIRNAME,
    SVD_BRIDGE_NULL_VARIANT,
    BridgeStratum,
    LayerBand,
    PlotSeries,
    SvdBridgeVariant,
)
from rlvr_analysis.io_utils import JsonRow, read_json, read_jsonl
from rlvr_analysis.plots.theme import PALETTE, apply_theme

logger = get_logger(__name__)

_TRACK_COLORS: dict[str, str] = {
    "1": PALETTE[PlotSeries.R32],  # deep cobalt
    "2": PALETTE[PlotSeries.R1],  # warm vermilion
    "3": PALETTE[PlotSeries.SFT],  # muted teal
    "8": "#7b6d8d",  # muted plum
}
_BAND_COLORS: dict[LayerBand, str] = {
    LayerBand.EARLY: "#2a9d8f",  # muted teal
    LayerBand.MID: "#1f5a99",  # deep cobalt
    LayerBand.LATE: "#d95f02",  # warm vermilion
}
_VARIANT_STYLE: list[tuple[str, str, str]] = [
    (SvdBridgeVariant.FULL.value, "Full", PALETTE[PlotSeries.R32]),
    (SVD_BRIDGE_NULL_VARIANT, "Full (fresh)", "#5b8ec9"),
    (SvdBridgeVariant.CHORD_0P4.value, "Chord 0.4×", PALETTE[PlotSeries.BASE]),
    (SvdBridgeVariant.MUTE_TRACK1_ALL.value, "Mute T1 (All)", PALETTE[PlotSeries.R1]),
    (SvdBridgeVariant.MUTE_TRACK1_MID.value, "Mute T1 (Mid)", PALETTE[PlotSeries.SFT]),
    ("oracle_routed", "Oracle Routed", "#6a4c93"),
]

_BRIDGE_STEP_RE = re.compile(r"step_(\d+)$")


def _extract_dict_col_mean(df: pd.DataFrame, col: str, key: str) -> float:
    vals: list[float] = []
    for entry in df[col]:
        if isinstance(entry, dict) and key in entry and entry[key] is not None:
            vals.append(float(entry[key]))
    return float(np.mean(vals)) if vals else 0.0


def _adapter_belongs_to_run(adapter_str: str, run_name: str) -> tuple[bool, int]:
    """Check whether a saved `adapter` path belongs strictly to `run_name` and return its step."""
    parts = Path(adapter_str).parts
    for idx, part in enumerate(parts):
        if part == "checkpoints" and idx > 0 and parts[idx - 1] == run_name:
            ckpt_name = parts[idx + 1] if idx + 1 < len(parts) else ""
            m = _BRIDGE_STEP_RE.match(ckpt_name)
            step_num = int(m.group(1)) if m else (10**9 if ckpt_name == "final" else -1)
            return True, step_num
    return False, -1


def _discover_bridge_summary(run_name: str, ws: WorkspacePaths) -> Path | None:
    """Strictly locate the latest bridge `summary.json` for `run_name` (never falls back to other runs)."""
    if not ws.evals_dir.exists():
        return None

    name_re = re.compile(
        rf"^{re.escape(SVD_BRIDGE_DIRNAME)}_(?P<task>[^_]+)_{re.escape(run_name)}"
        rf"(?:_step_(?P<step>\d+)|(?P<final>_final))?$"
    )
    matches: list[tuple[int, str, Path]] = []
    tasks_seen: set[str] = set()

    for summary_file in sorted(ws.evals_dir.glob(f"{SVD_BRIDGE_DIRNAME}_*/{SUMMARY_FILENAME}")):
        dir_name = summary_file.parent.name
        m = name_re.match(dir_name)
        matched = False
        step_num = -1
        task_label = ""
        if m:
            matched = True
            task_label = m.group("task")
            if m.group("step") is not None:
                step_num = int(m.group("step"))
            elif m.group("final") is not None:
                step_num = 10**9
        else:
            try:
                payload = read_json(summary_file)
            except (OSError, ValueError):
                continue
            adapter_str = str(payload.get("adapter", ""))
            belongs, parsed_step = _adapter_belongs_to_run(adapter_str, run_name)
            if belongs:
                matched = True
                step_num = parsed_step
                task_label = str(payload.get("task", ""))

        if matched:
            matches.append((step_num, dir_name, summary_file))
            if task_label:
                tasks_seen.add(task_label)

    if not matches:
        return None
    if len(tasks_seen) > 1:
        raise ValueError(
            f"Multiple SVD bridge tasks ({sorted(tasks_seen)}) matched run '{run_name}' under "
            f"{ws.evals_dir}; pass --bridge-summary explicitly to disambiguate."
        )
    matches.sort(key=lambda item: (item[0], item[1]))
    return matches[-1][2]


def _plot_panel_a(
    ax: plt.Axes,
    traj_df: pd.DataFrame,
    metrics_rows: list[JsonRow],
    summary: JsonRow,
) -> None:
    steps = sorted(int(s) for s in traj_df["step"].unique())
    available_tracks = [str(k) for k in summary.get("track_indices", [1])]
    plot_tracks = [k for k in ("1", "2", "3", "8") if k in available_tracks]
    if not plot_tracks and available_tracks:
        plot_tracks = [available_tracks[0]]

    for k in plot_tracks:
        ys = [
            _extract_dict_col_mean(traj_df[traj_df["step"] == s], "abs_cos_u_to_final", k)
            for s in steps
        ]
        lw = 2.4 if k == "1" else 1.5
        alpha = 1.0 if k == "1" else 0.85
        ax.plot(
            steps,
            ys,
            marker="o",
            markersize=4.0 if k == "1" else 3.0,
            linewidth=lw,
            alpha=alpha,
            color=_TRACK_COLORS.get(k, "#555555"),
            label=f"Track {k} |cos(u(t), u(T))|",
        )

    sub_k = "4" if "4" in available_tracks else available_tracks[-1]
    sub_ys = [
        _extract_dict_col_mean(traj_df[traj_df["step"] == s], "subspace_overlap_u_to_final", sub_k)
        for s in steps
    ]
    ax.plot(
        steps,
        sub_ys,
        linestyle="--",
        linewidth=1.4,
        color="#264653",
        alpha=0.85,
        label=f"Top-{sub_k} U subspace overlap",
    )

    ax.set_title("A. Directional Lock-In Over Training")
    ax.set_xlabel("Training step")
    ax.set_ylabel("|cos(u_k(t), u_k(T))| / Subspace overlap")
    ax.set_ylim(-0.02, 1.06)

    handles, labels = ax.get_legend_handles_labels()
    zv_pts = [
        (int(m["step"]), float(m["zero_var_group_frac"]))
        for m in metrics_rows
        if "step" in m and m.get("zero_var_group_frac") is not None
    ]
    if zv_pts:
        zv_pts.sort(key=lambda pair: pair[0])
        zv_x = [p[0] for p in zv_pts]
        zv_y = [p[1] for p in zv_pts]
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.grid(False)
        (ln,) = ax2.plot(
            zv_x,
            zv_y,
            linestyle=":",
            linewidth=1.6,
            color="#b56576",
            alpha=0.9,
            label="zero_var_group_frac",
        )
        ax2.fill_between(zv_x, 0.0, zv_y, color="#b56576", alpha=0.08)
        ax2.set_ylabel("zero_var_group_frac", color="#b56576")
        ax2.tick_params(axis="y", colors="#b56576")
        ax2.set_ylim(-0.02, 1.06)
        handles.append(ln)
        labels.append("zero_var_group_frac")

    ax.legend(handles, labels, loc="lower right", fontsize=7.8)


def _plot_panel_b(
    ax: plt.Axes,
    traj_df: pd.DataFrame,
    summary: JsonRow,
) -> None:
    steps = sorted(int(s) for s in traj_df["step"].unique())
    res_df = traj_df[traj_df["module"].isin(RESIDUAL_WRITING_MODULES)]
    use_df = res_df if not res_df.empty else traj_df
    subtitle_mod = "o_proj / down_proj" if not res_df.empty else "all modules"

    band_bounds: dict[str, list[int]] = summary.get("band_bounds", {})
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)

    handles: list[Any] = []
    labels: list[str] = []
    max_reff = 1.0

    for band in LayerBand:
        b_df = use_df[use_df["band"] == band.value]
        if b_df.empty:
            continue
        bounds = band_bounds.get(band.value)
        band_tag = (
            f"{band.value.title()} (L{bounds[0]}–{bounds[1]})" if bounds else band.value.title()
        )
        color = _BAND_COLORS[band]
        t1_ys = [float(b_df[b_df["step"] == s]["track1_energy_frac"].mean()) for s in steps]
        reff_ys = [float(b_df[b_df["step"] == s]["r_eff"].mean()) for s in steps]
        if reff_ys:
            max_reff = max(max_reff, max(reff_ys))

        (l1,) = ax.plot(
            steps,
            t1_ys,
            marker="o",
            markersize=3.5,
            linewidth=2.0 if band is LayerBand.MID else 1.6,
            color=color,
            label=f"{band_tag} T1 energy",
        )
        (l2,) = ax2.plot(
            steps,
            reff_ys,
            linestyle="--",
            linewidth=1.4,
            alpha=0.85,
            color=color,
            label=f"{band_tag} r_eff",
        )
        handles.extend([l1, l2])
        labels.extend([f"{band_tag} T1 energy", f"{band_tag} r_eff"])

    ax.set_title(f"B. Layer-Band Spectral Collapse ({subtitle_mod})")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Track-1 Energy Fraction (solid)")
    ax.set_ylim(-0.02, 1.06)

    ax2.set_ylabel("Effective Rank r_eff (dashed)")
    ax2.set_ylim(0.0, max(2.0, max_reff * 1.15))

    ax.legend(handles, labels, loc="upper right", fontsize=7.2, ncol=1)


def _plot_panel_c(
    ax: plt.Axes,
    bridge_summary: JsonRow | None,
) -> None:
    ax.set_title("C. Per-Problem Bridge Tradeoff (pass@1 solid / pass@8 light)")
    if not bridge_summary:
        ax.text(
            0.5,
            0.5,
            "No SVD bridge summary found.\nRun `rlvr eval-svd-bridge` to populate Panel C.",
            ha="center",
            va="center",
            fontsize=9.5,
            color="#555555",
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return

    strata_order = [
        (BridgeStratum.ROUTINE_SOLVED.value, "Routine Solved\n(full >= 4/8)"),
        (BridgeStratum.TRAP_0OF8.value, "Trap 0/8\n(full == 0/8)"),
    ]
    variants_map: dict[str, Any] = bridge_summary.get("variants", {})
    oracle_by_stratum: dict[str, Any] = bridge_summary.get("oracle_routed_by_stratum", {})
    stratum_counts: dict[str, int] = bridge_summary.get("stratum_counts", {})

    active_styles = [
        (var_key, label, color)
        for var_key, label, color in _VARIANT_STYLE
        if var_key == "oracle_routed" or var_key in variants_map
    ]
    x_centers = np.arange(len(strata_order), dtype=np.float64)
    n_bars = max(len(active_styles), 1)
    bar_w = 0.78 / n_bars

    for idx, (var_key, label, color) in enumerate(active_styles):
        offset = (idx - (n_bars - 1) / 2.0) * bar_w
        p1_vals: list[float] = []
        p8_vals: list[float] = []
        parse_rates: list[float | None] = []

        for s_key, _s_label in strata_order:
            if var_key == "oracle_routed":
                entry = oracle_by_stratum.get(s_key, {})
                p1_vals.append(float(entry.get("pass@1", 0.0)))
                p8_vals.append(float(entry.get("pass@8", 0.0)))
                parse_rates.append(None)
            else:
                v_entry = variants_map.get(var_key, {}).get("by_stratum", {}).get(s_key, {})
                p1_vals.append(float(v_entry.get("pass@1", 0.0)))
                p8_vals.append(float(v_entry.get("pass@8", 0.0)))
                raw_parse = v_entry.get("parse_ok_rate")
                parse_rates.append(float(raw_parse) if raw_parse is not None else None)

        xs = x_centers + offset
        # Light background bar to pass@8 + solid foreground bar to pass@1
        ax.bar(
            xs,
            p8_vals,
            width=bar_w * 0.92,
            color=color,
            alpha=0.28,
            edgecolor=color,
            linewidth=0.9,
            hatch="//",
        )
        ax.bar(
            xs,
            p1_vals,
            width=bar_w * 0.92,
            color=color,
            alpha=0.92,
            label=label,
        )

        for x_pos, p8, p_rate in zip(xs, p8_vals, parse_rates, strict=True):
            if p_rate is not None:
                ax.text(
                    x_pos,
                    min(1.04, p8 + 0.02),
                    f"{p_rate * 100:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color="#333333",
                )

    tick_labels = [f"{lbl}\n(n={stratum_counts.get(s_key, 0)})" for s_key, lbl in strata_order]
    ax.set_xticks(x_centers)
    ax.set_xticklabels(tick_labels)
    ax.set_ylabel("Accuracy (pass@1 / pass@8)")
    ax.set_ylim(0.0, 1.15)
    ax.legend(loc="upper right", fontsize=7.4, ncol=2)


def render_svd_bridge_figure(
    run_dir: Path,
    *,
    bridge_summary_path: Path | None = None,
    out_dir: Path | None = None,
    ws: WorkspacePaths | None = None,
) -> tuple[Path, Path]:
    """Render `fig5_svd_tracks_bridge.{svg,png}` from saved SVD trajectories & bridge results."""
    apply_theme()
    run_paths = RunPaths.coerce(run_dir)
    if not run_paths.svd_trajectory_file.exists() or not run_paths.svd_summary_file.exists():
        raise FileNotFoundError(
            f"SVD trajectory artifacts missing under {run_paths.autopsy_svd_dir}; "
            "run `rlvr svd-tracks` first."
        )

    traj_df = pd.read_parquet(run_paths.svd_trajectory_file)
    svd_summary: JsonRow = read_json(run_paths.svd_summary_file)
    metrics_rows = (
        read_jsonl(run_paths.metrics_file, skip_invalid=True)
        if run_paths.metrics_file.exists()
        else []
    )

    resolved_bridge = bridge_summary_path
    if resolved_bridge is not None and not resolved_bridge.exists():
        raise FileNotFoundError(f"Explicit --bridge-summary file not found: {resolved_bridge}")
    if resolved_bridge is None and ws is not None:
        resolved_bridge = _discover_bridge_summary(run_paths.root.name, ws)
    bridge_summary: JsonRow | None = (
        read_json(resolved_bridge)
        if resolved_bridge is not None and resolved_bridge.exists()
        else None
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.8), constrained_layout=True)
    _plot_panel_a(axes[0], traj_df, metrics_rows, svd_summary)
    _plot_panel_b(axes[1], traj_df, svd_summary)
    _plot_panel_c(axes[2], bridge_summary)

    target_dir = out_dir if out_dir is not None else POST1_FIGURES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    svg_path = target_dir / f"{FIG5_SVD_BRIDGE_STEM}.svg"
    png_path = target_dir / f"{FIG5_SVD_BRIDGE_STEM}.png"
    fig.savefig(svg_path, format="svg")
    fig.savefig(png_path, format="png", dpi=200)
    plt.close(fig)
    logger.info("Saved %s and %s", svg_path, png_path)
    return svg_path, png_path


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name=HYDRA_CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    ws = WorkspacePaths.from_config(cfg)
    plot_cfg = cfg.get("svd_plots", {}) or {}
    raw_run = plot_cfg.get("run")
    run_name = DEFAULT_SOURCE_RUN if is_null_like(raw_run, blank_is_null=True) else str(raw_run)
    bridge_path = optional_path(plot_cfg.get("bridge_summary"))
    out_dir = optional_path(plot_cfg.get("out_dir"))

    render_svd_bridge_figure(
        ws.run(run_name).root,
        bridge_summary_path=bridge_path,
        out_dir=out_dir,
        ws=ws,
    )


if __name__ == "__main__":
    main()
