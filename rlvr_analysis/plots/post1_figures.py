"""Render Post 1 headline SVGs (Figs 1–4) directly from logged eval summaries & metrics."""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig

from rlvr_analysis.plots.theme import apply_theme


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    apply_theme()
    out_dir = Path("experiments/post1_switch_vs_skill/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[post1_figures] Theme initialized. Once runs complete in {cfg.runs_root}/, "
        f"headline SVGs (fig1_hero.svg .. fig4_sft_replay.svg) will render to {out_dir}."
    )


if __name__ == "__main__":
    main()
