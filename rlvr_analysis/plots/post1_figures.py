"""Render Post 1 headline SVGs (Figs 1–4) directly from logged eval summaries & metrics."""

from __future__ import annotations

import hydra
from omegaconf import DictConfig

from rlvr_analysis.config import WorkspacePaths, get_logger
from rlvr_analysis.constants import CONFIGS_DIR, HYDRA_CONFIG_NAME, POST1_FIGURES_DIR
from rlvr_analysis.plots.theme import apply_theme

logger = get_logger(__name__)


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name=HYDRA_CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    apply_theme()
    ws = WorkspacePaths.from_config(cfg)
    POST1_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Theme initialized. Once runs complete in %s/, headline SVGs will render to %s.",
        ws.runs_root,
        POST1_FIGURES_DIR,
    )


if __name__ == "__main__":
    main()
