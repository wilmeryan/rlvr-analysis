"""Shared fixtures for the CPU test suite."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from rlvr_analysis.constants import CONFIGS_DIR, HYDRA_CONFIG_NAME

ComposeFn = Callable[..., DictConfig]


@pytest.fixture
def compose_cfg() -> ComposeFn:
    """Compose the root Hydra config with overrides, e.g. `compose_cfg("+exp=post1_kk_r32")`."""

    def _compose(*overrides: str) -> DictConfig:
        with initialize_config_dir(version_base=None, config_dir=str(CONFIGS_DIR)):
            return compose(config_name=HYDRA_CONFIG_NAME, overrides=list(overrides))

    return _compose
