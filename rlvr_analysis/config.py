"""Centralized enums, constants, workspace/run path layout, logging, and Pydantic EnvSettings."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Final

from omegaconf import DictConfig
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class StrEnumBase(str, Enum):
    """Python 3.10+ compatible string Enum formatting cleanly as its raw string `.value`."""

    def __str__(self) -> str:
        return self.value

    def __format__(self, format_spec: str) -> str:
        return self.value.__format__(format_spec)


# ---------------------------------------------------------------------------
# Domain Enums
# ---------------------------------------------------------------------------
class TaskName(StrEnumBase):
    MATH = "math"
    KK = "kk"


class TaskTarget(StrEnumBase):
    ALL = "all"
    MATH = "math"
    KK = "kk"


class PromptTemplate(StrEnumBase):
    NO_TEMPLATE = "no_template"
    QWEN_MATH = "qwen_math"
    R1_THINK = "r1_think"


class AlgoName(StrEnumBase):
    DR_GRPO = "dr_grpo"
    SFT_REPLAY = "sft_replay"


class ReplayMode(StrEnumBase):
    LAST_WINDOW = "last_window"
    LAST_BATCH = "last_batch"
    CHRONO = "chrono"


class FailureMode(StrEnumBase):
    CORRECT = "correct"
    DOOM_LOOP = "doom_loop"
    MAX_TOKENS = "max_tokens"
    CLEAN_WRONG = "clean_wrong"


class PerturbationSplit(StrEnumBase):
    RANDOM_PAIR = "random_pair"
    FLIP_ROLE = "flip_role"
    PERTURBED_LEAF = "perturbed_leaf"


class LoraMaskKind(StrEnumBase):
    DROP_ATTN = "drop_attn"
    DROP_MLP = "drop_mlp"


class SyncMode(StrEnumBase):
    PUSH = "push"
    PULL = "pull"


class RankTarget(StrEnumBase):
    ALL = "all"
    R1 = "1"
    R32 = "32"


# ---------------------------------------------------------------------------
# Shared Constants
# ---------------------------------------------------------------------------
PACKAGE_ROOT: Final[Path] = Path(__file__).resolve().parent
REPO_ROOT: Final[Path] = PACKAGE_ROOT.parent
CONFIGS_DIR: Final[Path] = REPO_ROOT / "configs"
VERIFIER_FILE: Final[Path] = PACKAGE_ROOT / "data" / "verifiers.py"
SYNC_SCRIPT_FILE: Final[Path] = REPO_ROOT / "scripts" / "sync_hf.sh"
DEFAULT_SWEEP_FILE: Final[Path] = REPO_ROOT / "experiments" / "post1_switch_vs_skill" / "sweep.yaml"
POST1_FIGURES_DIR: Final[Path] = REPO_ROOT / "experiments" / "post1_switch_vs_skill" / "figures"
NOTEBOOK_GLOB: Final[str] = "experiments/**/notebooks/*.ipynb"

IM_START_TOKEN: Final[str] = "<|im_start|>"
IM_END_TOKEN: Final[str] = "<|im_end|>"
ENDOFTEXT_TOKEN: Final[str] = "<|endoftext|>"
POST_TURN_MARKERS: Final[tuple[str, ...]] = (IM_END_TOKEN, ENDOFTEXT_TOKEN, IM_START_TOKEN)
PASSTHROUGH_CHAT_TEMPLATE: Final[str] = "{{ messages[0]['content'] }}"

HF_MATH_PRIMARY_REPO: Final[str] = "EleutherAI/hendrycks_math"
HF_MATH_FALLBACK_REPO: Final[str] = "DigitalLearningGmbH/MATH-lighteval"
HF_MATH500_REPO: Final[str] = "HuggingFaceH4/MATH-500"
HF_KK_REPO: Final[str] = "K-and-K/knights-and-knaves"
HF_KK_PERTURBED_REPO: Final[str] = "K-and-K/perturbed-knights-and-knaves"

PASS_K_GRID: Final[tuple[int, ...]] = (1, 2, 4, 8, 16, 32, 64)
FORBIDDEN_LORA_TARGETS: Final[frozenset[str]] = frozenset({"lm_head", "embed_tokens"})
ATTN_LORA_MODULES: Final[frozenset[str]] = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
MLP_LORA_MODULES: Final[frozenset[str]] = frozenset({"gate_proj", "up_proj", "down_proj"})
HF_SYNC_IGNORE_PATTERNS: Final[tuple[str, ...]] = (
    "**/latest/**",
    "**/global_step_*/**",
    "**/model_views/**",
    "**/optim*",
    "**/fsdp*",
    "*.tmp",
)


# ---------------------------------------------------------------------------
# Canonical Path Layout (Single Source of Truth)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RunPaths:
    """Artifact directory & file layout for a single run (`runs/<exp_name>/`)."""

    root: Path

    @classmethod
    def from_config(cls, cfg: DictConfig) -> RunPaths:
        return cls(Path(str(cfg.runs_root)) / str(cfg.exp_name))

    @property
    def checkpoints_dir(self) -> Path:
        return self.root / "checkpoints"

    @property
    def step0_dir(self) -> Path:
        return self.checkpoints_dir / "step_0"

    @property
    def latest_ckpt_dir(self) -> Path:
        return self.checkpoints_dir / "latest"

    @property
    def final_ckpt_dir(self) -> Path:
        return self.checkpoints_dir / "final"

    def step_ckpt_dir(self, step: int) -> Path:
        return self.checkpoints_dir / f"step_{int(step)}"

    @property
    def rollouts_train_dir(self) -> Path:
        return self.root / "rollouts_train"

    @property
    def rollouts_eval_dir(self) -> Path:
        return self.root / "rollouts_eval"

    @property
    def config_resolved_file(self) -> Path:
        return self.root / "config_resolved.yaml"

    @property
    def git_commit_file(self) -> Path:
        return self.root / "git_commit.txt"

    @property
    def wandb_id_file(self) -> Path:
        return self.root / "wandb_id.txt"

    @property
    def train_log_file(self) -> Path:
        return self.root / "train.log"

    @property
    def metrics_file(self) -> Path:
        return self.root / "metrics.jsonl"

    @property
    def lora_stats_file(self) -> Path:
        return self.root / "lora_stats.jsonl"

    @property
    def done_file(self) -> Path:
        return self.root / "DONE"


@dataclass(frozen=True)
class WorkspacePaths:
    """Top-level workspace directories (`runs/`, `artifacts/`, `data/processed/`)."""

    runs_root: Path = Path("runs")
    artifacts_root: Path = Path("artifacts")
    processed_data_dir: Path = Path("data/processed")

    @classmethod
    def from_config(cls, cfg: DictConfig) -> WorkspacePaths:
        return cls(
            runs_root=Path(str(cfg.get("runs_root", "runs"))),
            artifacts_root=Path(str(cfg.get("artifacts_root", "artifacts"))),
        )

    def run(self, exp_name: str) -> RunPaths:
        return RunPaths(self.runs_root / str(exp_name))

    @property
    def evals_dir(self) -> Path:
        return self.runs_root / "evals"

    @property
    def autopsy_dir(self) -> Path:
        return self.runs_root / "autopsy"

    @property
    def step0_audit_dir(self) -> Path:
        return self.runs_root / "step0_audit"

    @property
    def logs_dir(self) -> Path:
        return self.runs_root / "_logs"

    @property
    def init_adapters_dir(self) -> Path:
        return self.artifacts_root / "init_adapters"

    @property
    def model_views_dir(self) -> Path:
        return self.artifacts_root / "model_views"

    @property
    def math_val_200_file(self) -> Path:
        return self.processed_data_dir / "math_val_200.parquet"

    @property
    def kk_val_200_file(self) -> Path:
        return self.processed_data_dir / "kk_val_200.parquet"

    @property
    def kk_test_full_file(self) -> Path:
        return self.processed_data_dir / "kk_test_full.parquet"

    @property
    def smoke_kk_train_file(self) -> Path:
        return self.processed_data_dir / "smoke_kk_train.parquet"


# ---------------------------------------------------------------------------
# Environment Configuration (pydantic-settings)
# ---------------------------------------------------------------------------
class EnvSettings(BaseSettings):
    """Typed environment & `.env` configuration loaded via `pydantic-settings`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    wandb_api_key: str | None = Field(default=None, validation_alias="WANDB_API_KEY")
    wandb_entity: str | None = Field(default=None, validation_alias="WANDB_ENTITY")
    wandb_project: str = Field(default="rlvr-analysis", validation_alias="WANDB_PROJECT")

    hf_token: str | None = Field(default=None, validation_alias="HF_TOKEN")
    hf_backup_repo: str | None = Field(default=None, validation_alias="HF_BACKUP_REPO")
    hf_sync_enabled: bool = Field(default=True, validation_alias="HF_SYNC_ENABLED")

    cache_root: Path | None = Field(default=None, validation_alias="CACHE_ROOT")

    @field_validator(
        "wandb_api_key",
        "wandb_entity",
        "hf_token",
        "hf_backup_repo",
        "cache_root",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("wandb_project", mode="before")
    @classmethod
    def _default_project_if_blank(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return "rlvr-analysis"
        return v

    def resolve_wandb_project(self, cfg_val: Any = None) -> str:
        if cfg_val is not None and str(cfg_val).strip() and str(cfg_val).lower() != "none":
            return str(cfg_val).strip()
        return self.wandb_project

    def resolve_wandb_entity(self, cfg_val: Any = None) -> str | None:
        if cfg_val is not None and str(cfg_val).strip() and str(cfg_val).lower() != "none":
            return str(cfg_val).strip()
        return self.wandb_entity

    def resolve_hf_backup_repo(self, cfg_val: Any = None) -> str | None:
        if cfg_val is not None and str(cfg_val).strip() and str(cfg_val).lower() != "none":
            return str(cfg_val).strip()
        return self.hf_backup_repo

    def resolve_hf_sync_enabled(self, cfg_val: Any = None) -> bool:
        if cfg_val is None or str(cfg_val).lower() == "none":
            return self.hf_sync_enabled
        if isinstance(cfg_val, bool):
            return cfg_val
        return str(cfg_val).strip().lower() in ("1", "true", "yes", "on")

    def build_wandb_env(
        self,
        *,
        exp_group: str,
        tags: list[str],
        cfg_project: Any = None,
        cfg_entity: Any = None,
        run_id: str | None = None,
    ) -> dict[str, str]:
        env_updates: dict[str, str] = {
            "WANDB_PROJECT": self.resolve_wandb_project(cfg_project),
            "WANDB_RUN_GROUP": exp_group,
            "WANDB_TAGS": ",".join(tags),
            "WANDB_RESUME": "allow",
        }
        entity = self.resolve_wandb_entity(cfg_entity)
        if entity:
            env_updates["WANDB_ENTITY"] = entity
        if self.wandb_api_key:
            env_updates["WANDB_API_KEY"] = self.wandb_api_key
        if run_id:
            env_updates["WANDB_RUN_ID"] = run_id
        return env_updates

    def build_subprocess_env(self, updates: dict[str, str] | None = None) -> dict[str, str]:
        env = os.environ.copy()
        if self.hf_token and "HF_TOKEN" not in env:
            env["HF_TOKEN"] = self.hf_token
        if self.wandb_api_key and "WANDB_API_KEY" not in env:
            env["WANDB_API_KEY"] = self.wandb_api_key
        if updates:
            env.update(updates)
        return env


# ---------------------------------------------------------------------------
# Structured Logging
# ---------------------------------------------------------------------------
def configure_logging(level: int = logging.INFO) -> None:
    """Configure consistent console logging across CLI and Hydra entrypoints."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    else:
        root.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)
