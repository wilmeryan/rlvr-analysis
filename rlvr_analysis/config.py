"""Centralized enums, constants, workspace/run path layout, logging, HF sync, and Pydantic EnvSettings."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Final

from omegaconf import DictConfig
from pydantic import AliasChoices, Field, field_validator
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


class WatchAlertKind(StrEnumBase):
    INSTANCE_DOWN = "instance_down"
    SSH_UNREACHABLE = "ssh_unreachable"
    JOB_STALLED = "job_stalled"
    IDLE_GPU_BURN = "idle_gpu_burn"
    LOW_DISK = "low_disk"
    ALL_DONE = "all_done"


# ---------------------------------------------------------------------------
# Shared Constants
# ---------------------------------------------------------------------------
PACKAGE_ROOT: Final[Path] = Path(__file__).resolve().parent
REPO_ROOT: Final[Path] = PACKAGE_ROOT.parent
CONFIGS_DIR: Final[Path] = REPO_ROOT / "configs"
VERIFIER_FILE: Final[Path] = PACKAGE_ROOT / "data" / "verifiers.py"
DEFAULT_SWEEP_FILE: Final[Path] = REPO_ROOT / "experiments" / "post1_switch_vs_skill" / "sweep.yaml"
POST1_FIGURES_DIR: Final[Path] = REPO_ROOT / "experiments" / "post1_switch_vs_skill" / "figures"
NOTEBOOK_GLOB: Final[str] = "experiments/**/notebooks/*.ipynb"
VAST_API_BASE_URL: Final[str] = "https://console.vast.ai/api/v0"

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

    def eval_run_dir(
        self,
        *,
        task: TaskName | str,
        tag: str,
        n_samples: int,
        mask_suffix: str = "",
        split_suffix: str = "",
        tok_suffix: str = "",
    ) -> Path:
        return self.evals_dir / f"{task}_{tag}{mask_suffix}{split_suffix}{tok_suffix}_n{n_samples}"

    @property
    def autopsy_dir(self) -> Path:
        return self.runs_root / "autopsy"

    def autopsy_flips_file(self, eval_name: str) -> Path:
        return self.autopsy_dir / f"{eval_name}_flips.json"

    def autopsy_summary_file(self, task: TaskName | str) -> Path:
        return self.autopsy_dir / f"{task}_summary.json"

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
    """Typed `.env` & OS environment configuration for tracking, caches, and GPU/Ray runtime."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 1. Tracking & HuggingFace Hub credentials (repr=False prevents accidental secret logging)
    wandb_api_key: str | None = Field(default=None, validation_alias="WANDB_API_KEY", repr=False)
    wandb_entity: str | None = Field(default=None, validation_alias="WANDB_ENTITY")
    wandb_project: str = Field(default="rlvr-analysis", validation_alias="WANDB_PROJECT")
    wandb_mode: str = Field(default="online", validation_alias="WANDB_MODE")

    hf_token: str | None = Field(default=None, validation_alias="HF_TOKEN", repr=False)
    hf_backup_repo: str | None = Field(default=None, validation_alias="HF_BACKUP_REPO")
    hf_sync_enabled: bool = Field(default=True, validation_alias="HF_SYNC_ENABLED")
    hf_sync_interval_minutes: int = Field(default=5, validation_alias="HF_SYNC_INTERVAL_MINUTES")

    # 2. Vast.ai resilience, watchdog & optional auto-stop (reads VAST_INSTANCE_ID or Vast's CONTAINER_ID)
    vast_api_key: str | None = Field(default=None, validation_alias="VAST_API_KEY", repr=False)
    vast_instance_id: int | None = Field(
        default=None,
        validation_alias=AliasChoices("VAST_INSTANCE_ID", "CONTAINER_ID"),
    )
    vast_auto_stop: bool = Field(default=False, validation_alias="VAST_AUTO_STOP")
    stall_timeout_minutes: int = Field(default=25, validation_alias="STALL_TIMEOUT_MINUTES")
    max_auto_retries: int = Field(default=2, validation_alias="MAX_AUTO_RETRIES")

    # 3. Disk & cache directories (CACHE_ROOT auto-derives sub-caches unless overridden)
    cache_root: Path | None = Field(default=None, validation_alias="CACHE_ROOT")
    hf_home: Path | None = Field(default=None, validation_alias="HF_HOME")
    torch_home: Path | None = Field(default=None, validation_alias="TORCH_HOME")
    vllm_cache_root: Path | None = Field(default=None, validation_alias="VLLM_CACHE_ROOT")
    wandb_dir: Path | None = Field(default=None, validation_alias="WANDB_DIR")
    ray_tmpdir: Path | None = Field(default=None, validation_alias="RAY_TMPDIR")

    # 4. Distributed / GPU runtime stability (`verl` + `vLLM` + `Ray` + `Hydra`)
    cuda_visible_devices: str | None = Field(default=None, validation_alias="CUDA_VISIBLE_DEVICES")
    vllm_worker_multiproc_method: str = Field(
        default="spawn", validation_alias="VLLM_WORKER_MULTIPROC_METHOD"
    )
    tokenizers_parallelism: str = Field(default="false", validation_alias="TOKENIZERS_PARALLELISM")
    hydra_full_error: str = Field(default="1", validation_alias="HYDRA_FULL_ERROR")
    pythonunbuffered: str = Field(default="1", validation_alias="PYTHONUNBUFFERED")
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")

    @field_validator(
        "wandb_api_key",
        "wandb_entity",
        "hf_token",
        "hf_backup_repo",
        "vast_api_key",
        "vast_instance_id",
        "cache_root",
        "hf_home",
        "torch_home",
        "vllm_cache_root",
        "wandb_dir",
        "ray_tmpdir",
        "cuda_visible_devices",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator(
        "wandb_project",
        "wandb_mode",
        "hf_sync_interval_minutes",
        "stall_timeout_minutes",
        "max_auto_retries",
        "vllm_worker_multiproc_method",
        "tokenizers_parallelism",
        "hydra_full_error",
        "pythonunbuffered",
        "log_level",
        mode="before",
    )
    @classmethod
    def _fallback_to_default_if_blank(cls, v: Any, info: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            defaults: dict[str, Any] = {
                "wandb_project": "rlvr-analysis",
                "wandb_mode": "online",
                "hf_sync_interval_minutes": 5,
                "stall_timeout_minutes": 25,
                "max_auto_retries": 2,
                "vllm_worker_multiproc_method": "spawn",
                "tokenizers_parallelism": "false",
                "hydra_full_error": "1",
                "pythonunbuffered": "1",
                "log_level": "INFO",
            }
            return defaults[str(info.field_name)]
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

    def resolved_cache_dirs(self) -> dict[str, Path]:
        """Resolve cache directories from explicit envvars or `CACHE_ROOT` subpaths."""
        mapping = {
            "HF_HOME": (self.hf_home, "huggingface"),
            "TORCH_HOME": (self.torch_home, "torch"),
            "VLLM_CACHE_ROOT": (self.vllm_cache_root, "vllm"),
            "WANDB_DIR": (self.wandb_dir, "wandb"),
            "RAY_TMPDIR": (self.ray_tmpdir, "ray"),
        }
        out: dict[str, Path] = {}
        for env_key, (explicit, subdir) in mapping.items():
            if explicit is not None:
                out[env_key] = explicit
            elif self.cache_root is not None:
                out[env_key] = self.cache_root / subdir
        return out

    def to_runtime_env(self) -> dict[str, str]:
        """Serialize resolved runtime, cache, and credential settings as an envvar dict."""
        env_map: dict[str, str] = {
            "WANDB_PROJECT": self.wandb_project,
            "WANDB_MODE": self.wandb_mode,
            "VLLM_WORKER_MULTIPROC_METHOD": self.vllm_worker_multiproc_method,
            "TOKENIZERS_PARALLELISM": self.tokenizers_parallelism,
            "HYDRA_FULL_ERROR": self.hydra_full_error,
            "PYTHONUNBUFFERED": self.pythonunbuffered,
        }
        if self.wandb_api_key:
            env_map["WANDB_API_KEY"] = self.wandb_api_key
        if self.wandb_entity:
            env_map["WANDB_ENTITY"] = self.wandb_entity
        if self.hf_token:
            env_map["HF_TOKEN"] = self.hf_token
        if self.hf_backup_repo:
            env_map["HF_BACKUP_REPO"] = self.hf_backup_repo
        if self.cuda_visible_devices:
            env_map["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices
        for k, path in self.resolved_cache_dirs().items():
            env_map[k] = str(path)
        return env_map

    def apply_runtime_env(self, create_cache_dirs: bool = False) -> None:
        """Populate unset `os.environ` keys from `.env`/defaults so in-process HF/vLLM/W&B calls see them."""
        if create_cache_dirs:
            for path in self.resolved_cache_dirs().values():
                path.mkdir(parents=True, exist_ok=True)
        for k, v in self.to_runtime_env().items():
            os.environ.setdefault(k, v)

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
            "WANDB_MODE": self.wandb_mode,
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
        for k, v in self.to_runtime_env().items():
            env.setdefault(k, v)
        if updates:
            env.update(updates)
        return env

    def masked_summary(self) -> dict[str, Any]:
        """Return human-readable resolved settings with secret tokens masked."""
        caches = {k: str(v) for k, v in self.resolved_cache_dirs().items()}
        return {
            "WANDB_PROJECT": self.wandb_project,
            "WANDB_ENTITY": self.wandb_entity,
            "WANDB_MODE": self.wandb_mode,
            "WANDB_API_KEY": "set (***)" if self.wandb_api_key else None,
            "HF_TOKEN": "set (***)" if self.hf_token else None,
            "HF_BACKUP_REPO": self.hf_backup_repo,
            "HF_SYNC_ENABLED": self.hf_sync_enabled,
            "HF_SYNC_INTERVAL_MINUTES": self.hf_sync_interval_minutes,
            "VAST_API_KEY": "set (***)" if self.vast_api_key else None,
            "VAST_INSTANCE_ID": self.vast_instance_id,
            "VAST_AUTO_STOP": self.vast_auto_stop,
            "STALL_TIMEOUT_MINUTES": self.stall_timeout_minutes,
            "MAX_AUTO_RETRIES": self.max_auto_retries,
            "CACHE_ROOT": str(self.cache_root) if self.cache_root else None,
            "RESOLVED_CACHES": caches,
            "CUDA_VISIBLE_DEVICES": self.cuda_visible_devices,
            "VLLM_WORKER_MULTIPROC_METHOD": self.vllm_worker_multiproc_method,
            "TOKENIZERS_PARALLELISM": self.tokenizers_parallelism,
            "HYDRA_FULL_ERROR": self.hydra_full_error,
            "PYTHONUNBUFFERED": self.pythonunbuffered,
            "LOG_LEVEL": self.log_level,
        }


# ---------------------------------------------------------------------------
# Structured Logging & Shared Artifact Sync
# ---------------------------------------------------------------------------
def configure_logging(level: int | str | None = None) -> None:
    """Configure consistent console logging across CLI and Hydra entrypoints."""
    resolved = level if level is not None else os.environ.get("LOG_LEVEL", "INFO")
    lvl = (
        getattr(logging, str(resolved).upper(), logging.INFO)
        if isinstance(resolved, str)
        else resolved
    )
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=lvl,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    else:
        root.setLevel(lvl)


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)


def sync_hf_artifacts(
    mode: SyncMode | str = SyncMode.PUSH,
    *,
    subpath: str | Path | None = None,
    repo: str | None = None,
    cfg_enabled: Any = None,
    settings: EnvSettings | None = None,
    ws: WorkspacePaths | None = None,
) -> bool:
    """Push or pull milestone PEFT adapters, rollouts, and metrics directly via HuggingFace Hub API."""
    log = get_logger(__name__)
    env_cfg = settings or EnvSettings()
    if not env_cfg.resolve_hf_sync_enabled(cfg_enabled):
        log.info("HF_SYNC_ENABLED is false; skipping artifact sync.")
        return False

    repo_id = env_cfg.resolve_hf_backup_repo(repo)
    if not repo_id:
        log.warning("HF_BACKUP_REPO not set; skipping artifact sync.")
        return False

    from huggingface_hub import HfApi, snapshot_download

    workspace = ws or WorkspacePaths()
    sync_mode = SyncMode(mode)
    api = HfApi(token=env_cfg.hf_token)
    ignore = list(HF_SYNC_IGNORE_PATTERNS)

    if sync_mode is SyncMode.PUSH:
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
        targets = [Path(subpath)] if subpath else [workspace.init_adapters_dir, workspace.runs_root]
        for folder in targets:
            if folder.exists():
                api.upload_folder(
                    repo_id=repo_id,
                    repo_type="dataset",
                    folder_path=str(folder),
                    path_in_repo=str(folder),
                    ignore_patterns=ignore,
                )
                log.info("Pushed %s -> hf://datasets/%s/%s", folder, repo_id, folder)
    else:
        allow = (
            [f"{subpath}/**"]
            if subpath
            else [f"{workspace.init_adapters_dir}/**", f"{workspace.runs_root}/**"]
        )
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=".",
            allow_patterns=allow,
            token=env_cfg.hf_token,
        )
        log.info("Pulled %s from hf://datasets/%s", allow, repo_id)
    return True
