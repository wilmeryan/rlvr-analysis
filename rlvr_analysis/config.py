"""Workspace/run path layout, typed `.env` settings, logging, and HF artifact sync.

Enums and literal constants live in `rlvr_analysis.constants`; record schemas in
`rlvr_analysis.schemas`.
"""

from __future__ import annotations

import logging
import os
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

from omegaconf import DictConfig
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationInfo,
    field_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from rlvr_analysis.constants import (
    ADAPTER_CONFIG_FILENAME,
    ADAPTER_WEIGHTS_FILENAME,
    ARTIFACTS_DIRNAME,
    AUTOPSY_SVD_DIRNAME,
    DEFAULT_LOG_LEVEL,
    DEFAULT_WANDB_PROJECT,
    DONE_FILENAME,
    ENV_FILE,
    EVAL_ROLLOUTS_FILENAME,
    HF_DATASET_REPO_TYPE,
    HF_SYNC_IGNORE_PATTERNS,
    INIT_META_FILENAME,
    LOGIT_LENS_TRACKS_FILENAME,
    MANUAL_CHECK_FILENAME,
    MASKED_SECRET,
    PROCESSED_DATA_DIR,
    RUNS_DIRNAME,
    RUNTIME_VERSIONS_FILENAME,
    SUMMARY_FILENAME,
    SVD_BRIDGE_DIRNAME,
    SVD_TRAJECTORY_FILENAME,
    TEXT_ENCODING,
    TRAIN_LOG_FILENAME,
    TRAINED_FILENAME,
    VERL_ADAPTER_SUBDIR,
    VERL_GLOBAL_STEP_PREFIX,
    VERL_HF_MODEL_SUBDIR,
    WANDB_RESUME_ALLOW,
    EnvVar,
    SyncMode,
    TaskName,
)

_NULL_TOKEN = "none"
_CFG_WANDB_PROJECT = "wandb_project"
_CFG_WANDB_ENTITY = "wandb_entity"
_TRUTHY_TOKENS = frozenset({"1", "true", "yes", "on"})
_BLANK_SENSITIVE_ENV_VARS: tuple[str, ...] = (
    EnvVar.CUDA_VISIBLE_DEVICES.value,
    EnvVar.HF_HOME.value,
    EnvVar.TORCH_HOME.value,
    EnvVar.VLLM_CACHE_ROOT.value,
    EnvVar.WANDB_DIR.value,
    EnvVar.RAY_TMPDIR.value,
)


def is_null_like(value: Any, *, blank_is_null: bool = False) -> bool:
    """True for `None` or a stringified Hydra/OmegaConf null (`"None"`, `"none"`, ...)."""
    if value is None:
        return True
    text = str(value)
    if blank_is_null and not text.strip():
        return True
    return text.lower() == _NULL_TOKEN


def optional_path(value: Any) -> Path | None:
    """Convert an optional Hydra config value into a `Path` (`None` when unset)."""
    return None if is_null_like(value) else Path(str(value))


# ---------------------------------------------------------------------------
# Canonical Path Layout (Single Source of Truth)
# ---------------------------------------------------------------------------
class _PathLayout(BaseModel):
    model_config = ConfigDict(frozen=True)


class AdapterPaths(_PathLayout):
    """File layout of a saved PEFT LoRA adapter directory."""

    root: Path

    @property
    def weights_file(self) -> Path:
        return self.root / ADAPTER_WEIGHTS_FILENAME

    @property
    def config_file(self) -> Path:
        return self.root / ADAPTER_CONFIG_FILENAME

    @property
    def init_meta_file(self) -> Path:
        return self.root / INIT_META_FILENAME

    def has_weights(self) -> bool:
        return self.weights_file.exists()

    def is_complete(self) -> bool:
        return self.config_file.exists() and self.weights_file.exists()


class EvalRunPaths(_PathLayout):
    """File layout of one offline eval dump (`runs/evals/<name>/`)."""

    root: Path

    @property
    def rollouts_file(self) -> Path:
        return self.root / EVAL_ROLLOUTS_FILENAME

    @property
    def summary_file(self) -> Path:
        return self.root / SUMMARY_FILENAME


def list_verl_step_dirs(ckpt_dir: Path) -> list[tuple[int, Path]]:
    """`verl`'s raw `global_step_<k>/` checkpoint dirs under `ckpt_dir`, sorted by step."""
    pairs: list[tuple[int, Path]] = []
    for step_dir in ckpt_dir.glob(f"{VERL_GLOBAL_STEP_PREFIX}*"):
        if not step_dir.is_dir():
            continue
        try:
            step = int(step_dir.name.removeprefix(VERL_GLOBAL_STEP_PREFIX))
        except ValueError:
            continue
        pairs.append((step, step_dir))
    return sorted(pairs, key=lambda pair: pair[0])


def verl_adapter_dir(verl_step_dir: Path) -> Path:
    """PEFT adapter directory inside one of `verl`'s `global_step_<k>/` checkpoints."""
    return verl_step_dir / VERL_ADAPTER_SUBDIR


def verl_hf_model_dir(verl_step_dir: Path) -> Path:
    """Full-FT HuggingFace checkpoint directory inside one of `verl`'s `global_step_<k>/` dirs."""
    return verl_step_dir / VERL_HF_MODEL_SUBDIR


class RunPaths(_PathLayout):
    """Artifact directory & file layout for a single run (`runs/<exp_name>/`)."""

    root: Path

    @classmethod
    def from_config(cls, cfg: DictConfig) -> RunPaths:
        return cls(root=Path(str(cfg.runs_root)) / str(cfg.exp_name))

    @classmethod
    def coerce(cls, run_dir: Path | RunPaths) -> RunPaths:
        return run_dir if isinstance(run_dir, RunPaths) else cls(root=run_dir)

    @property
    def checkpoints_dir(self) -> Path:
        return self.root / "checkpoints"

    @property
    def step0_dir(self) -> Path:
        return self.step_ckpt_dir(0)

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
    def runtime_versions_file(self) -> Path:
        return self.root / RUNTIME_VERSIONS_FILENAME

    @property
    def wandb_id_file(self) -> Path:
        return self.root / "wandb_id.txt"

    @property
    def train_log_file(self) -> Path:
        return self.root / TRAIN_LOG_FILENAME

    @property
    def metrics_file(self) -> Path:
        return self.root / "metrics.jsonl"

    @property
    def lora_stats_file(self) -> Path:
        return self.root / "lora_stats.jsonl"

    @property
    def trained_file(self) -> Path:
        return self.root / TRAINED_FILENAME

    @property
    def done_file(self) -> Path:
        return self.root / DONE_FILENAME

    @property
    def autopsy_svd_dir(self) -> Path:
        return self.root / AUTOPSY_SVD_DIRNAME

    @property
    def svd_trajectory_file(self) -> Path:
        return self.autopsy_svd_dir / SVD_TRAJECTORY_FILENAME

    @property
    def svd_summary_file(self) -> Path:
        return self.autopsy_svd_dir / SUMMARY_FILENAME

    @property
    def logit_lens_tracks_file(self) -> Path:
        return self.autopsy_svd_dir / LOGIT_LENS_TRACKS_FILENAME


class WorkspacePaths(_PathLayout):
    """Top-level workspace directories (`runs/`, `artifacts/`, `data/processed/`)."""

    runs_root: Path = Path(RUNS_DIRNAME)
    artifacts_root: Path = Path(ARTIFACTS_DIRNAME)
    processed_data_dir: Path = PROCESSED_DATA_DIR

    @classmethod
    def from_config(cls, cfg: DictConfig) -> WorkspacePaths:
        return cls(
            runs_root=Path(str(cfg.get("runs_root", RUNS_DIRNAME))),
            artifacts_root=Path(str(cfg.get("artifacts_root", ARTIFACTS_DIRNAME))),
        )

    def run(self, exp_name: str) -> RunPaths:
        return RunPaths(root=self.runs_root / str(exp_name))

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

    def eval_run_dirs(self, *, task: TaskName | str, n_samples: int) -> list[Path]:
        """All existing eval dumps for `task` at `n_samples` (any tag), sorted by name."""
        return sorted(self.evals_dir.glob(f"{task}_*_n{n_samples}"))

    def svd_bridge_dir(self, *, task: TaskName | str, tag: str) -> Path:
        """Output directory for one SVD bridge gate evaluation (`runs/evals/svd_bridge_*`)."""
        return self.evals_dir / f"{SVD_BRIDGE_DIRNAME}_{task}_{tag}"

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
    def step0_audit_summary_file(self) -> Path:
        return self.step0_audit_dir / SUMMARY_FILENAME

    @property
    def step0_audit_manual_check_file(self) -> Path:
        return self.step0_audit_dir / MANUAL_CHECK_FILENAME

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
    """Typed `.env` & OS environment configuration for tracking, caches, and GPU/Ray runtime.

    Each field is read from the upper-cased env var of the same name (`wandb_project` <-
    `WANDB_PROJECT`). A blank value (`KEY=`) always falls back to the field default.
    """

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding=TEXT_ENCODING,
        extra="ignore",
    )

    # 1. Tracking & HuggingFace Hub credentials (`SecretStr` prevents accidental secret logging)
    wandb_api_key: SecretStr | None = None
    wandb_entity: str | None = None
    wandb_project: str = DEFAULT_WANDB_PROJECT
    wandb_mode: str = "online"

    hf_token: SecretStr | None = None
    hf_backup_repo: str | None = None
    hf_sync_enabled: bool = True
    hf_sync_interval_minutes: int = 5

    # 2. Vast.ai resilience, watchdog & optional auto-stop (reads VAST_INSTANCE_ID or Vast's CONTAINER_ID)
    vast_api_key: SecretStr | None = None
    vast_instance_id: int | None = Field(
        default=None,
        validation_alias=AliasChoices(
            EnvVar.VAST_INSTANCE_ID.value, EnvVar.VAST_CONTAINER_ID.value
        ),
    )
    vast_auto_stop: bool = False
    stall_timeout_minutes: int = 25
    max_auto_retries: int = 2

    # 3. Disk & cache directories (CACHE_ROOT auto-derives sub-caches unless overridden)
    cache_root: Path | None = None
    hf_home: Path | None = None
    torch_home: Path | None = None
    vllm_cache_root: Path | None = None
    wandb_dir: Path | None = None
    ray_tmpdir: Path | None = None

    # 4. Distributed / GPU runtime stability (`verl` + `vLLM` + `Ray` + `Hydra`)
    cuda_visible_devices: str | None = None
    vllm_worker_multiproc_method: str = "spawn"
    tokenizers_parallelism: str = "false"
    hydra_full_error: str = "1"
    pythonunbuffered: str = "1"
    log_level: str = DEFAULT_LOG_LEVEL

    @field_validator("*", mode="before")
    @classmethod
    def _blank_falls_back_to_default(cls, v: Any, info: ValidationInfo) -> Any:
        if isinstance(v, str) and not v.strip() and info.field_name is not None:
            if info.field_name == "vast_instance_id":
                container_id = os.environ.get(EnvVar.VAST_CONTAINER_ID.value, "").strip()
                if container_id:
                    return container_id
            return cls.model_fields[info.field_name].default
        return v

    @staticmethod
    def _reveal(secret: SecretStr | None) -> str | None:
        return secret.get_secret_value() if secret is not None else None

    @property
    def wandb_api_key_value(self) -> str | None:
        return self._reveal(self.wandb_api_key)

    @property
    def hf_token_value(self) -> str | None:
        return self._reveal(self.hf_token)

    @property
    def vast_api_key_value(self) -> str | None:
        return self._reveal(self.vast_api_key)

    @staticmethod
    def _cfg_override(cfg_val: Any) -> str | None:
        """A non-null, non-blank Hydra config override, stripped; else `None`."""
        return None if is_null_like(cfg_val, blank_is_null=True) else str(cfg_val).strip()

    def resolve_wandb_project(self, cfg_val: Any = None) -> str:
        return self._cfg_override(cfg_val) or self.wandb_project

    def resolve_wandb_entity(self, cfg_val: Any = None) -> str | None:
        return self._cfg_override(cfg_val) or self.wandb_entity

    def resolve_wandb_target(self, logging_cfg: DictConfig) -> tuple[str, str | None]:
        """`(project, entity)` with Hydra `logging.wandb_*` overrides winning over the env."""
        return (
            self.resolve_wandb_project(logging_cfg.get(_CFG_WANDB_PROJECT)),
            self.resolve_wandb_entity(logging_cfg.get(_CFG_WANDB_ENTITY)),
        )

    def resolve_hf_backup_repo(self, cfg_val: Any = None) -> str | None:
        return self._cfg_override(cfg_val) or self.hf_backup_repo

    def resolve_hf_sync_enabled(self, cfg_val: Any = None) -> bool:
        if is_null_like(cfg_val):
            return self.hf_sync_enabled
        if isinstance(cfg_val, bool):
            return cfg_val
        return str(cfg_val).strip().lower() in _TRUTHY_TOKENS

    def resolved_cache_dirs(self) -> dict[str, Path]:
        """Resolve cache directories from explicit envvars or `CACHE_ROOT` subpaths."""
        mapping: dict[EnvVar, tuple[Path | None, str]] = {
            EnvVar.HF_HOME: (self.hf_home, "huggingface"),
            EnvVar.TORCH_HOME: (self.torch_home, "torch"),
            EnvVar.VLLM_CACHE_ROOT: (self.vllm_cache_root, "vllm"),
            EnvVar.WANDB_DIR: (self.wandb_dir, "wandb"),
            EnvVar.RAY_TMPDIR: (self.ray_tmpdir, "ray"),
        }
        out: dict[str, Path] = {}
        for env_var, (explicit, subdir) in mapping.items():
            if explicit is not None:
                out[env_var.value] = explicit
            elif self.cache_root is not None:
                out[env_var.value] = self.cache_root / subdir
        return out

    @staticmethod
    def _env_dict(
        required: dict[EnvVar, str], optional: dict[EnvVar, str | None]
    ) -> dict[str, str]:
        """Key by raw env var name, always keeping `required` and dropping unset `optional`."""
        env_map = {env_var.value: value for env_var, value in required.items()}
        env_map.update({env_var.value: value for env_var, value in optional.items() if value})
        return env_map

    def to_runtime_env(self) -> dict[str, str]:
        """Serialize resolved runtime, cache, and credential settings as an envvar dict."""
        env_map = self._env_dict(
            required={
                EnvVar.WANDB_PROJECT: self.wandb_project,
                EnvVar.WANDB_MODE: self.wandb_mode,
                EnvVar.VLLM_WORKER_MULTIPROC_METHOD: self.vllm_worker_multiproc_method,
                EnvVar.TOKENIZERS_PARALLELISM: self.tokenizers_parallelism,
                EnvVar.HYDRA_FULL_ERROR: self.hydra_full_error,
                EnvVar.PYTHONUNBUFFERED: self.pythonunbuffered,
            },
            optional={
                EnvVar.WANDB_API_KEY: self.wandb_api_key_value,
                EnvVar.WANDB_ENTITY: self.wandb_entity,
                EnvVar.HF_TOKEN: self.hf_token_value,
                EnvVar.HF_BACKUP_REPO: self.hf_backup_repo,
                EnvVar.CUDA_VISIBLE_DEVICES: self.cuda_visible_devices,
            },
        )
        env_map.update({name: str(path) for name, path in self.resolved_cache_dirs().items()})
        return env_map

    @staticmethod
    def _merge_runtime_env(target: MutableMapping[str, str], runtime_env: dict[str, str]) -> None:
        """Fill unset/blank keys from `runtime_env` and strip harmful blank GPU/cache vars."""
        for k, v in runtime_env.items():
            if not target.get(k, "").strip():
                target[k] = v
        for k in _BLANK_SENSITIVE_ENV_VARS:
            if k in target and not target[k].strip():
                target.pop(k, None)

    def apply_runtime_env(self, create_cache_dirs: bool = False) -> None:
        """Populate unset/blank `os.environ` keys from `.env`/defaults for in-process calls."""
        if create_cache_dirs:
            for path in self.resolved_cache_dirs().values():
                path.mkdir(parents=True, exist_ok=True)
        self._merge_runtime_env(os.environ, self.to_runtime_env())

    def build_wandb_env(
        self,
        *,
        exp_group: str,
        tags: list[str],
        cfg_project: Any = None,
        cfg_entity: Any = None,
        run_id: str | None = None,
    ) -> dict[str, str]:
        """W&B env for a child `verl` process (grouping, tags, and resume-by-id)."""
        return self._env_dict(
            required={
                EnvVar.WANDB_PROJECT: self.resolve_wandb_project(cfg_project),
                EnvVar.WANDB_MODE: self.wandb_mode,
                EnvVar.WANDB_RUN_GROUP: exp_group,
                EnvVar.WANDB_TAGS: ",".join(tags),
                EnvVar.WANDB_RESUME: WANDB_RESUME_ALLOW,
            },
            optional={
                EnvVar.WANDB_ENTITY: self.resolve_wandb_entity(cfg_entity),
                EnvVar.WANDB_API_KEY: self.wandb_api_key_value,
                EnvVar.WANDB_RUN_ID: run_id,
            },
        )

    def build_subprocess_env(self, updates: dict[str, str] | None = None) -> dict[str, str]:
        env = os.environ.copy()
        self._merge_runtime_env(env, self.to_runtime_env())
        if updates:
            env.update(updates)
        return env

    def masked_summary(self) -> dict[str, Any]:
        """Return human-readable resolved settings (keyed by env var) with secrets masked."""
        summary: dict[str, Any] = {}
        for name in type(self).model_fields:
            value = getattr(self, name)
            if isinstance(value, SecretStr):
                value = MASKED_SECRET
            elif isinstance(value, Path):
                value = str(value)
            summary[name.upper()] = value
        summary["RESOLVED_CACHES"] = {k: str(v) for k, v in self.resolved_cache_dirs().items()}
        return summary


# ---------------------------------------------------------------------------
# Structured Logging & Shared Artifact Sync
# ---------------------------------------------------------------------------
def configure_logging(level: int | str | None = None) -> None:
    """Configure consistent console logging across CLI and Hydra entrypoints."""
    resolved = (
        level if level is not None else os.environ.get(EnvVar.LOG_LEVEL.value, DEFAULT_LOG_LEVEL)
    )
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
    hf_token = env_cfg.hf_token_value
    api = HfApi(token=hf_token)
    ignore = list(HF_SYNC_IGNORE_PATTERNS)

    if sync_mode is SyncMode.PUSH:
        api.create_repo(
            repo_id=repo_id, repo_type=HF_DATASET_REPO_TYPE, private=True, exist_ok=True
        )
        targets = [Path(subpath)] if subpath else [workspace.init_adapters_dir, workspace.runs_root]
        for folder in targets:
            if folder.exists():
                api.upload_folder(
                    repo_id=repo_id,
                    repo_type=HF_DATASET_REPO_TYPE,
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
            repo_type=HF_DATASET_REPO_TYPE,
            local_dir=".",
            allow_patterns=allow,
            token=hf_token,
        )
        log.info("Pulled %s from hf://datasets/%s", allow, repo_id)
    return True
