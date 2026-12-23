"""Hydra-to-verl launcher enforcing Dr. GRPO invariants, Step-0 A_0 archival, W&B resume, and HF sync."""

from __future__ import annotations

import contextlib
import gzip
import importlib.metadata
import os
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf

from rlvr_analysis.config import (
    AdapterPaths,
    EnvSettings,
    RunPaths,
    WorkspacePaths,
    get_logger,
    optional_path,
    sync_hf_artifacts,
)
from rlvr_analysis.constants import (
    CONFIGS_DIR,
    DONE_MARKER_TEXT,
    DR_GRPO_LOSS_AGG_MODE,
    GENERATION_CONFIG_FILENAME,
    GRPO_ADV_ESTIMATOR,
    HYDRA_CONFIG_NAME,
    JSONL_GZ_SUFFIX,
    MASKED_SECRET,
    MODEL_CONFIG_FILENAME,
    PASSTHROUGH_CHAT_TEMPLATE,
    SECRET_ENV_VARS,
    STALL_EXIT_CODE,
    TEXT_ENCODING,
    TOKENIZER_CONFIG_FILENAME,
    UNTRACKED_GIT_SHA,
    VERIFIER_FILE,
    VERL_FULLFT_LOAD_FORMAT,
    VERL_LORA_LOAD_FORMAT,
    VERL_RESUME_MODE_AUTO,
    VERL_ROLLOUT_ENGINE,
    VERL_TRAINER_MODULE,
    WANDB_MILESTONE_TABLE_KEY,
    AlgoName,
    EnvVar,
    LoraADecayMode,
    PromptTemplate,
    SyncMode,
)
from rlvr_analysis.data.templates import stop_policy_for_template
from rlvr_analysis.data.verifiers import compute_score
from rlvr_analysis.io_utils import list_rollout_files, read_json_or_empty, write_json
from rlvr_analysis.train.init_lora import validate_lora_targets
from rlvr_analysis.train.telemetry import (
    archive_and_prune_checkpoints,
    build_rollout_metrics_jsonl,
    collect_verl_eval_table_rows,
    log_eval_table_to_wandb,
)

logger = get_logger(__name__)

# HuggingFace tokenizer / generation config keys patched in the `verl` model view
_CHAT_TEMPLATE_KEY = "chat_template"
_ADDED_TOKENS_DECODER_KEY = "added_tokens_decoder"
_TOKEN_CONTENT_KEY = "content"
_EOS_TOKEN_ID_KEY = "eos_token_id"
_VERL_LOGGERS_CONSOLE = "['console']"
_VERL_LOGGERS_CONSOLE_WANDB = "['console','wandb']"
_GZIP_COMPRESS_LEVEL = 6
_HF_PUSH_MAX_ATTEMPTS = 4
_HF_PUSH_BASE_BACKOFF_SEC = 5.0
_RUNTIME_VERSION_PACKAGES: tuple[str, ...] = ("verl", "vllm")
# Cap per-worker BLAS/OMP/Ray thread pools so Ray+vLLM+FSDP never hits container cgroup `pids.max`
# limits (e.g., 1536 on Vast.ai hosts). Values are only applied via `setdefault` so callers can override.
_CONTAINER_THREAD_ENV_DEFAULTS: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "RAY_num_server_call_thread": "1",
    "RAY_worker_num_grpc_internal_threads": "1",
}

# Explicit allowlist of `cfg.algo` keys intentionally not forwarded to `verl` CLI overrides.
# Enforced by `tests/test_invariants.py`: any new key under `configs/algo/dr_grpo.yaml` must
# either be consumed by `_build_algo_verl_overrides` or documented here.
UNFORWARDED_ALGO_KEYS: dict[str, str] = {
    "name": "Internal Hydra preset selector (validated by assert_dr_grpo_invariants).",
}


def collect_runtime_versions(
    packages: tuple[str, ...] = _RUNTIME_VERSION_PACKAGES,
) -> dict[str, str | None]:
    """Return installed distribution versions for key GPU runtime packages (`None` if absent)."""
    versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def push_hf_with_retries(
    sync_fn: Callable[[], Any],
    *,
    max_attempts: int = _HF_PUSH_MAX_ATTEMPTS,
    base_backoff_sec: float = _HF_PUSH_BASE_BACKOFF_SEC,
) -> None:
    """Run final HF Hub push with exponential backoff so transient Hub outages self-heal."""
    attempts = max(1, int(max_attempts))
    for attempt in range(attempts):
        try:
            sync_fn()
            return
        except Exception as exc:
            if attempt + 1 >= attempts:
                raise
            delay = base_backoff_sec * (2**attempt)
            logger.warning(
                "HF Hub push attempt %d/%d failed (%s); retrying in %.1fs...",
                attempt + 1,
                attempts,
                exc,
                delay,
            )
            if delay > 0:
                time.sleep(delay)


def _write_view_json(dst: Path, payload: dict[str, Any], src: Path) -> None:
    """Materialize a patched JSON config in the view dir (replacing any stale symlink)."""
    if dst.is_symlink():
        dst.unlink()
    if payload or src.exists():
        write_json(dst, payload)


def prepare_verl_model_dir(
    hf_path: str | Path,
    template: PromptTemplate | str,
    view_root: Path,
) -> Path:
    """Create a zero-copy symlink model directory with Base-model EOS & template alignment for verl."""
    tpl = PromptTemplate(template)
    candidate = Path(hf_path)
    if candidate.is_dir():
        src_dir = candidate.resolve()
    else:
        from huggingface_hub import snapshot_download

        src_dir = Path(snapshot_download(repo_id=str(hf_path))).resolve()

    def _find_special_id(tok_decoder: Any, token_str: str) -> int | None:
        if isinstance(tok_decoder, dict):
            for tid_str, meta in tok_decoder.items():
                if isinstance(meta, dict) and meta.get(_TOKEN_CONTENT_KEY) == token_str:
                    try:
                        return int(tid_str)
                    except ValueError:
                        continue
        return None

    slug = str(hf_path).strip("/").replace("/", "__")
    view_dir = (view_root / f"{slug}__{tpl}").resolve()
    view_dir.mkdir(parents=True, exist_ok=True)

    patched_names = {GENERATION_CONFIG_FILENAME, TOKENIZER_CONFIG_FILENAME}
    for item in src_dir.iterdir():
        if item.name in patched_names:
            continue
        dst = view_dir / item.name
        target = item.resolve()
        if dst.is_symlink() and dst.resolve() == target:
            continue
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        elif dst.is_dir():
            shutil.rmtree(dst)
        dst.symlink_to(target)

    tok_src = src_dir / TOKENIZER_CONFIG_FILENAME
    tok_cfg = read_json_or_empty(tok_src)
    if tpl in (PromptTemplate.NO_TEMPLATE, PromptTemplate.R1_THINK):
        tok_cfg[_CHAT_TEMPLATE_KEY] = PASSTHROUGH_CHAT_TEMPLATE
    _write_view_json(view_dir / TOKENIZER_CONFIG_FILENAME, tok_cfg, tok_src)

    model_cfg = read_json_or_empty(src_dir / MODEL_CONFIG_FILENAME)
    gen_src = src_dir / GENERATION_CONFIG_FILENAME
    gen_cfg = read_json_or_empty(gen_src)

    policy = stop_policy_for_template(tpl)
    decoder = tok_cfg.get(_ADDED_TOKENS_DECODER_KEY, {})
    policy_ids: list[int] = []
    for token in policy.stop_tokens:
        tid = _find_special_id(decoder, token)
        if tid is None:
            raise ValueError(
                f"Policy stop token {token!r} for template '{tpl}' not found in "
                f"{src_dir / TOKENIZER_CONFIG_FILENAME} ({_ADDED_TOKENS_DECODER_KEY})."
            )
        policy_ids.append(tid)

    raw_existing = gen_cfg.get(_EOS_TOKEN_ID_KEY, model_cfg.get(_EOS_TOKEN_ID_KEY))
    existing_ids: list[int] = []
    if isinstance(raw_existing, int):
        existing_ids.append(raw_existing)
    elif isinstance(raw_existing, list):
        existing_ids.extend(int(x) for x in raw_existing if isinstance(x, int))

    eos_ids: list[int] = []
    for tid in [*existing_ids, *policy_ids]:
        if tid not in eos_ids:
            eos_ids.append(tid)
    if eos_ids:
        gen_cfg[_EOS_TOKEN_ID_KEY] = eos_ids if len(eos_ids) > 1 else eos_ids[0]
    _write_view_json(view_dir / GENERATION_CONFIG_FILENAME, gen_cfg, gen_src)

    return view_dir


def assert_dr_grpo_invariants(cfg: DictConfig) -> None:
    """Hard-fail before spending GPU credits if any locked Post 1 invariant is violated."""
    if str(cfg.algo.name) != AlgoName.DR_GRPO.value:
        raise ValueError(f"launch_verl.py expects algo={AlgoName.DR_GRPO}, got '{cfg.algo.name}'.")
    if cfg.algo.adv_estimator != GRPO_ADV_ESTIMATOR:
        raise ValueError(
            f"adv_estimator must be '{GRPO_ADV_ESTIMATOR}', got '{cfg.algo.adv_estimator}'."
        )
    if bool(cfg.algo.norm_adv_by_std_in_grpo):
        raise ValueError("Dr. GRPO invariant violated: norm_adv_by_std_in_grpo must be False.")
    if cfg.algo.loss_agg_mode != DR_GRPO_LOSS_AGG_MODE:
        raise ValueError(
            f"Dr. GRPO invariant violated: loss_agg_mode must be '{DR_GRPO_LOSS_AGG_MODE}', "
            f"got '{cfg.algo.loss_agg_mode}'."
        )
    if int(cfg.algo.loss_scale_factor) != int(cfg.model.max_response_tokens):
        raise ValueError(
            "Dr. GRPO invariant violated: loss_scale_factor must equal model.max_response_tokens "
            f"({cfg.model.max_response_tokens}), got {cfg.algo.loss_scale_factor}."
        )
    if bool(cfg.algo.use_kl_loss) or float(cfg.algo.kl_loss_coef) != 0.0:
        raise ValueError("Dr. GRPO invariant violated: use_kl_loss must be False (beta=0.0).")
    lora_rank = int(cfg.lora.rank)
    if lora_rank < 0:
        raise ValueError(f"lora.rank must be >= 0 (0 for Full-FT), got {lora_rank}.")
    if lora_rank > 0:
        if bool(cfg.lora.merge):
            raise ValueError("verl LoRA invariant violated: lora.merge must be False.")
        validate_lora_targets(list(cfg.lora.target_modules))


def get_or_create_wandb_id(run_dir: Path | RunPaths) -> str:
    """Persist a stable W&B run ID so Vast.ai auto-resume continues the exact same W&B run."""
    paths = RunPaths.coerce(run_dir)
    if paths.wandb_id_file.exists():
        return paths.wandb_id_file.read_text(encoding=TEXT_ENCODING).strip()
    run_id = secrets.token_hex(4)
    paths.wandb_id_file.write_text(run_id + "\n", encoding=TEXT_ENCODING)
    return run_id


def _build_algo_verl_overrides(algo_cfg: Any, *, lora_alpha: float = 32.0) -> dict[str, Any]:
    """Map `cfg.algo` fields to exact `verl` CLI overrides (checked for completeness in CI)."""
    prompts_per_step = int(algo_cfg.prompts_per_step)
    betas_str = f"[{float(algo_cfg.adam_beta1)},{float(algo_cfg.adam_beta2)}]"
    overrides: dict[str, Any] = {
        "data.train_batch_size": prompts_per_step,
        # Unbiased Dr. GRPO objective (beta = 0.0 in both loss and reward)
        "algorithm.adv_estimator": algo_cfg.adv_estimator,
        "algorithm.norm_adv_by_std_in_grpo": algo_cfg.norm_adv_by_std_in_grpo,
        "algorithm.use_kl_in_reward": False,
        "actor_rollout_ref.actor.loss_agg_mode": algo_cfg.loss_agg_mode,
        "actor_rollout_ref.actor.loss_scale_factor": algo_cfg.loss_scale_factor,
        "actor_rollout_ref.actor.use_kl_loss": algo_cfg.use_kl_loss,
        "actor_rollout_ref.actor.kl_loss_coef": algo_cfg.kl_loss_coef,
        "actor_rollout_ref.actor.ppo_epochs": algo_cfg.ppo_epochs,
        "actor_rollout_ref.actor.clip_ratio": algo_cfg.clip_ratio,
        "actor_rollout_ref.actor.ppo_mini_batch_size": prompts_per_step,
        # Optimizer
        "actor_rollout_ref.actor.optim.lr": algo_cfg.lr,
        "actor_rollout_ref.actor.optim.betas": betas_str,
        "actor_rollout_ref.actor.optim.lr_warmup_steps": algo_cfg.warmup_steps,
        "actor_rollout_ref.actor.optim.weight_decay": algo_cfg.weight_decay,
        "actor_rollout_ref.actor.grad_clip": algo_cfg.grad_clip,
        # Rollout sampling & sampler-learner KL telemetry
        "actor_rollout_ref.rollout.n": algo_cfg.group_size,
        "actor_rollout_ref.rollout.temperature": algo_cfg.temperature,
        "actor_rollout_ref.rollout.top_p": algo_cfg.top_p,
        "actor_rollout_ref.rollout.calculate_log_probs": algo_cfg.calculate_log_probs,
    }
    lr_scheduler_raw = str(algo_cfg.lr_scheduler).strip().lower()
    min_lr_ratio = float(algo_cfg.min_lr_ratio)
    if lr_scheduler_raw in {"constant", "constant_with_warmup"}:
        pass
    elif lr_scheduler_raw in {"cosine", "cosine_with_warmup"}:
        if not (0.0 <= min_lr_ratio <= 1.0):
            raise ValueError(f"algo.min_lr_ratio must be in [0, 1], got {min_lr_ratio}")
        overrides["actor_rollout_ref.actor.optim.lr_scheduler_type"] = "cosine"
        overrides["actor_rollout_ref.actor.optim.min_lr_ratio"] = min_lr_ratio
    else:
        raise ValueError(
            f"Unsupported algo.lr_scheduler={algo_cfg.lr_scheduler!r}; "
            "expected 'constant_with_warmup' or 'cosine'."
        )
    path_decay_rel_norm = algo_cfg.lora_a_path_decay_rel_norm
    decay_mode = LoraADecayMode(algo_cfg.lora_a_path_decay_mode)
    spectral_cap_rel = algo_cfg.lora_b_spectral_cap_rel
    spectral_cap_w0_path = algo_cfg.lora_b_spectral_cap_w0_path
    reverse_lora_plus = bool(algo_cfg.reverse_lora_plus)
    reverse_lora_plus_mode = str(algo_cfg.reverse_lora_plus_mode)
    reverse_lora_plus_b_lr_mult = float(algo_cfg.reverse_lora_plus_b_lr_mult)
    if reverse_lora_plus_b_lr_mult <= 0.0:
        raise ValueError(
            f"algo.reverse_lora_plus_b_lr_mult must be positive, got {reverse_lora_plus_b_lr_mult}"
        )
    if reverse_lora_plus_mode not in {"adamw_fullft", "sgd_din"}:
        raise ValueError(
            f"Unsupported algo.reverse_lora_plus_mode={reverse_lora_plus_mode!r}; "
            "expected 'adamw_fullft' or 'sgd_din'."
        )

    active_custom_opts = sum(
        [
            path_decay_rel_norm is not None,
            spectral_cap_rel is not None,
            reverse_lora_plus,
        ]
    )
    if active_custom_opts > 1:
        raise ValueError(
            "algo.lora_a_path_decay_rel_norm, algo.lora_b_spectral_cap_rel, and "
            "algo.reverse_lora_plus are mutually exclusive."
        )

    if path_decay_rel_norm is not None:
        rel_norm = float(path_decay_rel_norm)
        if rel_norm <= 0.0:
            raise ValueError(f"algo.lora_a_path_decay_rel_norm must be > 0, got {rel_norm}")
        overrides["actor_rollout_ref.actor.optim.optimizer_impl"] = "rlvr_analysis.train.optimizers"
        overrides["actor_rollout_ref.actor.optim.optimizer"] = "AdamWPathDecayLoraA"
        overrides[
            "+actor_rollout_ref.actor.optim.override_optimizer_config.lora_a_target_rel_norm"
        ] = rel_norm
        overrides["+actor_rollout_ref.actor.optim.override_optimizer_config.lora_a_decay_mode"] = (
            decay_mode.value
        )
        # Keep LoRA weights as unflattened 2D tensors so AdamWPathDecayLoraA sees exact (r, d_in) rows.
        overrides["actor_rollout_ref.actor.fsdp_config.use_orig_params"] = True

    if spectral_cap_rel is not None:
        cap_rel = float(spectral_cap_rel)
        if cap_rel <= 0.0:
            raise ValueError(f"algo.lora_b_spectral_cap_rel must be > 0, got {cap_rel}")
        if not spectral_cap_w0_path:
            raise ValueError(
                "algo.lora_b_spectral_cap_rel requires algo.lora_b_spectral_cap_w0_path."
            )
        overrides["actor_rollout_ref.actor.optim.optimizer_impl"] = "rlvr_analysis.train.optimizers"
        overrides["actor_rollout_ref.actor.optim.optimizer"] = "AdamWSpectralCapLoraB"
        overrides["+actor_rollout_ref.actor.optim.override_optimizer_config.lora_alpha"] = float(
            lora_alpha
        )
        overrides["+actor_rollout_ref.actor.optim.override_optimizer_config.rel_sigma1_cap"] = (
            cap_rel
        )
        overrides["+actor_rollout_ref.actor.optim.override_optimizer_config.w0_sigma1_path"] = str(
            spectral_cap_w0_path
        )
        # Keep LoRA weights as unflattened 2D tensors so AdamWSpectralCapLoraB sees exact (A, B) pairs.
        overrides["actor_rollout_ref.actor.fsdp_config.use_orig_params"] = True

    if reverse_lora_plus:
        overrides["actor_rollout_ref.actor.optim.optimizer_impl"] = "rlvr_analysis.train.optimizers"
        overrides["actor_rollout_ref.actor.optim.optimizer"] = "AdamWReverseLoraPlus"
        overrides["+actor_rollout_ref.actor.optim.override_optimizer_config.shape_mode"] = (
            reverse_lora_plus_mode
        )
        if reverse_lora_plus_b_lr_mult != 1.0:
            overrides["+actor_rollout_ref.actor.optim.override_optimizer_config.b_lr_mult"] = (
                reverse_lora_plus_b_lr_mult
            )
        # Keep LoRA weights as unflattened 2D tensors so AdamWReverseLoraPlus sees exact (r, d_in).
        overrides["actor_rollout_ref.actor.fsdp_config.use_orig_params"] = True
    return overrides


def build_verl_command(
    cfg: DictConfig,
    run_dir: Path | RunPaths,
    model_path_override: str | Path | None = None,
    env_settings: EnvSettings | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Translate resolved Hydra config into exact `python -m verl.trainer.main_ppo` CLI args + env."""
    assert_dr_grpo_invariants(cfg)

    paths = RunPaths.coerce(run_dir)
    settings = env_settings or EnvSettings()
    geora_base_dir = optional_path(cfg.lora.get("geora_base_model_dir"))
    effective_model_path = (
        str(model_path_override)
        if model_path_override is not None
        else (str(geora_base_dir) if geora_base_dir is not None else str(cfg.model.hf_path))
    )

    is_full_ft = int(cfg.lora.rank) == 0
    target_modules_str = "[" + ",".join(str(m) for m in cfg.lora.target_modules) + "]"
    use_wandb = bool(cfg.logging.use_wandb)
    wandb_project, wandb_entity = settings.resolve_wandb_target(cfg.logging)

    model_overrides: dict[str, Any] = {
        "actor_rollout_ref.model.path": effective_model_path,
        "actor_rollout_ref.model.lora_rank": cfg.lora.rank,
        "actor_rollout_ref.rollout.load_format": (
            VERL_FULLFT_LOAD_FORMAT if is_full_ft else VERL_LORA_LOAD_FORMAT
        ),
        "actor_rollout_ref.model.enable_gradient_checkpointing": cfg.infra.gradient_checkpointing,
    }
    if not is_full_ft:
        # FSDP loads deterministic Step-0 A_0 offline adapter unmerged; load_format=safetensors
        # is required for vLLM LoRA sync. Note: `model.lora.merge` is Megatron-only in verl.
        model_overrides["actor_rollout_ref.model.lora_alpha"] = cfg.lora.alpha
        model_overrides["actor_rollout_ref.model.target_modules"] = target_modules_str
        model_overrides["actor_rollout_ref.model.lora_adapter_path"] = cfg.lora.init_adapter_dir

    verl_overrides: dict[str, Any] = {
        # Data
        "data.train_files": cfg.task.train_file,
        "data.val_files": cfg.task.val_file,
        "data.max_prompt_length": cfg.model.max_prompt_tokens,
        "data.max_response_length": cfg.model.max_response_tokens,
        "data.filter_overlong_prompts": True,
        "data.truncation": "error",
        "data.seed": cfg.seed,
        "data.dataloader_num_workers": int(cfg.infra.get("dataloader_num_workers", 2)),
        # Model & LoRA / Full-FT
        **model_overrides,
        # Algorithm, optimizer & rollout sampling (`cfg.algo`)
        **_build_algo_verl_overrides(
            cfg.algo,
            lora_alpha=float(cfg.lora.get("alpha", 32.0)),
        ),
        # Infra micro-batching, offloading & vLLM engine
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": cfg.infra.ppo_micro_batch_size_per_gpu,
        "actor_rollout_ref.actor.fsdp_config.param_offload": cfg.infra.param_offload,
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload": cfg.infra.optimizer_offload,
        "actor_rollout_ref.rollout.name": VERL_ROLLOUT_ENGINE,
        "actor_rollout_ref.rollout.tensor_model_parallel_size": cfg.infra.tensor_model_parallel_size,
        "actor_rollout_ref.rollout.gpu_memory_utilization": cfg.infra.vllm_gpu_memory_utilization,
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": cfg.infra.log_prob_micro_batch_size_per_gpu,
        # Qwen3-8B embed_tokens is 151936x4096 fp32 (~2.49 GB), exceeding verl's 2048 MB default bucket.
        "actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes": 4096,
        "actor_rollout_ref.rollout.val_kwargs.do_sample": True,
        "actor_rollout_ref.rollout.val_kwargs.temperature": cfg.eval.temperature,
        "actor_rollout_ref.rollout.val_kwargs.top_p": cfg.eval.top_p,
        "actor_rollout_ref.rollout.val_kwargs.n": cfg.eval.n_samples,
        "actor_rollout_ref.rollout.agent.num_workers": int(
            cfg.infra.get("rollout_agent_num_workers", 2)
        ),
        # Custom binary 0/1 rule verifier
        "custom_reward_function.path": VERIFIER_FILE,
        "custom_reward_function.name": compute_score.__name__,
        "reward.num_workers": int(cfg.infra.get("reward_num_workers", 2)),
        # Trainer, logging, checkpoints & rollout archiving
        "trainer.nnodes": cfg.infra.nnodes,
        "trainer.n_gpus_per_node": cfg.infra.n_gpus_per_node,
        "trainer.total_training_steps": cfg.task.total_steps,
        "trainer.test_freq": cfg.task.eval_freq,
        "trainer.save_freq": cfg.task.save_freq,
        "trainer.val_before_train": True,
        "trainer.resume_mode": cfg.infra.resume_mode,
        "trainer.default_local_dir": paths.checkpoints_dir,
        "trainer.rollout_data_dir": paths.rollouts_train_dir,
        "trainer.validation_data_dir": paths.rollouts_eval_dir,
        "trainer.logger": _VERL_LOGGERS_CONSOLE_WANDB if use_wandb else _VERL_LOGGERS_CONSOLE,
        "trainer.project_name": wandb_project,
        "trainer.experiment_name": cfg.exp_name,
    }
    if str(cfg.algo.lr_scheduler).strip().lower() in {"cosine", "cosine_with_warmup"}:
        verl_overrides["actor_rollout_ref.actor.optim.total_training_steps"] = int(
            cfg.task.total_steps
        )
    ray_num_cpus = cfg.infra.get("ray_num_cpus")
    if ray_num_cpus is not None:
        verl_overrides["ray_kwargs.ray_init.num_cpus"] = int(ray_num_cpus)
    # Verified zero-impact / mathematically identical throughput flags (opt-in per infra YAML):
    # - layered_summon=True switches verl vLLM sleep_level=1 (stops 32 GB base-weight CPU round-trips).
    # - use_dynamic_bsz=True packs variable-length rollouts; for Dr. GRPO seq-mean-token-sum-norm with
    #   fixed loss_scale_factor=2048, B_mb cancels algebraically identically across micro-batches.
    if is_full_ft:
        verl_overrides["actor_rollout_ref.rollout.layered_summon"] = False
    elif cfg.infra.get("layered_summon") is not None:
        verl_overrides["actor_rollout_ref.rollout.layered_summon"] = bool(cfg.infra.layered_summon)
    ckpt_save_contents = cfg.infra.get("checkpoint_save_contents")
    if ckpt_save_contents is not None:
        contents_str = "[" + ",".join(str(c) for c in ckpt_save_contents) + "]"
        verl_overrides["actor_rollout_ref.actor.checkpoint.save_contents"] = contents_str
    if cfg.infra.get("use_dynamic_bsz") is not None:
        verl_overrides["actor_rollout_ref.actor.use_dynamic_bsz"] = bool(cfg.infra.use_dynamic_bsz)
    if cfg.infra.get("ppo_max_token_len_per_gpu") is not None:
        verl_overrides["actor_rollout_ref.actor.ppo_max_token_len_per_gpu"] = int(
            cfg.infra.ppo_max_token_len_per_gpu
        )
    if cfg.infra.get("log_prob_use_dynamic_bsz") is not None:
        verl_overrides["actor_rollout_ref.rollout.log_prob_use_dynamic_bsz"] = bool(
            cfg.infra.log_prob_use_dynamic_bsz
        )
    if cfg.infra.get("log_prob_max_token_len_per_gpu") is not None:
        verl_overrides["actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu"] = int(
            cfg.infra.log_prob_max_token_len_per_gpu
        )
    cmd = [
        sys.executable,
        "-m",
        VERL_TRAINER_MODULE,
        *(f"{key}={value}" for key, value in verl_overrides.items()),
    ]

    env_updates = (
        settings.build_wandb_env(
            exp_group=str(cfg.exp_group),
            tags=[str(t) for t in cfg.logging.tags],
            cfg_project=wandb_project,
            cfg_entity=wandb_entity,
        )
        if use_wandb
        else {}
    )
    return cmd, env_updates


def compress_train_rollouts(
    rollout_dir: Path,
    keep_newest_uncompressed: bool = False,
) -> int:
    """Gzip raw step_*.jsonl rollout dumps (skipping the newest active file when mid-run)."""
    if not rollout_dir.exists():
        return 0

    files = list_rollout_files(rollout_dir, include_gzipped=False)
    targets = files[:-1] if keep_newest_uncompressed else files
    compressed = 0
    for jsonl in targets:
        gz_path = jsonl.with_suffix(JSONL_GZ_SUFFIX)
        with (
            jsonl.open("rb") as src,
            gzip.open(gz_path, "wb", compresslevel=_GZIP_COMPRESS_LEVEL) as dst,
        ):
            shutil.copyfileobj(src, dst)
        jsonl.unlink()
        compressed += 1
    return compressed


def _terminate_process_group(proc: subprocess.Popen[str], stop_ray: bool = False) -> None:
    """Terminate an entire POSIX process group (and optionally Ray workers) after a hang."""
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=3.0)
            return
        os.killpg(pgid, signal.SIGKILL)
    if stop_ray and shutil.which("ray"):
        with contextlib.suppress(Exception):
            subprocess.run(["ray", "stop", "--force"], check=False, capture_output=True, timeout=10)


def _run_with_tee_and_watcher(
    cmd: list[str],
    env: dict[str, str],
    paths: RunPaths,
    milestones: set[int],
    *,
    group_size: int = 8,
    poll_interval_sec: float = 15.0,
    stall_timeout_sec: float | None = None,
    hf_sync_interval_sec: float = 300.0,
    sync_fn: Callable[[], None] | None = None,
    stop_ray_on_stall: bool = False,
) -> int:
    """Stream verl output to console + `train.log`, pruning shards, syncing HF, and catching hangs."""
    stop_event = threading.Event()
    paths.root.mkdir(parents=True, exist_ok=True)
    last_output_ts = time.monotonic()
    last_hf_sync_ts = time.monotonic()
    last_synced_stats_size = (
        paths.lora_stats_file.stat().st_size if paths.lora_stats_file.exists() else 0
    )
    last_synced_log_size = (
        paths.train_log_file.stat().st_size if paths.train_log_file.exists() else 0
    )
    stalled = False
    proc_holder: list[subprocess.Popen[str]] = []

    def _watcher() -> None:
        nonlocal last_hf_sync_ts, last_synced_stats_size, last_synced_log_size, stalled
        while not stop_event.wait(poll_interval_sec):
            try:
                archive_and_prune_checkpoints(
                    ckpt_dir=paths.checkpoints_dir,
                    milestone_steps=milestones,
                    lora_stats_path=paths.lora_stats_file,
                    is_final=False,
                    require_verl_marker=True,
                )
                compress_train_rollouts(paths.rollouts_train_dir, keep_newest_uncompressed=True)

                now = time.monotonic()
                cur_stats_size = (
                    paths.lora_stats_file.stat().st_size if paths.lora_stats_file.exists() else 0
                )
                cur_log_size = (
                    paths.train_log_file.stat().st_size if paths.train_log_file.exists() else 0
                )
                has_new_progress = cur_stats_size > last_synced_stats_size or (
                    cur_stats_size == 0 and cur_log_size > last_synced_log_size
                )
                if (
                    sync_fn is not None
                    and has_new_progress
                    and (now - last_hf_sync_ts) >= hf_sync_interval_sec
                ):
                    build_rollout_metrics_jsonl(
                        rollout_train_dir=paths.rollouts_train_dir,
                        out_metrics_path=paths.metrics_file,
                        train_log_path=paths.train_log_file,
                        group_size=group_size,
                    )
                    sync_fn()
                    last_synced_stats_size = cur_stats_size
                    last_synced_log_size = cur_log_size
                    last_hf_sync_ts = now

                if (
                    stall_timeout_sec is not None
                    and stall_timeout_sec > 0
                    and proc_holder
                    and (now - last_output_ts) > stall_timeout_sec
                ):
                    stalled = True
                    logger.error(
                        "Detected verl stall (no output for %.1fs > %.1fs); terminating process group.",
                        now - last_output_ts,
                        stall_timeout_sec,
                    )
                    _terminate_process_group(proc_holder[0], stop_ray=stop_ray_on_stall)
                    return
            except Exception as exc:
                logger.warning("Live checkpoint watcher error: %s", exc)

    watcher = threading.Thread(target=_watcher, daemon=True)
    watcher.start()
    rc = 1
    try:
        with paths.train_log_file.open("a", encoding=TEXT_ENCODING) as log_fh:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            proc_holder.append(proc)
            assert proc.stdout is not None
            for line in proc.stdout:
                last_output_ts = time.monotonic()
                sys.stdout.write(line)
                sys.stdout.flush()
                log_fh.write(line)
                log_fh.flush()
            rc = proc.wait()
    finally:
        stop_event.set()
        watcher.join(timeout=5.0)

    if stalled:
        raise TimeoutError(f"verl stalled with no output for > {stall_timeout_sec}s")
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def run_verl_with_resilience(
    cmd: list[str],
    env: dict[str, str],
    paths: RunPaths,
    milestones: set[int],
    *,
    allow_auto_resume: bool = True,
    max_retries: int = 2,
    retry_backoff_sec: float = 15.0,
    group_size: int = 8,
    poll_interval_sec: float = 15.0,
    stall_timeout_sec: float | None = None,
    hf_sync_interval_sec: float = 300.0,
    sync_fn: Callable[[], None] | None = None,
    stop_ray_on_stall: bool = False,
) -> int:
    """Execute `verl` with stall detection, incremental HF sync, and bounded auto-resume retries."""
    effective_retries = max(0, int(max_retries)) if allow_auto_resume else 0
    for attempt in range(effective_retries + 1):
        try:
            return _run_with_tee_and_watcher(
                cmd=cmd,
                env=env,
                paths=paths,
                milestones=milestones,
                group_size=group_size,
                poll_interval_sec=poll_interval_sec,
                stall_timeout_sec=stall_timeout_sec,
                hf_sync_interval_sec=hf_sync_interval_sec,
                sync_fn=sync_fn,
                stop_ray_on_stall=stop_ray_on_stall,
            )
        except (TimeoutError, subprocess.CalledProcessError) as exc:
            archive_and_prune_checkpoints(
                ckpt_dir=paths.checkpoints_dir,
                milestone_steps=milestones,
                lora_stats_path=paths.lora_stats_file,
                is_final=False,
            )
            compress_train_rollouts(paths.rollouts_train_dir, keep_newest_uncompressed=False)
            if sync_fn is not None:
                with contextlib.suppress(Exception):
                    sync_fn()
            if attempt >= effective_retries:
                raise
            logger.warning(
                "Attempt %d/%d failed (%s); auto-resuming in %.1fs via resume_mode=auto...",
                attempt + 1,
                effective_retries + 1,
                exc,
                retry_backoff_sec,
            )
            time.sleep(retry_backoff_sec)
    return 1


def format_dry_run_command(cmd: list[str], env_updates: dict[str, str]) -> str:
    """Format the resolved `verl` CLI command and env exports for `--dry-run`, masking secrets."""
    lines = ["=== DRY RUN (verl command) ==="]
    for k, v in env_updates.items():
        rendered = MASKED_SECRET if k in SECRET_ENV_VARS else v
        lines.append(f"export {k}={shlex.quote(rendered)}")
    lines.append(" \\\n  ".join(shlex.quote(arg) for arg in cmd))
    return "\n".join(lines) + "\n"


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name=HYDRA_CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    ws = WorkspacePaths.from_config(cfg)
    paths = ws.run(str(cfg.exp_name))
    settings = EnvSettings()

    if bool(cfg.dry_run):
        cmd, env_updates = build_verl_command(cfg, paths, env_settings=settings)
        sys.stdout.write(format_dry_run_command(cmd, env_updates))
        return

    settings.apply_runtime_env(create_cache_dirs=True)

    def _push_hf() -> None:
        sync_hf_artifacts(
            SyncMode.PUSH,
            subpath=paths.root,
            repo=cfg.logging.get("hf_backup_repo"),
            cfg_enabled=cfg.logging.get("hf_sync_enabled"),
            settings=settings,
            ws=ws,
        )

    # If training already succeeded locally (TRAINED exists) but the final HF push failed earlier,
    # never relaunch verl from step 0 (latest/ was already finalized); just retry the push + DONE.
    if paths.trained_file.exists() and not paths.done_file.exists():
        logger.info(
            "Run %s already finished training (%s present); retrying final HF Hub sync only.",
            cfg.exp_name,
            paths.trained_file,
        )
        push_hf_with_retries(_push_hf)
        paths.done_file.write_text(DONE_MARKER_TEXT, encoding=TEXT_ENCODING)
        return

    geora_base_dir = optional_path(cfg.lora.get("geora_base_model_dir"))
    if geora_base_dir is not None and not geora_base_dir.is_dir():
        raise FileNotFoundError(
            f"Missing GeoRA residual base model at {geora_base_dir}. Run `rlvr init-lora` first."
        )
    view_dir = prepare_verl_model_dir(
        hf_path=str(geora_base_dir) if geora_base_dir is not None else str(cfg.model.hf_path),
        template=PromptTemplate(cfg.task.template),
        view_root=ws.model_views_dir,
    )
    cmd, env_updates = build_verl_command(
        cfg,
        paths,
        model_path_override=view_dir,
        env_settings=settings,
    )

    paths.root.mkdir(parents=True, exist_ok=True)
    paths.config_resolved_file.write_text(
        OmegaConf.to_yaml(cfg, resolve=True), encoding=TEXT_ENCODING
    )
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        git_sha = UNTRACKED_GIT_SHA
    paths.git_commit_file.write_text(git_sha + "\n", encoding=TEXT_ENCODING)
    write_json(paths.runtime_versions_file, collect_runtime_versions())

    is_full_ft = int(cfg.lora.rank) == 0
    if not is_full_ft:
        init_adapter = Path(str(cfg.lora.init_adapter_dir))
        if not AdapterPaths(root=init_adapter).has_weights():
            raise FileNotFoundError(
                f"Missing Step-0 A_0 adapter at {init_adapter}. Run `make init-lora` first."
            )
        if not paths.step0_dir.exists():
            shutil.copytree(init_adapter, paths.step0_dir)

    wandb_run_id: str | None = None
    if bool(cfg.logging.use_wandb):
        wandb_run_id = get_or_create_wandb_id(paths)
        env_updates[EnvVar.WANDB_RUN_ID.value] = wandb_run_id

    env = settings.build_subprocess_env(env_updates)
    for key, val in _CONTAINER_THREAD_ENV_DEFAULTS.items():
        env.setdefault(key, val)
    milestones = {int(s) for s in cfg.task.milestone_steps}

    stall_sec = (
        float(settings.stall_timeout_minutes) * 60.0 if settings.stall_timeout_minutes > 0 else None
    )
    logger.info("Starting %s (run_dir=%s)", cfg.exp_name, paths.root)
    exit_code = 0
    try:
        run_verl_with_resilience(
            cmd=cmd,
            env=env,
            paths=paths,
            milestones=milestones,
            allow_auto_resume=(str(cfg.infra.resume_mode) == VERL_RESUME_MODE_AUTO),
            max_retries=settings.max_auto_retries,
            group_size=int(cfg.algo.group_size),
            stall_timeout_sec=stall_sec,
            hf_sync_interval_sec=max(60.0, float(settings.hf_sync_interval_minutes) * 60.0),
            sync_fn=_push_hf,
            stop_ray_on_stall=True,
        )
    except (TimeoutError, subprocess.CalledProcessError) as exc:
        exit_code = (
            exc.returncode if isinstance(exc, subprocess.CalledProcessError) else STALL_EXIT_CODE
        )
        raise
    finally:
        n_gz = compress_train_rollouts(paths.rollouts_train_dir, keep_newest_uncompressed=False)
        n_metrics = build_rollout_metrics_jsonl(
            rollout_train_dir=paths.rollouts_train_dir,
            out_metrics_path=paths.metrics_file,
            train_log_path=paths.train_log_file,
            group_size=int(cfg.algo.group_size),
        )
        logger.info(
            "Gzipped %d rollout file(s); wrote %d step(s) to %s.",
            n_gz,
            n_metrics,
            paths.metrics_file,
        )
        archive_and_prune_checkpoints(
            ckpt_dir=paths.checkpoints_dir,
            milestone_steps=milestones,
            lora_stats_path=paths.lora_stats_file,
            is_final=(exit_code == 0),
        )
        if exit_code == 0:
            # Record durable local training completion before network uploads so a failed HF push
            # never triggers a full retrain on resume (only a sync retry).
            paths.trained_file.write_text(DONE_MARKER_TEXT, encoding=TEXT_ENCODING)
            if bool(cfg.logging.use_wandb) and bool(cfg.eval.get("log_wandb_table", True)):
                with contextlib.suppress(Exception):
                    table_rows = collect_verl_eval_table_rows(
                        paths.rollouts_eval_dir, milestone_steps=milestones
                    )
                    wandb_project, wandb_entity = settings.resolve_wandb_target(cfg.logging)
                    log_eval_table_to_wandb(
                        table_rows,
                        project=wandb_project,
                        entity=wandb_entity,
                        name=str(cfg.exp_name),
                        group=str(cfg.exp_group),
                        tags=[str(t) for t in cfg.logging.tags],
                        table_key=WANDB_MILESTONE_TABLE_KEY,
                        run_id=wandb_run_id,
                    )
            try:
                push_hf_with_retries(_push_hf)
            except Exception as exc:
                logger.error(
                    "Final HF Hub backup failed after retries (training preserved via %s; "
                    "re-running will retry sync only without retraining). Refusing to write %s: %s",
                    paths.trained_file,
                    paths.done_file,
                    exc,
                )
                raise
            # Write DONE only after final W&B table upload and HF Hub backup succeed, so
            # external watchers (`rlvr watch --auto-stop-on-done`) never stop mid-upload.
            paths.done_file.write_text(DONE_MARKER_TEXT, encoding=TEXT_ENCODING)
        else:
            try:
                _push_hf()
            except Exception as exc:
                logger.warning("Best-effort HF Hub backup after failed run failed: %s", exc)


if __name__ == "__main__":
    main()
