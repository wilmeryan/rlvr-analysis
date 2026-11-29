"""Hydra-to-verl launcher enforcing Dr. GRPO invariants, Step-0 A_0 archival, W&B resume, and HF sync."""

from __future__ import annotations

import contextlib
import gzip
import json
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
    CONFIGS_DIR,
    ENDOFTEXT_TOKEN,
    IM_END_TOKEN,
    PASSTHROUGH_CHAT_TEMPLATE,
    VERIFIER_FILE,
    AlgoName,
    EnvSettings,
    PromptTemplate,
    RunPaths,
    SyncMode,
    WorkspacePaths,
    get_logger,
    sync_hf_artifacts,
)
from rlvr_analysis.train.init_lora import validate_lora_targets
from rlvr_analysis.train.telemetry import (
    archive_and_prune_checkpoints,
    build_rollout_metrics_jsonl,
    collect_verl_eval_table_rows,
    log_eval_table_to_wandb,
)

logger = get_logger(__name__)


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
                if isinstance(meta, dict) and meta.get("content") == token_str:
                    try:
                        return int(tid_str)
                    except ValueError:
                        continue
        return None

    slug = str(hf_path).strip("/").replace("/", "__")
    view_dir = (view_root / f"{slug}__{tpl}").resolve()
    view_dir.mkdir(parents=True, exist_ok=True)

    patched_names = {"generation_config.json", "tokenizer_config.json"}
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

    tok_src = src_dir / "tokenizer_config.json"
    tok_cfg: dict[str, Any] = (
        json.loads(tok_src.read_text(encoding="utf-8")) if tok_src.exists() else {}
    )
    if tpl in (PromptTemplate.NO_TEMPLATE, PromptTemplate.R1_THINK):
        tok_cfg["chat_template"] = PASSTHROUGH_CHAT_TEMPLATE
    tok_dst = view_dir / "tokenizer_config.json"
    if tok_dst.is_symlink():
        tok_dst.unlink()
    if tok_cfg or tok_src.exists():
        tok_dst.write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")

    cfg_src = src_dir / "config.json"
    model_cfg: dict[str, Any] = (
        json.loads(cfg_src.read_text(encoding="utf-8")) if cfg_src.exists() else {}
    )
    gen_src = src_dir / "generation_config.json"
    gen_cfg: dict[str, Any] = (
        json.loads(gen_src.read_text(encoding="utf-8")) if gen_src.exists() else {}
    )

    decoder = tok_cfg.get("added_tokens_decoder", {})
    im_end_id = _find_special_id(decoder, IM_END_TOKEN)
    eot_id = _find_special_id(decoder, ENDOFTEXT_TOKEN)
    raw_existing = gen_cfg.get("eos_token_id", model_cfg.get("eos_token_id"))
    existing_ids: list[int] = []
    if isinstance(raw_existing, int):
        existing_ids.append(raw_existing)
    elif isinstance(raw_existing, list):
        existing_ids.extend(int(x) for x in raw_existing if isinstance(x, int))

    eos_ids: list[int] = []
    for tid in [im_end_id, *existing_ids, eot_id]:
        if tid is not None and tid not in eos_ids:
            eos_ids.append(tid)
    if eos_ids:
        gen_cfg["eos_token_id"] = eos_ids if len(eos_ids) > 1 else eos_ids[0]

    gen_dst = view_dir / "generation_config.json"
    if gen_dst.is_symlink():
        gen_dst.unlink()
    if gen_cfg or gen_src.exists():
        gen_dst.write_text(json.dumps(gen_cfg, indent=2) + "\n", encoding="utf-8")

    return view_dir


def assert_dr_grpo_invariants(cfg: DictConfig) -> None:
    """Hard-fail before spending GPU credits if any locked Post 1 invariant is violated."""
    if str(cfg.algo.name) != AlgoName.DR_GRPO.value:
        raise ValueError(f"launch_verl.py expects algo={AlgoName.DR_GRPO}, got '{cfg.algo.name}'.")
    if cfg.algo.adv_estimator != "grpo":
        raise ValueError(f"adv_estimator must be 'grpo', got '{cfg.algo.adv_estimator}'.")
    if bool(cfg.algo.norm_adv_by_std_in_grpo):
        raise ValueError("Dr. GRPO invariant violated: norm_adv_by_std_in_grpo must be False.")
    if cfg.algo.loss_agg_mode != "seq-mean-token-sum-norm":
        raise ValueError(
            f"Dr. GRPO invariant violated: loss_agg_mode must be 'seq-mean-token-sum-norm', got '{cfg.algo.loss_agg_mode}'."
        )
    if int(cfg.algo.loss_scale_factor) != int(cfg.model.max_response_tokens):
        raise ValueError(
            "Dr. GRPO invariant violated: loss_scale_factor must equal model.max_response_tokens "
            f"({cfg.model.max_response_tokens}), got {cfg.algo.loss_scale_factor}."
        )
    if bool(cfg.algo.use_kl_loss) or float(cfg.algo.kl_loss_coef) != 0.0:
        raise ValueError("Dr. GRPO invariant violated: use_kl_loss must be False (beta=0.0).")
    if bool(cfg.lora.merge):
        raise ValueError("verl LoRA invariant violated: lora.merge must be False.")
    validate_lora_targets(list(cfg.lora.target_modules))


def get_or_create_wandb_id(run_dir: Path | RunPaths) -> str:
    """Persist a stable W&B run ID so Vast.ai auto-resume continues the exact same W&B run."""
    paths = run_dir if isinstance(run_dir, RunPaths) else RunPaths(run_dir)
    if paths.wandb_id_file.exists():
        return paths.wandb_id_file.read_text(encoding="utf-8").strip()
    run_id = secrets.token_hex(4)
    paths.wandb_id_file.write_text(run_id + "\n", encoding="utf-8")
    return run_id


def build_verl_command(
    cfg: DictConfig,
    run_dir: Path | RunPaths,
    model_path_override: str | Path | None = None,
    env_settings: EnvSettings | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Translate resolved Hydra config into exact `python -m verl.trainer.main_ppo` CLI args + env."""
    assert_dr_grpo_invariants(cfg)

    paths = run_dir if isinstance(run_dir, RunPaths) else RunPaths(run_dir)
    settings = env_settings or EnvSettings()
    effective_model_path = (
        str(model_path_override) if model_path_override is not None else str(cfg.model.hf_path)
    )

    prompts_per_step = int(cfg.algo.prompts_per_step)
    target_modules_str = "[" + ",".join(str(m) for m in cfg.lora.target_modules) + "]"
    use_wandb = bool(cfg.logging.use_wandb)
    logger_list = "['console','wandb']" if use_wandb else "['console']"
    wandb_project = settings.resolve_wandb_project(cfg.logging.get("wandb_project"))

    cmd = [
        sys.executable,
        "-m",
        "verl.trainer.main_ppo",
        # Data
        f"data.train_files={cfg.task.train_file}",
        f"data.val_files={cfg.task.val_file}",
        f"data.train_batch_size={prompts_per_step}",
        f"data.max_prompt_length={cfg.model.max_prompt_tokens}",
        f"data.max_response_length={cfg.model.max_response_tokens}",
        "data.filter_overlong_prompts=True",
        "data.truncation=error",
        f"data.seed={cfg.seed}",
        # Model & LoRA (load deterministic Step-0 A_0 offline adapter, merge=False)
        f"actor_rollout_ref.model.path={effective_model_path}",
        f"actor_rollout_ref.model.lora_rank={cfg.lora.rank}",
        f"actor_rollout_ref.model.lora_alpha={cfg.lora.alpha}",
        f"actor_rollout_ref.model.target_modules={target_modules_str}",
        f"actor_rollout_ref.model.lora_adapter_path={cfg.lora.init_adapter_dir}",
        f"actor_rollout_ref.model.lora.merge={cfg.lora.merge}",
        f"actor_rollout_ref.model.enable_gradient_checkpointing={cfg.infra.gradient_checkpointing}",
        # Unbiased Dr. GRPO objective
        f"algorithm.adv_estimator={cfg.algo.adv_estimator}",
        f"algorithm.norm_adv_by_std_in_grpo={cfg.algo.norm_adv_by_std_in_grpo}",
        f"actor_rollout_ref.actor.loss_agg_mode={cfg.algo.loss_agg_mode}",
        f"actor_rollout_ref.actor.loss_scale_factor={cfg.algo.loss_scale_factor}",
        f"actor_rollout_ref.actor.use_kl_loss={cfg.algo.use_kl_loss}",
        f"actor_rollout_ref.actor.kl_loss_coef={cfg.algo.kl_loss_coef}",
        f"actor_rollout_ref.actor.ppo_epochs={cfg.algo.ppo_epochs}",
        f"actor_rollout_ref.actor.clip_ratio={cfg.algo.clip_ratio}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={prompts_per_step}",
        f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={cfg.infra.ppo_micro_batch_size_per_gpu}",
        # Optimizer
        f"actor_rollout_ref.actor.optim.lr={cfg.algo.lr}",
        f"actor_rollout_ref.actor.optim.lr_warmup_steps={cfg.algo.warmup_steps}",
        f"actor_rollout_ref.actor.optim.weight_decay={cfg.algo.weight_decay}",
        f"actor_rollout_ref.actor.grad_clip={cfg.algo.grad_clip}",
        f"actor_rollout_ref.actor.fsdp_config.param_offload={cfg.infra.param_offload}",
        f"actor_rollout_ref.actor.fsdp_config.optimizer_offload={cfg.infra.optimizer_offload}",
        # vLLM rollout engine + sampler-learner KL telemetry
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.n={cfg.algo.group_size}",
        f"actor_rollout_ref.rollout.temperature={cfg.algo.temperature}",
        f"actor_rollout_ref.rollout.top_p={cfg.algo.top_p}",
        f"actor_rollout_ref.rollout.calculate_log_probs={cfg.algo.calculate_log_probs}",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={cfg.infra.tensor_model_parallel_size}",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={cfg.infra.vllm_gpu_memory_utilization}",
        f"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu={cfg.infra.log_prob_micro_batch_size_per_gpu}",
        "actor_rollout_ref.rollout.val_kwargs.do_sample=True",
        f"actor_rollout_ref.rollout.val_kwargs.temperature={cfg.eval.temperature}",
        f"actor_rollout_ref.rollout.val_kwargs.top_p={cfg.eval.top_p}",
        f"actor_rollout_ref.rollout.val_kwargs.n={cfg.eval.n_samples}",
        # Custom binary 0/1 rule verifier
        f"custom_reward_function.path={VERIFIER_FILE}",
        "custom_reward_function.name=compute_score",
        # Trainer, logging, checkpoints & rollout archiving
        f"trainer.nnodes={cfg.infra.nnodes}",
        f"trainer.n_gpus_per_node={cfg.infra.n_gpus_per_node}",
        f"trainer.total_training_steps={cfg.task.total_steps}",
        f"trainer.test_freq={cfg.task.eval_freq}",
        f"trainer.save_freq={cfg.task.save_freq}",
        "trainer.val_before_train=True",
        f"trainer.resume_mode={cfg.infra.resume_mode}",
        f"trainer.default_local_dir={paths.checkpoints_dir}",
        f"trainer.rollout_data_dir={paths.rollouts_train_dir}",
        f"trainer.validation_data_dir={paths.rollouts_eval_dir}",
        f"trainer.logger={logger_list}",
        f"trainer.project_name={wandb_project}",
        f"trainer.experiment_name={cfg.exp_name}",
    ]

    env_updates = (
        settings.build_wandb_env(
            exp_group=str(cfg.exp_group),
            tags=[str(t) for t in cfg.logging.tags],
            cfg_project=cfg.logging.get("wandb_project"),
            cfg_entity=cfg.logging.get("wandb_entity"),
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

    def _step_key(p: Path) -> tuple[int, str]:
        digits = "".join(ch for ch in p.stem if ch.isdigit())
        return (int(digits) if digits else 0, p.name)

    files = sorted(rollout_dir.glob("*.jsonl"), key=_step_key)
    targets = files[:-1] if keep_newest_uncompressed else files
    compressed = 0
    for jsonl in targets:
        gz_path = jsonl.with_suffix(".jsonl.gz")
        with jsonl.open("rb") as src, gzip.open(gz_path, "wb", compresslevel=6) as dst:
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
    stalled = False
    proc_holder: list[subprocess.Popen[str]] = []

    def _watcher() -> None:
        nonlocal last_hf_sync_ts, last_synced_stats_size, stalled
        while not stop_event.wait(poll_interval_sec):
            try:
                archive_and_prune_checkpoints(
                    ckpt_dir=paths.checkpoints_dir,
                    milestone_steps=milestones,
                    lora_stats_path=paths.lora_stats_file,
                    is_final=False,
                )
                compress_train_rollouts(paths.rollouts_train_dir, keep_newest_uncompressed=True)

                now = time.monotonic()
                cur_stats_size = (
                    paths.lora_stats_file.stat().st_size if paths.lora_stats_file.exists() else 0
                )
                if (
                    sync_fn is not None
                    and cur_stats_size > last_synced_stats_size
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
        with paths.train_log_file.open("a", encoding="utf-8") as log_fh:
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


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name="config")
def main(cfg: DictConfig) -> None:
    ws = WorkspacePaths.from_config(cfg)
    paths = ws.run(str(cfg.exp_name))
    settings = EnvSettings()

    if bool(cfg.dry_run):
        cmd, env_updates = build_verl_command(cfg, paths, env_settings=settings)
        lines = ["=== DRY RUN (verl command) ==="]
        lines.extend(f"export {k}={shlex.quote(v)}" for k, v in env_updates.items())
        lines.append(" \\\n  ".join(shlex.quote(arg) for arg in cmd))
        sys.stdout.write("\n".join(lines) + "\n")
        return

    settings.apply_runtime_env(create_cache_dirs=True)
    view_dir = prepare_verl_model_dir(
        hf_path=str(cfg.model.hf_path),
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
    paths.config_resolved_file.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        git_sha = "untracked"
    paths.git_commit_file.write_text(git_sha + "\n", encoding="utf-8")

    init_adapter = Path(str(cfg.lora.init_adapter_dir))
    if not (init_adapter / "adapter_model.safetensors").exists():
        raise FileNotFoundError(
            f"Missing Step-0 A_0 adapter at {init_adapter}. Run `make init-lora` first."
        )
    if not paths.step0_dir.exists():
        shutil.copytree(init_adapter, paths.step0_dir)

    wandb_run_id: str | None = None
    if bool(cfg.logging.use_wandb):
        wandb_run_id = get_or_create_wandb_id(paths)
        env_updates["WANDB_RUN_ID"] = wandb_run_id

    env = settings.build_subprocess_env(env_updates)
    milestones = {int(s) for s in cfg.task.milestone_steps}

    def _push_hf() -> None:
        sync_hf_artifacts(
            SyncMode.PUSH,
            subpath=paths.root,
            repo=cfg.logging.get("hf_backup_repo"),
            cfg_enabled=cfg.logging.get("hf_sync_enabled"),
            settings=settings,
            ws=ws,
        )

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
            allow_auto_resume=(str(cfg.infra.resume_mode) == "auto"),
            max_retries=settings.max_auto_retries,
            group_size=int(cfg.algo.group_size),
            stall_timeout_sec=stall_sec,
            hf_sync_interval_sec=max(60.0, float(settings.hf_sync_interval_minutes) * 60.0),
            sync_fn=_push_hf,
            stop_ray_on_stall=True,
        )
    except (TimeoutError, subprocess.CalledProcessError) as exc:
        exit_code = exc.returncode if isinstance(exc, subprocess.CalledProcessError) else 124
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
            paths.done_file.write_text("ok\n", encoding="utf-8")
            if bool(cfg.logging.use_wandb) and bool(cfg.eval.get("log_wandb_table", True)):
                with contextlib.suppress(Exception):
                    table_rows = collect_verl_eval_table_rows(
                        paths.rollouts_eval_dir, milestone_steps=milestones
                    )
                    log_eval_table_to_wandb(
                        table_rows,
                        project=settings.resolve_wandb_project(cfg.logging.get("wandb_project")),
                        entity=settings.resolve_wandb_entity(cfg.logging.get("wandb_entity")),
                        name=str(cfg.exp_name),
                        group=str(cfg.exp_group),
                        tags=[str(t) for t in cfg.logging.tags],
                        table_key="eval/milestone_rollout_samples",
                        run_id=wandb_run_id,
                    )
        try:
            _push_hf()
        except Exception as exc:
            logger.warning("HF Hub backup failed: %s", exc)


if __name__ == "__main__":
    main()
