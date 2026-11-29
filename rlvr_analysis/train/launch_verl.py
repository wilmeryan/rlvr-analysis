"""Hydra-to-verl launcher enforcing Dr. GRPO invariants, Step-0 A_0 archival, W&B resume, and HF sync."""

from __future__ import annotations

import gzip
import json
import secrets
import shlex
import shutil
import subprocess
import sys
import threading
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


def compress_train_rollouts(rollout_dir: Path) -> int:
    """Gzip raw step_*.jsonl rollout dumps to keep 500-step archives at ~60 MB."""
    if not rollout_dir.exists():
        return 0
    compressed = 0
    for jsonl in sorted(rollout_dir.glob("*.jsonl")):
        gz_path = jsonl.with_suffix(".jsonl.gz")
        with jsonl.open("rb") as src, gzip.open(gz_path, "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)
        jsonl.unlink()
        compressed += 1
    return compressed


def _run_with_tee_and_watcher(
    cmd: list[str],
    env: dict[str, str],
    paths: RunPaths,
    milestones: set[int],
    poll_interval_sec: float = 15.0,
) -> int:
    """Stream verl stdout+stderr to both console and `train.log` while pruning old FSDP shards live."""
    stop_event = threading.Event()

    def _watcher() -> None:
        while not stop_event.wait(poll_interval_sec):
            try:
                archive_and_prune_checkpoints(
                    ckpt_dir=paths.checkpoints_dir,
                    milestone_steps=milestones,
                    lora_stats_path=paths.lora_stats_file,
                    is_final=False,
                )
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
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_fh.write(line)
                log_fh.flush()
            rc = proc.wait()
    finally:
        stop_event.set()
        watcher.join(timeout=5.0)

    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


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

    if bool(cfg.logging.use_wandb):
        env_updates["WANDB_RUN_ID"] = get_or_create_wandb_id(paths)

    env = settings.build_subprocess_env(env_updates)
    milestones = {int(s) for s in cfg.task.milestone_steps}
    logger.info("Starting %s (run_dir=%s)", cfg.exp_name, paths.root)
    exit_code = 0
    try:
        _run_with_tee_and_watcher(cmd=cmd, env=env, paths=paths, milestones=milestones)
    except subprocess.CalledProcessError as exc:
        exit_code = exc.returncode
        raise
    finally:
        n_gz = compress_train_rollouts(paths.rollouts_train_dir)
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
        try:
            sync_hf_artifacts(
                SyncMode.PUSH,
                subpath=paths.root,
                repo=cfg.logging.get("hf_backup_repo"),
                cfg_enabled=cfg.logging.get("hf_sync_enabled"),
                settings=settings,
                ws=ws,
            )
        except Exception as exc:
            logger.warning("HF Hub backup failed: %s", exc)


if __name__ == "__main__":
    main()
