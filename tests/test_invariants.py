"""Config-level guards for the locked scientific invariants in AGENTS.md (Dr. GRPO & LoRA contract).

`test_pipeline.py` checks the rendered verl command; these check the Hydra presets themselves
(every file in `configs/exp/`, so a newly added preset is covered automatically).
"""

from __future__ import annotations

import pytest

from rlvr_analysis.config import RunPaths
from rlvr_analysis.constants import (
    ATTN_LORA_MODULES,
    CONFIGS_DIR,
    DR_GRPO_LOSS_AGG_MODE,
    FORBIDDEN_LORA_TARGETS,
    GRPO_ADV_ESTIMATOR,
    MLP_LORA_MODULES,
    RUNTIME_VERSIONS_FILENAME,
    VERL_LORA_LOAD_FORMAT,
    AlgoName,
)
from rlvr_analysis.train.init_lora import validate_lora_targets
from rlvr_analysis.train.launch_verl import (
    UNFORWARDED_ALGO_KEYS,
    _build_algo_verl_overrides,
    assert_dr_grpo_invariants,
    build_verl_command,
    collect_runtime_versions,
)

ALL_EXPS = sorted(p.stem for p in (CONFIGS_DIR / "exp").glob("*.yaml"))
LORA_PRESETS = sorted(p.stem for p in (CONFIGS_DIR / "lora").glob("*.yaml"))
EXPECTED_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SMOKE_EXP = "smoke_e2e"


def test_exp_and_lora_presets_are_discovered() -> None:
    assert {"killswitch_kk", "post1_kk_r1", "post1_kk_r32", "post1_math_r32"} <= set(ALL_EXPS)
    assert LORA_PRESETS == ["full", "r1", "r32"]


@pytest.mark.parametrize("exp", ALL_EXPS)
def test_every_exp_preset_keeps_the_lora_diffing_contract(exp: str, compose_cfg) -> None:
    cfg = compose_cfg(f"+exp={exp}")
    assert cfg.model.dtype == "bfloat16"
    assert str(cfg.model.hf_path).endswith("-Base")
    if int(cfg.lora.rank) == 0:
        assert cfg.model.hf_path == "Qwen/Qwen3-8B-Base"
        assert cfg.model.max_response_tokens == 2048
        assert cfg.lora.init_adapter_dir is None
        return
    assert list(cfg.lora.target_modules) == EXPECTED_TARGETS
    assert set(cfg.lora.target_modules) == ATTN_LORA_MODULES | MLP_LORA_MODULES
    assert FORBIDDEN_LORA_TARGETS.isdisjoint(cfg.lora.target_modules)
    assert cfg.lora.alpha == 32
    assert cfg.lora.merge is False
    assert cfg.lora.dropout == 0.0
    if exp != SMOKE_EXP:
        assert cfg.model.hf_path == "Qwen/Qwen3-8B-Base"
        assert cfg.lora.rank in (1, 32)
        assert cfg.model.max_response_tokens == 2048


@pytest.mark.parametrize("exp", ALL_EXPS)
def test_every_rl_exp_preset_is_unbiased_dr_grpo(exp: str, compose_cfg) -> None:
    cfg = compose_cfg(f"+exp={exp}")
    if cfg.algo.name != AlgoName.DR_GRPO:
        assert cfg.algo.name == AlgoName.SFT_REPLAY
        with pytest.raises(ValueError, match="expects algo=dr_grpo"):
            assert_dr_grpo_invariants(cfg)
        return

    assert_dr_grpo_invariants(cfg)
    assert cfg.algo.adv_estimator == GRPO_ADV_ESTIMATOR
    assert cfg.algo.norm_adv_by_std_in_grpo is False
    assert cfg.algo.loss_agg_mode == DR_GRPO_LOSS_AGG_MODE
    assert cfg.algo.loss_scale_factor == cfg.model.max_response_tokens
    assert cfg.algo.use_kl_loss is False
    assert cfg.algo.kl_loss_coef == 0.0
    assert cfg.algo.ppo_epochs == 1  # strictly on-policy
    assert cfg.algo.calculate_log_probs is True  # KL(sampler || learner) telemetry
    assert cfg.algo.group_size >= 2  # a group of 1 has zero advantage


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("algo.norm_adv_by_std_in_grpo=true", "norm_adv_by_std_in_grpo"),
        ("algo.adv_estimator=gae", "adv_estimator"),
        ("algo.loss_agg_mode=token-mean", "loss_agg_mode"),
        ("algo.loss_scale_factor=512", "loss_scale_factor"),
        ("model.max_response_tokens=4096", "loss_scale_factor"),
        ("algo.use_kl_loss=true", "use_kl_loss"),
        ("algo.kl_loss_coef=0.001", "use_kl_loss"),
        ("lora.merge=true", r"lora\.merge"),
        ("lora.target_modules=[q_proj,lm_head]", "lm_head"),
        ("lora.target_modules=[q_proj,embed_tokens]", "embed_tokens"),
        ("algo=sft_replay", "expects algo=dr_grpo"),
    ],
)
def test_invariant_guard_blocks_every_locked_setting(
    override: str, message: str, compose_cfg, tmp_path
) -> None:
    overrides = [override]
    if override == "model.max_response_tokens=4096":
        # loss_scale_factor must stay pinned to MAX_TOKENS rather than drift independently
        overrides.append("algo.loss_scale_factor=2048")
    cfg = compose_cfg(*overrides)
    with pytest.raises(ValueError, match=message):
        assert_dr_grpo_invariants(cfg)
    # ...and the launcher refuses to even render a command
    with pytest.raises(ValueError, match=message):
        build_verl_command(cfg, tmp_path)


def test_validate_lora_targets() -> None:
    validate_lora_targets(EXPECTED_TARGETS)
    for forbidden in FORBIDDEN_LORA_TARGETS:
        with pytest.raises(ValueError, match="must exclude"):
            validate_lora_targets([*EXPECTED_TARGETS, forbidden])


@pytest.mark.parametrize("exp", [e for e in ALL_EXPS if e != SMOKE_EXP])
def test_seeds_share_the_same_step0_adapter_and_differ_only_in_run_identity(
    exp: str, compose_cfg
) -> None:
    """Post 3 cross-seed Gram matrices need seed 1 and seed 2 to start from the identical A_0."""
    s1, s2 = compose_cfg(f"+exp={exp}", "seed=1"), compose_cfg(f"+exp={exp}", "seed=2")
    assert s1.lora.init_adapter_dir == s2.lora.init_adapter_dir
    assert s1.lora.init_seed == s2.lora.init_seed
    assert s1.exp_name != s2.exp_name
    assert s1.exp_group == s2.exp_group
    assert s1.exp_name.endswith("_s1")
    assert s2.exp_name.endswith("_s2")
    # Same datasets for both seeds: only rollout/data-order randomness changes
    assert s1.task.train_file == s2.task.train_file
    assert s1.task.val_file == s2.task.val_file


def test_lora_presets_share_init_seed_but_not_adapter_dirs(compose_cfg) -> None:
    r1, r32 = compose_cfg("lora=r1").lora, compose_cfg("lora=r32").lora
    assert (r1.rank, r32.rank) == (1, 32)
    assert r1.alpha == r32.alpha == 32
    assert r1.init_seed == r32.init_seed
    assert r1.init_adapter_dir != r32.init_adapter_dir
    assert list(r1.target_modules) == list(r32.target_modules)


@pytest.mark.parametrize("exp", ALL_EXPS)
def test_milestones_are_reachable_and_checkpointed(exp: str, compose_cfg) -> None:
    """A milestone that is not a multiple of save_freq would never be written by verl."""
    task = compose_cfg(f"+exp={exp}").task
    milestones = [int(s) for s in task.milestone_steps]
    assert milestones == sorted(set(milestones))
    assert milestones[0] == 0
    assert milestones[-1] == task.total_steps
    intermediate = [s for s in milestones if 0 < s < task.total_steps]
    assert all(s % task.save_freq == 0 for s in intermediate)


def test_hydra_never_writes_to_root_outputs(compose_cfg) -> None:
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(version_base=None, config_dir=str(CONFIGS_DIR)):
        cfg = compose(
            config_name="config", overrides=["+exp=post1_kk_r32"], return_hydra_config=True
        )
    assert cfg.hydra.run.dir == "runs/post1_kk_r32_s1/hydra"
    assert cfg.hydra.job.chdir is False


def test_verl_launcher_consumes_every_algo_config_key(compose_cfg) -> None:
    """Every key under `cfg.algo` must be forwarded to verl or explicitly allowlisted."""
    cfg = compose_cfg("+exp=post1_kk_r32")
    declared_keys = {str(k) for k in cfg.algo}

    class _ReadTracker:
        def __init__(self, wrapped) -> None:
            self._wrapped = wrapped
            self.read_keys: set[str] = set()

        def __getattr__(self, name: str):
            self.read_keys.add(name)
            return getattr(self._wrapped, name)

    tracker = _ReadTracker(cfg.algo)
    overrides = _build_algo_verl_overrides(tracker)
    assert overrides  # sanity

    allowlisted = set(UNFORWARDED_ALGO_KEYS)
    dropped = declared_keys - tracker.read_keys - allowlisted
    assert not dropped, (
        f"cfg.algo keys silently dropped by launch_verl.py: {sorted(dropped)}. "
        "Forward them in `_build_algo_verl_overrides` or document them in `UNFORWARDED_ALGO_KEYS`."
    )
    stale_allowlist = allowlisted & tracker.read_keys
    assert not stale_allowlist, (
        f"Keys in UNFORWARDED_ALGO_KEYS are actually forwarded: {sorted(stale_allowlist)}"
    )
    unknown_allowlist = allowlisted - declared_keys
    assert not unknown_allowlist, (
        f"Keys in UNFORWARDED_ALGO_KEYS no longer exist in cfg.algo: {sorted(unknown_allowlist)}"
    )


def test_verl_launcher_forwards_betas_load_format_and_kl_reward(compose_cfg, tmp_path) -> None:
    rl_cfg = compose_cfg("+exp=post1_kk_r32")
    sft_cfg = compose_cfg("+exp=post1_kk_sft_last")

    # RL and SFT replay share the same AdamW betas in config and consume the same two keys.
    assert (float(rl_cfg.algo.adam_beta1), float(rl_cfg.algo.adam_beta2)) == (0.9, 0.95)
    assert (float(sft_cfg.algo.adam_beta1), float(sft_cfg.algo.adam_beta2)) == (
        float(rl_cfg.algo.adam_beta1),
        float(rl_cfg.algo.adam_beta2),
    )

    cmd, _ = build_verl_command(rl_cfg, tmp_path)
    assert "actor_rollout_ref.actor.optim.betas=[0.9,0.95]" in cmd
    assert f"actor_rollout_ref.rollout.load_format={VERL_LORA_LOAD_FORMAT}" in cmd
    assert "algorithm.use_kl_in_reward=False" in cmd

    # Overriding betas flows through to the CLI command rather than staying hardcoded.
    custom_cfg = compose_cfg("+exp=post1_kk_r32", "algo.adam_beta1=0.85", "algo.adam_beta2=0.98")
    custom_cmd, _ = build_verl_command(custom_cfg, tmp_path)
    assert "actor_rollout_ref.actor.optim.betas=[0.85,0.98]" in custom_cmd


def test_runtime_versions_collector_and_run_path(tmp_path) -> None:
    rp = RunPaths(root=tmp_path / "exp")
    assert rp.runtime_versions_file == tmp_path / "exp" / RUNTIME_VERSIONS_FILENAME

    versions = collect_runtime_versions(("pytest", "definitely_not_an_installed_pkg_xyz"))
    assert isinstance(versions["pytest"], str)
    assert versions["pytest"]
    assert versions["definitely_not_an_installed_pkg_xyz"] is None


def test_all_hydra_config_groups_compose_and_resolve(compose_cfg) -> None:
    """Every config group option in `configs/` must compose and resolve with zero broken interpolations."""
    from omegaconf import OmegaConf

    default_cfg = compose_cfg()
    OmegaConf.to_container(default_cfg, resolve=True)
    assert default_cfg.model.name == "qwen3_8b_base"
    assert default_cfg.algo.name == "dr_grpo"
    assert default_cfg.task.name == "kk"
    assert default_cfg.lora.rank == 32
    assert default_cfg.infra.name == "h100_1gpu"
    assert default_cfg.logging.use_wandb is True

    for group in ("model", "algo", "task", "lora", "infra", "logging"):
        options = sorted(p.stem for p in (CONFIGS_DIR / group).glob("*.yaml"))
        assert options, f"Empty Hydra config group: {group}"
        for opt in options:
            cfg = compose_cfg(f"{group}={opt}")
            OmegaConf.to_container(cfg, resolve=True)

    for exp in ALL_EXPS:
        cfg = compose_cfg(f"+exp={exp}")
        OmegaConf.to_container(cfg, resolve=True)

    offline = compose_cfg("logging=none")
    assert offline.logging.use_wandb is False
    assert offline.logging.hf_sync_enabled is False


def test_hydra_exp_presets_compose_cleanly_under_overrides(compose_cfg) -> None:
    """Overriding task, lora, rank, model, infra, or logging after `+exp=` must stay consistent."""
    # Swapping lora or task after +exp must update exp_group, exp_name, adapter dir, and default LR
    swapped_lora = compose_cfg("+exp=post1_kk_r32", "lora=r1")
    assert swapped_lora.exp_group == "post1_kk_r1"
    assert swapped_lora.exp_name == "post1_kk_r1_s1"
    assert swapped_lora.lora.init_adapter_dir == "artifacts/init_adapters/r1_seed42"
    assert swapped_lora.algo.lr == 3e-5

    swapped_task = compose_cfg("+exp=post1_kk_r32", "task=math")
    assert swapped_task.exp_group == "post1_math_r32"
    assert swapped_task.exp_name == "post1_math_r32_s1"

    swapped_ks = compose_cfg("+exp=killswitch_kk", "task=math")
    assert swapped_ks.exp_group == "killswitch_math"
    assert swapped_ks.exp_name == "killswitch_math_s1"

    swapped_sft = compose_cfg(
        "+exp=post1_kk_sft_last", "task=math", "lora=r1", "algo.mode=chrono", "seed=2"
    )
    assert swapped_sft.exp_group == "post1_math_sft_chrono_r1"
    assert swapped_sft.exp_name == "post1_math_sft_chrono_r1_from_post1_kk_r32_s1_s2"
    assert swapped_sft.lora.init_adapter_dir == "artifacts/init_adapters/r1_seed42"

    # Overriding lora.rank directly must keep init_adapter_dir and exp_name in sync
    custom_rank = compose_cfg("+exp=post1_kk_r32", "lora.rank=8")
    assert custom_rank.exp_name == "post1_kk_r8_s1"
    assert custom_rank.lora.init_adapter_dir == "artifacts/init_adapters/r8_seed42"

    smoke_rank = compose_cfg("+exp=smoke_e2e", "lora.rank=8", "infra=h100_1gpu", "logging=none")
    assert smoke_rank.lora.init_adapter_dir == "artifacts/init_adapters/smoke_r8_seed42"
    assert smoke_rank.infra.name == "h100_1gpu"
    assert smoke_rank.logging.use_wandb is False

    # Swapping model propagates max_response_tokens into Dr. GRPO's loss_scale_factor
    small_model = compose_cfg("+exp=post1_kk_r32", "model=qwen3_0p6b_base")
    assert small_model.algo.loss_scale_factor == 512


def test_cli_dry_run_never_creates_experiment_run_dir(tmp_path) -> None:
    """`--dry-run` must route Hydra metadata to `_hydra/dry_run`, never polluting `runs/<exp>`."""
    import subprocess
    import sys

    for cli_args, forbidden_dir in (
        (
            ["train", "--exp", "killswitch_kk", "--dry-run", "-o", f"runs_root={tmp_path}"],
            tmp_path / "killswitch_kk_s1",
        ),
        (
            ["smoke-test", "--dry-run", "-o", f"runs_root={tmp_path}"],
            tmp_path / "smoke_e2e_s1",
        ),
    ):
        subprocess.run(
            [sys.executable, "-m", "rlvr_analysis.cli", *cli_args],
            check=True,
            capture_output=True,
            text=True,
        )
        assert not forbidden_dir.exists(), f"Dry run created ghost run dir: {forbidden_dir}"


def test_h100_infra_presets_forward_verified_throughput_flags(compose_cfg, tmp_path) -> None:
    """H100 infra presets opt into layered_summon + dynamic micro-batching; gpu_24gb stays fixed."""
    for infra_name, expected_gpus in (("h100_1gpu", 1), ("h100_2gpu", 2), ("h100_4gpu", 4)):
        cfg = compose_cfg("+exp=post1_kk_r32", f"infra={infra_name}")
        cmd, _ = build_verl_command(cfg, tmp_path)
        assert f"trainer.n_gpus_per_node={expected_gpus}" in cmd
        assert "actor_rollout_ref.rollout.layered_summon=True" in cmd
        assert "actor_rollout_ref.actor.use_dynamic_bsz=True" in cmd
        assert "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24576" in cmd
        assert "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True" in cmd
        assert "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=32768" in cmd

    cfg_24 = compose_cfg("+exp=smoke_e2e", "infra=gpu_24gb")
    cmd_24, _ = build_verl_command(cfg_24, tmp_path)
    assert not any(arg.startswith("actor_rollout_ref.rollout.layered_summon=") for arg in cmd_24)
    assert not any(arg.startswith("actor_rollout_ref.actor.use_dynamic_bsz=") for arg in cmd_24)


def test_post2_init_ablation_presets_and_sweep_manifest(compose_cfg) -> None:
    """Post-2 A_0 init ablation presets isolate adapter dirs from Post-1 while sharing PG rollouts."""
    from pydantic import TypeAdapter

    from rlvr_analysis.constants import LoraInitMode
    from rlvr_analysis.schemas import SweepEntry

    post1_dirs = {
        str(compose_cfg(f"+exp={e}").lora.init_adapter_dir) for e in ("post1_kk_r1", "post1_kk_r32")
    }
    post2_exps = (
        ("post2_kk_r1_atten0p1", 1, LoraInitMode.KAIMING),
        ("post2_kk_r32_atten0p1", 32, LoraInitMode.KAIMING),
        ("post2_kk_r1_pglora0p1", 1, LoraInitMode.PGLORA),
        ("post2_kk_r32_pglora0p1", 32, LoraInitMode.PGLORA),
    )
    seen_dirs: set[str] = set()
    pg_files: set[str] = set()
    for exp_name, expected_rank, expected_mode in post2_exps:
        cfg = compose_cfg(f"+exp={exp_name}")
        assert cfg.post == "post2"
        assert int(cfg.lora.rank) == expected_rank
        assert LoraInitMode(cfg.lora.init_mode) is expected_mode
        assert float(cfg.lora.a0_scale) == pytest.approx(0.1)
        assert int(cfg.task.total_steps) == 250
        adapter_dir = str(cfg.lora.init_adapter_dir)
        assert adapter_dir not in post1_dirs
        assert adapter_dir not in seen_dirs
        seen_dirs.add(adapter_dir)
        if expected_mode is LoraInitMode.PGLORA:
            pg_files.add(str(cfg.lora.pg_rollouts_file))

    # Both r=1 and r=32 PG-LoRA presets share one deterministic Step-0 rollout file.
    assert pg_files == {"artifacts/init_adapters/step0_pg_rollouts_kk_s1.jsonl"}

    entries = TypeAdapter(list[SweepEntry]).validate_python(
        [{"exp": e, "seed": 1, "overrides": []} for e, _, _ in post2_exps]
    )
    assert [e.exp_name for e in entries] == [f"{e}_s1" for e, _, _ in post2_exps]


def test_post2_fullft_preset_command_and_hf_checkpoint_archival(compose_cfg, tmp_path) -> None:
    """Full-FT preset preserves all Dr. GRPO invariants, uses dummy load_format, and archives hf_model."""
    import json

    import numpy as np

    from rlvr_analysis.train.telemetry import archive_and_prune_checkpoints, save_safetensors_numpy

    cfg = compose_cfg("+exp=post2_kk_fullft")
    assert int(cfg.lora.rank) == 0
    assert float(cfg.algo.lr) == pytest.approx(1e-5)
    assert int(cfg.task.total_steps) == 250
    assert int(cfg.infra.n_gpus_per_node) == 4

    cmd, _ = build_verl_command(cfg, tmp_path / cfg.exp_name)
    assert "actor_rollout_ref.model.lora_rank=0" in cmd
    assert "actor_rollout_ref.rollout.load_format=dummy" in cmd
    assert "actor_rollout_ref.rollout.layered_summon=False" in cmd
    assert "actor_rollout_ref.actor.checkpoint.save_contents=[hf_model]" in cmd
    assert "actor_rollout_ref.actor.optim.lr=1e-05" in cmd
    assert not any(a.startswith("actor_rollout_ref.model.lora_adapter_path=") for a in cmd)
    assert not any(a.startswith("actor_rollout_ref.model.target_modules=") for a in cmd)

    # Full-FT hf_model milestone archival + pruning via hardlinks (zero disk doubling)
    ckpt_dir = tmp_path / "fullft_run" / "checkpoints"
    for step in (50, 150):
        hf_dir = ckpt_dir / f"global_step_{step}" / "actor" / "huggingface"
        hf_dir.mkdir(parents=True)
        (hf_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
        save_safetensors_numpy(
            {"w": np.ones((2, 2), dtype=np.float32)}, hf_dir / "model.safetensors", dtype="BF16"
        )
    (ckpt_dir / "latest_checkpointed_iteration.txt").write_text("150\n")

    archive_and_prune_checkpoints(
        ckpt_dir, milestone_steps={0, 150, 200, 250}, is_final=False, require_verl_marker=True
    )
    assert not (ckpt_dir / "global_step_50").exists()
    assert not (ckpt_dir / "step_50").exists()
    assert (ckpt_dir / "step_150" / "model.safetensors").exists()
    assert (ckpt_dir / "global_step_150").exists()


def test_post2_pathdecay_preset_forwards_custom_optimizer(compose_cfg, tmp_path) -> None:
    """Path-decay and A_0-only scaffold-decay presets keep stock r=32 Kaiming A_0 and wire optimizer."""
    cfg = compose_cfg("+exp=post2_kk_r32_pathdecay")
    assert cfg.lora.init_adapter_dir == "artifacts/init_adapters/r32_seed42"
    assert float(cfg.algo.lora_a_path_decay_rel_norm) == pytest.approx(1.0)
    assert str(cfg.algo.lora_a_path_decay_mode) == "full"

    cmd, _ = build_verl_command(cfg, tmp_path / cfg.exp_name)
    assert "actor_rollout_ref.actor.optim.optimizer_impl=rlvr_analysis.train.optimizers" in cmd
    assert "actor_rollout_ref.actor.optim.optimizer=AdamWPathDecayLoraA" in cmd
    assert (
        "+actor_rollout_ref.actor.optim.override_optimizer_config.lora_a_target_rel_norm=1.0" in cmd
    )
    assert "+actor_rollout_ref.actor.optim.override_optimizer_config.lora_a_decay_mode=full" in cmd
    assert "actor_rollout_ref.actor.fsdp_config.use_orig_params=True" in cmd

    cfg_scaf = compose_cfg("+exp=post2_kk_r32_scaffolddecay")
    assert cfg_scaf.lora.init_adapter_dir == "artifacts/init_adapters/r32_seed42"
    assert float(cfg_scaf.algo.lora_a_path_decay_rel_norm) == pytest.approx(0.2)
    assert str(cfg_scaf.algo.lora_a_path_decay_mode) == "a0_only"

    cmd_scaf, _ = build_verl_command(cfg_scaf, tmp_path / cfg_scaf.exp_name)
    assert (
        "+actor_rollout_ref.actor.optim.override_optimizer_config.lora_a_target_rel_norm=0.2"
        in cmd_scaf
    )
    assert (
        "+actor_rollout_ref.actor.optim.override_optimizer_config.lora_a_decay_mode=a0_only"
        in cmd_scaf
    )
    assert "actor_rollout_ref.actor.fsdp_config.use_orig_params=True" in cmd_scaf


def test_post2_atten0p3_preset_and_auto_stop_hold_lock(compose_cfg, tmp_path) -> None:
    """`post2_kk_r32_atten0p3` isolates 0.3x Kaiming on plain AdamW; hold lock defers only live PIDs."""
    import os

    from rlvr_analysis.ops import active_auto_stop_hold_pid

    cfg = compose_cfg("+exp=post2_kk_r32_atten0p3")
    assert float(cfg.lora.a0_scale) == pytest.approx(0.3)
    assert cfg.lora.init_adapter_dir == "artifacts/init_adapters/r32_atten0p3_seed42"
    assert cfg.algo.lora_a_path_decay_rel_norm is None

    cmd, _ = build_verl_command(cfg, tmp_path / cfg.exp_name)
    assert (
        "actor_rollout_ref.model.lora_adapter_path=artifacts/init_adapters/r32_atten0p3_seed42"
        in cmd
    )
    assert not any("AdamWPathDecayLoraA" in arg for arg in cmd)

    hold = tmp_path / "auto_stop_hold.pid"
    assert active_auto_stop_hold_pid(hold) is None
    # Own PID is never treated as an external queued waiter
    hold.write_text(f"{os.getpid()}\n")
    assert active_auto_stop_hold_pid(hold) is None
    # Stale dead PID is ignored (fail-safe: allows auto-stop)
    hold.write_text("99999999\n")
    assert active_auto_stop_hold_pid(hold) is None
    # Live external PID (parent process) defers auto-stop cleanly
    ppid = os.getppid()
    if ppid > 0 and ppid != os.getpid():
        hold.write_text(f"{ppid}\n")
        assert active_auto_stop_hold_pid(hold) == ppid


def test_post2_speccap_preset_forwards_custom_optimizer(compose_cfg, tmp_path) -> None:
    """`post2_kk_r32_speccap` keeps stock r=32 Kaiming A_0 and wires AdamWSpectralCapLoraB."""
    cfg = compose_cfg("+exp=post2_kk_r32_speccap")
    assert cfg.lora.init_adapter_dir == "artifacts/init_adapters/r32_seed42"
    assert float(cfg.algo.lora_b_spectral_cap_rel) == pytest.approx(0.02)
    assert str(cfg.algo.lora_b_spectral_cap_w0_path) == "artifacts/qwen3_8b_base_sigma1.json"
    assert cfg.algo.lora_a_path_decay_rel_norm is None

    cmd, _ = build_verl_command(cfg, tmp_path / cfg.exp_name)
    assert "actor_rollout_ref.actor.optim.optimizer_impl=rlvr_analysis.train.optimizers" in cmd
    assert "actor_rollout_ref.actor.optim.optimizer=AdamWSpectralCapLoraB" in cmd
    assert "+actor_rollout_ref.actor.optim.override_optimizer_config.lora_alpha=32.0" in cmd
    assert "+actor_rollout_ref.actor.optim.override_optimizer_config.rel_sigma1_cap=0.02" in cmd
    assert (
        "+actor_rollout_ref.actor.optim.override_optimizer_config.w0_sigma1_path="
        "artifacts/qwen3_8b_base_sigma1.json" in cmd
    )
    assert "actor_rollout_ref.actor.fsdp_config.use_orig_params=True" in cmd

    # Mutual exclusivity between path-decay and spectral-cap optimizers
    cfg_both = compose_cfg(
        "+exp=post2_kk_r32_speccap",
        "algo.lora_a_path_decay_rel_norm=1.0",
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_verl_command(cfg_both, tmp_path / "both")


def test_post2_geora_preset_routes_residual_base_model(compose_cfg, tmp_path) -> None:
    """`post2_kk_r32_geora` preserves Qwen3-8B-Base source contract and routes W_res to verl."""
    cfg = compose_cfg("+exp=post2_kk_r32_geora")
    assert str(cfg.lora.init_mode) == "geora"
    assert float(cfg.lora.geora_rho) == pytest.approx(0.2)
    assert cfg.lora.geora_base_model_dir == "artifacts/geora_base_models/qwen3_8b_base_r32_rho0p2"
    assert cfg.lora.init_adapter_dir == "artifacts/init_adapters/r32_geora_rho0p2_seed42"
    assert float(cfg.algo.lr) == pytest.approx(1e-4)

    cmd, _ = build_verl_command(cfg, tmp_path / cfg.exp_name)
    assert (
        "actor_rollout_ref.model.path=artifacts/geora_base_models/qwen3_8b_base_r32_rho0p2" in cmd
    )
    assert (
        "actor_rollout_ref.model.lora_adapter_path=artifacts/init_adapters/r32_geora_rho0p2_seed42"
        in cmd
    )


def test_reverse_lora_plus_forwards_custom_optimizer(compose_cfg, tmp_path) -> None:
    """`algo.reverse_lora_plus=true` wires AdamWReverseLoraPlus + shape_mode + use_orig_params."""
    cfg = compose_cfg(
        "+exp=post2_kk_r32_pglora0p1",
        "lora.a0_scale=1.0",
        "algo.reverse_lora_plus=true",
    )
    cmd, _ = build_verl_command(cfg, tmp_path / cfg.exp_name)
    assert "actor_rollout_ref.actor.optim.optimizer_impl=rlvr_analysis.train.optimizers" in cmd
    assert "actor_rollout_ref.actor.optim.optimizer=AdamWReverseLoraPlus" in cmd
    assert "+actor_rollout_ref.actor.optim.override_optimizer_config.shape_mode=adamw_fullft" in cmd
    assert "actor_rollout_ref.actor.fsdp_config.use_orig_params=True" in cmd

    cfg_conflict = compose_cfg(
        "+exp=post2_kk_r32_speccap",
        "algo.reverse_lora_plus=true",
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_verl_command(cfg_conflict, tmp_path / "conflict")
