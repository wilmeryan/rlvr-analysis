"""Config-level guards for the locked scientific invariants in AGENTS.md (Dr. GRPO & LoRA contract).

`test_pipeline.py` checks the rendered verl command; these check the Hydra presets themselves
(every file in `configs/exp/`, so a newly added preset is covered automatically).
"""

from __future__ import annotations

import pytest

from rlvr_analysis.constants import (
    ATTN_LORA_MODULES,
    CONFIGS_DIR,
    DR_GRPO_LOSS_AGG_MODE,
    FORBIDDEN_LORA_TARGETS,
    GRPO_ADV_ESTIMATOR,
    MLP_LORA_MODULES,
    AlgoName,
)
from rlvr_analysis.train.init_lora import validate_lora_targets
from rlvr_analysis.train.launch_verl import assert_dr_grpo_invariants, build_verl_command

ALL_EXPS = sorted(p.stem for p in (CONFIGS_DIR / "exp").glob("*.yaml"))
LORA_PRESETS = sorted(p.stem for p in (CONFIGS_DIR / "lora").glob("*.yaml"))
EXPECTED_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SMOKE_EXP = "smoke_e2e"


def test_exp_and_lora_presets_are_discovered() -> None:
    assert {"killswitch_kk", "post1_kk_r1", "post1_kk_r32", "post1_math_r32"} <= set(ALL_EXPS)
    assert LORA_PRESETS == ["r1", "r32"]


@pytest.mark.parametrize("exp", ALL_EXPS)
def test_every_exp_preset_keeps_the_lora_diffing_contract(exp: str, compose_cfg) -> None:
    cfg = compose_cfg(f"+exp={exp}")
    assert list(cfg.lora.target_modules) == EXPECTED_TARGETS
    assert set(cfg.lora.target_modules) == ATTN_LORA_MODULES | MLP_LORA_MODULES
    assert FORBIDDEN_LORA_TARGETS.isdisjoint(cfg.lora.target_modules)
    assert cfg.lora.alpha == 32
    assert cfg.lora.merge is False
    assert cfg.lora.dropout == 0.0
    assert cfg.model.dtype == "bfloat16"
    assert str(cfg.model.hf_path).endswith("-Base")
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
