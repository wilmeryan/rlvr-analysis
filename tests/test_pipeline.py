"""Phase 0 CPU unit tests + GPU Kill Switch invariant tests for rlvr-analysis.

Run CPU suite before renting any GPU:
    make test
"""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from rlvr_analysis.autopsy.rollout_diff import compute_flip_matrix
from rlvr_analysis.data.build_kk import (
    NAME_POOL,
    build_kk_split,
    generate_unique_puzzle,
)
from rlvr_analysis.data.build_math import level_to_bucket, stratify_math_500
from rlvr_analysis.data.templates import VALID_TEMPLATES, render_prompt
from rlvr_analysis.data.verifiers import compute_score, extract_last_boxed, verify_kk, verify_math
from rlvr_analysis.eval.failure_modes import is_doom_loop, tag_failure_mode
from rlvr_analysis.train.launch_verl import (
    assert_dr_grpo_invariants,
    build_verl_command,
    compress_train_rollouts,
    get_or_create_wandb_id,
)
from rlvr_analysis.train.run_sft_replay import load_rollout_records

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


# ---------------------------------------------------------------------------
# 1. Verifiers (MATH & K&K pure binary 0/1)
# ---------------------------------------------------------------------------
def test_extract_last_boxed_nested() -> None:
    text = r"First try \boxed{1}. Actually \boxed{\frac{1 + \sqrt{5}}{2}}."
    assert extract_last_boxed(text) == r"\frac{1 + \sqrt{5}}{2}"
    assert extract_last_boxed("No boxed answer here.") is None


def test_verify_math_symbolic_equivalence() -> None:
    res_frac = verify_math(r"So the answer is \boxed{\frac{1}{2}}.", "0.5")
    assert res_frac["score"] == 1.0
    assert res_frac["parse_ok"] is True

    res_rad = verify_math(r"Therefore \boxed{2\sqrt{3}}", r"\sqrt{12}")
    assert res_rad["score"] == 1.0

    res_wrong = verify_math(r"Therefore \boxed{42}", "41")
    assert res_wrong["score"] == 0.0
    assert res_wrong["parse_ok"] is True

    res_unparsed = verify_math("The answer is 42 without box.", "42")
    assert res_unparsed["score"] == 0.0
    assert res_unparsed["parse_ok"] is False


def test_verify_kk_exact_assignment_and_parse_ok() -> None:
    gt = {"Alice": "knight", "Bob": "knave", "Chloe": "knight"}

    good = "Step by step...\nFinal Answer: Alice is a knight. Bob is a knave. Chloe is a knight."
    res = verify_kk(good, json.dumps(gt))
    assert res["score"] == 1.0
    assert res["parse_ok"] is True

    # Revision: last stated assignment should win
    revised = (
        "Assume Alice is a knave -> contradiction.\n"
        "<answer>Alice: knight, Bob: knave, Chloe: knight</answer>"
    )
    res_rev = verify_kk(revised, gt)
    assert res_rev["score"] == 1.0
    assert res_rev["parse_ok"] is True

    # Missing one character -> parse_ok=False, score=0.0
    partial = "Alice is a knight. Bob is a knave."
    res_partial = verify_kk(partial, gt)
    assert res_partial["score"] == 0.0
    assert res_partial["parse_ok"] is False

    # Parsed all but wrong on one -> parse_ok=True, score=0.0
    wrong = "Alice is a knight. Bob is a knight. Chloe is a knight."
    res_wrong = verify_kk(wrong, gt)
    assert res_wrong["score"] == 0.0
    assert res_wrong["parse_ok"] is True


def test_compute_score_verl_signature() -> None:
    out_m = compute_score("math", r"\boxed{7}", "7")
    assert out_m == {"score": 1.0, "parse_ok": 1.0}
    out_k = compute_score(
        "kk", "Alice is a knight. Bob is a knave.", '{"Alice":"knight","Bob":"knave"}'
    )
    assert out_k == {"score": 1.0, "parse_ok": 1.0}


# ---------------------------------------------------------------------------
# 2. Procedural K&K SAT Uniqueness, Zero Overlap, and MATH Stratification
# ---------------------------------------------------------------------------
def test_kk_generator_unique_sat_and_disjoint_names() -> None:
    assert "Zoe" not in NAME_POOL
    assert "Liam" not in NAME_POOL
    rng = random.Random(123)
    for n in (3, 4, 5, 6, 7):
        puzzle = generate_unique_puzzle(n, rng)
        assert puzzle["n_people"] == n
        assert len(puzzle["solution"]) == n


def test_kk_split_zero_train_val_overlap() -> None:
    val_df, val_sigs = build_kk_split(
        counts_by_n={3: 5, 4: 5, 7: 5},
        seed=9000,
        template="qwen_math",
        use_one_shot_n2=False,
        split="val",
    )
    train_df, train_sigs = build_kk_split(
        counts_by_n={3: 10, 4: 10},
        seed=1000,
        template="qwen_math",
        use_one_shot_n2=False,
        split="train",
        forbidden_signatures=val_sigs,
    )
    assert len(val_df) == 15
    assert len(train_df) == 20
    assert val_sigs.isdisjoint(train_sigs)
    assert set(val_df["extra_info"].apply(lambda x: x["difficulty"])) == {"n=3", "n=4", "n=7_ood"}


def test_math_stratification_and_templates() -> None:
    assert level_to_bucket("Level 1") == "easy_l1_2"
    assert level_to_bucket("Level 4") == "med_l3_4"
    assert level_to_bucket(5) == "hard_l5"

    fake_500 = (
        [{"problem": f"e{i}", "answer": str(i), "level": "Level 2"} for i in range(60)]
        + [{"problem": f"m{i}", "answer": str(i), "level": "Level 3"} for i in range(90)]
        + [{"problem": f"h{i}", "answer": str(i), "level": "Level 5"} for i in range(90)]
    )
    sampled = stratify_math_500(fake_500, {"easy_l1_2": 50, "med_l3_4": 75, "hard_l5": 75}, seed=42)
    assert len(sampled) == 200

    for tpl in VALID_TEMPLATES:
        p = render_prompt("What is 2+2?", task="math", template=tpl)
        assert "What is 2+2?" in p
        pk = render_prompt("Puzzle text", task="kk", template=tpl, use_one_shot_n2=True)
        assert "Zoe" in pk
        assert "Puzzle text" in pk


# ---------------------------------------------------------------------------
# 3. Failure-Mode Tagger & Flip Matrix
# ---------------------------------------------------------------------------
def test_failure_mode_tagger_and_flip_matrix() -> None:
    loop_text = ("Wait let me check if Alice is a knight or knave again. " * 12).strip()
    assert is_doom_loop(loop_text) is True
    assert tag_failure_mode(loop_text, reward=0.0, stop_reason="length") == "doom_loop"
    assert (
        tag_failure_mode("Normal reasoning cut off mid-sentence.", reward=0.0, stop_reason="length")
        == "max_tokens"
    )
    assert (
        tag_failure_mode("Clean wrong answer \\boxed{5}", reward=0.0, stop_reason="stop")
        == "clean_wrong"
    )
    assert (
        tag_failure_mode("Clean right answer \\boxed{4}", reward=1.0, stop_reason="stop")
        == "correct"
    )

    base = {
        "p1": {"reward": 0.0, "failure_mode": "doom_loop", "difficulty": "n=5"},
        "p2": {"reward": 1.0, "failure_mode": "correct", "difficulty": "n=3"},
    }
    rl = {
        "p1": {"reward": 1.0, "failure_mode": "correct", "difficulty": "n=5"},
        "p2": {"reward": 1.0, "failure_mode": "correct", "difficulty": "n=3"},
    }
    diff = compute_flip_matrix(base, rl)
    assert diff["flips"] == {"0->1": 1, "1->1": 1}
    assert diff["transitions"]["doom_loop -> correct"] == 1


# ---------------------------------------------------------------------------
# 4. Hydra Composition, Dr. GRPO Invariants, W&B Resume & Rollout Compression
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "exp",
    [
        "killswitch_kk",
        "killswitch_math",
        "post1_math_r1",
        "post1_math_r32",
        "post1_kk_r1",
        "post1_kk_r32",
    ],
)
def test_hydra_exp_presets_and_verl_command_invariants(exp: str, tmp_path: Path) -> None:
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(config_name="config", overrides=[f"+exp={exp}", "seed=2", "infra=h100_2gpu"])

    cmd, env = build_verl_command(cfg, tmp_path / cfg.exp_name)
    cmd_str = " ".join(cmd)

    # Hard Dr. GRPO & LoRA invariants
    assert "algorithm.adv_estimator=grpo" in cmd_str
    assert "algorithm.norm_adv_by_std_in_grpo=False" in cmd_str
    assert "actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm" in cmd_str
    assert "actor_rollout_ref.actor.loss_scale_factor=2048" in cmd_str
    assert "actor_rollout_ref.actor.use_kl_loss=False" in cmd_str
    assert "actor_rollout_ref.model.lora.merge=False" in cmd_str
    assert "actor_rollout_ref.rollout.calculate_log_probs=True" in cmd_str
    assert "lm_head" not in cmd_str
    assert "trainer.n_gpus_per_node=2" in cmd_str

    # W&B grouping & auto-resume env
    assert env["WANDB_PROJECT"] == "rlvr-analysis"
    assert env["WANDB_RUN_GROUP"] == cfg.exp_group
    assert env["WANDB_RESUME"] == "allow"
    assert f"r{cfg.lora.rank}" in env["WANDB_TAGS"]


def test_invariant_guard_rejects_bad_configs() -> None:
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        bad_std = compose(config_name="config", overrides=["algo.norm_adv_by_std_in_grpo=true"])
        bad_lm = compose(config_name="config", overrides=["lora.target_modules=[q_proj,lm_head]"])
        bad_scale = compose(config_name="config", overrides=["algo.loss_scale_factor=512"])
        bad_merge = compose(config_name="config", overrides=["lora.merge=true"])

    with pytest.raises(ValueError, match="norm_adv_by_std_in_grpo"):
        assert_dr_grpo_invariants(bad_std)
    with pytest.raises(ValueError, match="lm_head"):
        assert_dr_grpo_invariants(bad_lm)
    with pytest.raises(ValueError, match="loss_scale_factor"):
        assert_dr_grpo_invariants(bad_scale)
    with pytest.raises(ValueError, match=r"lora\.merge"):
        assert_dr_grpo_invariants(bad_merge)


def test_wandb_id_persistence_and_rollout_archive_roundtrip(tmp_path: Path) -> None:
    id1 = get_or_create_wandb_id(tmp_path)
    id2 = get_or_create_wandb_id(tmp_path)
    assert id1 == id2
    assert len(id1) == 8

    rdir = tmp_path / "rollouts_train"
    rdir.mkdir()
    sample = {"input": "Q?", "output": "A!", "score": 0.0}
    (rdir / "0001.jsonl").write_text(json.dumps(sample) + "\n")
    (rdir / "0002.jsonl").write_text(
        json.dumps({"input": "Q2?", "output": "A2!", "score": 1.0}) + "\n"
    )

    assert compress_train_rollouts(rdir) == 2
    assert (rdir / "0002.jsonl.gz").exists()
    with gzip.open(rdir / "0002.jsonl.gz", "rt") as fh:
        assert json.loads(fh.readline())["output"] == "A2!"

    # Unfiltered last-batch MLE replay loads the last file
    recs = load_rollout_records(rdir, mode="last_batch", filter_positive_only=False)
    assert len(recs) == 1
    assert recs[0]["completion"] == "A2!"

    # Chronological replay loads both right and wrong rollouts
    all_recs = load_rollout_records(rdir, mode="chrono", filter_positive_only=False)
    assert len(all_recs) == 2


# ---------------------------------------------------------------------------
# 5. Typer CLI (`rlvr`)
# ---------------------------------------------------------------------------
def test_typer_cli_help_and_dry_run(tmp_path: Path) -> None:
    import subprocess
    import sys

    from typer.testing import CliRunner

    from rlvr_analysis.cli import app

    runner = CliRunner()
    res_help = runner.invoke(app, ["--help"])
    assert res_help.exit_code == 0
    for cmd in ("train", "sweep", "data", "init-lora", "step0-audit", "sft-replay", "sync", "tmux"):
        assert cmd in res_help.stdout

    dry_out = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "rlvr_analysis.cli",
            "train",
            "--exp",
            "killswitch_kk",
            "--seed",
            "1",
            "--infra",
            "h100_1gpu",
            "--dry-run",
            "-o",
            f"runs_root={tmp_path}",
        ],
        text=True,
    )
    assert "actor_rollout_ref.actor.loss_scale_factor=2048" in dry_out
    assert "algorithm.norm_adv_by_std_in_grpo=False" in dry_out

    res_nb = runner.invoke(app, ["nb-clean", "--pattern", str(tmp_path / "*.ipynb")])
    assert res_nb.exit_code == 0
    assert "Cleaned outputs from 0 notebook(s)." in res_nb.stdout


def test_smoke_e2e_preset_and_cli_dry_run(tmp_path: Path) -> None:
    import subprocess
    import sys

    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(config_name="config", overrides=["+exp=smoke_e2e"])

    assert cfg.model.hf_path == "Qwen/Qwen3-0.6B-Base"
    assert cfg.lora.rank == 4
    assert cfg.task.total_steps == 3
    assert sum(int(v) for v in cfg.task.val_counts_by_n.values()) == 16

    cmd, _ = build_verl_command(cfg, tmp_path / cfg.exp_name)
    cmd_str = " ".join(cmd)
    assert "actor_rollout_ref.actor.loss_scale_factor=512" in cmd_str
    assert "algorithm.norm_adv_by_std_in_grpo=False" in cmd_str
    assert "actor_rollout_ref.model.lora.merge=False" in cmd_str

    smoke_out = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "rlvr_analysis.cli",
            "smoke-test",
            "--dry-run",
            "-o",
            f"runs_root={tmp_path}",
        ],
        text=True,
    )
    assert "Qwen/Qwen3-0.6B-Base" in smoke_out
    assert "trainer.total_training_steps=3" in smoke_out
