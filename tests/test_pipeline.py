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
    assert res_frac.score == 1.0
    assert res_frac.parse_ok is True

    res_rad = verify_math(r"Therefore \boxed{2\sqrt{3}}", r"\sqrt{12}")
    assert res_rad.score == 1.0

    res_wrong = verify_math(r"Therefore \boxed{42}", "41")
    assert res_wrong.score == 0.0
    assert res_wrong.parse_ok is True

    res_unparsed = verify_math("The answer is 42 without box.", "42")
    assert res_unparsed.score == 0.0
    assert res_unparsed.parse_ok is False


def test_verify_kk_exact_assignment_and_parse_ok() -> None:
    gt = {"Alice": "knight", "Bob": "knave", "Chloe": "knight"}

    good = "Step by step...\nFinal Answer: Alice is a knight. Bob is a knave. Chloe is a knight."
    res = verify_kk(good, json.dumps(gt))
    assert res.score == 1.0
    assert res.parse_ok is True

    # Revision: last stated assignment should win
    revised = (
        "Assume Alice is a knave -> contradiction.\n"
        "<answer>Alice: knight, Bob: knave, Chloe: knight</answer>"
    )
    res_rev = verify_kk(revised, gt)
    assert res_rev.score == 1.0
    assert res_rev.parse_ok is True

    # Missing one character -> parse_ok=False, score=0.0
    partial = "Alice is a knight. Bob is a knave."
    res_partial = verify_kk(partial, gt)
    assert res_partial.score == 0.0
    assert res_partial.parse_ok is False

    # Parsed all but wrong on one -> parse_ok=True, score=0.0
    wrong = "Alice is a knight. Bob is a knight. Chloe is a knight."
    res_wrong = verify_kk(wrong, gt)
    assert res_wrong.score == 0.0
    assert res_wrong.parse_ok is True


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
    assert "Bram" not in NAME_POOL
    rng = random.Random(123)
    for n in (3, 4, 5, 6, 7):
        puzzle = generate_unique_puzzle(n, rng)
        assert puzzle.n_people == n
        assert len(puzzle.solution) == n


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
    assert diff.flips == {"0->1": 1, "1->1": 1}
    assert diff.transitions["doom_loop -> correct"] == 1
    assert [ex.prompt_id for ex in diff.flipped_examples] == ["p1"]
    assert diff.summary().to_row() == {
        "n_prompts": 2,
        "flips": {"0->1": 1, "1->1": 1},
        "transitions": {"doom_loop -> correct": 1, "correct -> correct": 1},
    }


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
    assert recs[0].completion == "A2!"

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


# ---------------------------------------------------------------------------
# 6. Official K-and-K Splits, Train-Eval ChatML Parity, EOS & SFT Restoration
# ---------------------------------------------------------------------------
def test_official_kk_and_perturbed_kk_formatting_and_grading() -> None:
    from rlvr_analysis.data.build_kk import extract_hf_kk_solution, format_hf_kk_rows

    rng = random.Random(2026)
    p8 = generate_unique_puzzle(8, rng)
    assert p8.n_people == 8
    assert len(p8.solution) == 8

    # Official K-and-K flip_role row (where knight_knave maps 'knight' -> 'knave' and 'knave' -> 'knight')
    flip_rec = {
        "quiz": (
            "A very special island is inhabited only by knaves and knights. "
            "Knaves always tell the truth, and knights always lie. "
            "You meet 2 inhabitants: Zoey, and Oliver."
        ),
        "names": ["Zoey", "Oliver"],
        "knight_knave": {"knight": "knave", "knave": "knight"},
        "solution": [False, True],
        "index": 0,
    }
    assert extract_hf_kk_solution(flip_rec) == {"Zoey": "knight", "Oliver": "knave"}
    flip_df = format_hf_kk_rows(
        [flip_rec],
        template="qwen_math",
        use_one_shot_n2=True,  # Must auto-disable knight/knave 1-shot when roles are flipped
        split="perturbed",
        perturbation="flip_role",
    )
    assert flip_df.iloc[0]["extra_info"]["difficulty"] == "n=2_flip_role"
    assert "Bram" not in flip_df.iloc[0]["prompt_text"]
    assert "Example:" not in flip_df.iloc[0]["prompt_text"]

    # Official perturbed-knights-and-knaves random_pair roles (even when all inhabitants share one role)
    gt_all_altruist = {"Alice": "altruist", "Bob": "altruist"}
    ok = verify_kk("Conclusion: **Alice:** an altruist, Bob -> altruist.", gt_all_altruist)
    assert ok.score == 1.0
    assert ok.parse_ok is True

    wrong = verify_kk("Conclusion: Alice is an altruist, Bob is an egoist.", gt_all_altruist)
    assert wrong.score == 0.0
    assert wrong.parse_ok is True


def test_train_eval_chatml_parity_and_post_turn_stripping() -> None:
    from rlvr_analysis.data.build_math import format_math_rows
    from rlvr_analysis.data.templates import build_prompt_messages, stop_strings_for_template

    for task in ("math", "kk"):
        msgs = build_prompt_messages("Test puzzle?", task=task, template="qwen_math")
        assert len(msgs) == 2
        assert msgs[0].role == "system"
        assert msgs[1].role == "user"
        rendered_chatml = (
            f"<|im_start|>{msgs[0].role}\n{msgs[0].content}<|im_end|>\n"
            f"<|im_start|>{msgs[1].role}\n{msgs[1].content}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        assert rendered_chatml == render_prompt("Test puzzle?", task=task, template="qwen_math")

    mdf = format_math_rows(
        [{"problem": "Compute 3+4.", "answer": "7", "level": "Level 1"}],
        template="qwen_math",
        split="val_200",
    )
    assert len(mdf.iloc[0]["prompt"]) == 2
    assert "<|im_start|>" not in mdf.iloc[0]["prompt"][1]["content"]

    qwen_stops, qwen_incl = stop_strings_for_template("qwen_math")
    assert "<|im_end|>" in qwen_stops
    assert qwen_incl is False
    r1_stops, r1_incl = stop_strings_for_template("r1_think")
    assert "</answer>" in r1_stops
    assert r1_incl is True

    # Base model multi-turn hallucination after <|im_end|> must NEVER overwrite true answer
    hallucinated_math = (
        "Step 1: 3+4=7. \\boxed{7}<|im_end|>\n"
        "<|im_start|>user\nWhat is 10+10?<|im_end|>\n"
        "<|im_start|>assistant\n\\boxed{20}"
    )
    res_m = verify_math(hallucinated_math, "7")
    assert res_m.score == 1.0
    assert res_m.extracted == "7"

    hallucinated_kk = (
        "Alice is a knight. Bob is a knave.<|im_end|>\n"
        "<|im_start|>user\nAnother puzzle...<|im_end|>\n"
        "<|im_start|>assistant\nAlice is a knave. Bob is a knight."
    )
    res_k = verify_kk(hallucinated_kk, {"Alice": "knight", "Bob": "knave"})
    assert res_k.score == 1.0
    assert res_k.parse_ok is True

    unclosed_r1 = "Thinking...</think><answer>Alice is a pioneer. Bob is a laggard."
    res_r1 = verify_kk(unclosed_r1, {"Alice": "pioneer", "Bob": "laggard"})
    assert res_r1.score == 1.0


def test_prepare_verl_model_dir_eos_and_passthrough_template(tmp_path: Path) -> None:
    from rlvr_analysis.train.launch_verl import PASSTHROUGH_CHAT_TEMPLATE, prepare_verl_model_dir

    mock_src = tmp_path / "mock_qwen3_base"
    mock_src.mkdir()
    (mock_src / "model.safetensors").write_bytes(b"fake_weights")
    (mock_src / "config.json").write_text(json.dumps({"eos_token_id": 151643}))
    (mock_src / "generation_config.json").write_text(json.dumps({"eos_token_id": 151643}))
    orig_tok_cfg = {
        "chat_template": "ORIGINAL_CHATML_TEMPLATE",
        "added_tokens_decoder": {
            "151643": {"content": "<|endoftext|>", "special": True},
            "151644": {"content": "<|im_start|>", "special": True},
            "151645": {"content": "<|im_end|>", "special": True},
        },
    }
    (mock_src / "tokenizer_config.json").write_text(json.dumps(orig_tok_cfg))

    view_qwen = prepare_verl_model_dir(mock_src, "qwen_math", tmp_path / "views")
    assert (view_qwen / "model.safetensors").is_symlink()
    gen_qwen = json.loads((view_qwen / "generation_config.json").read_text())
    tok_qwen = json.loads((view_qwen / "tokenizer_config.json").read_text())
    assert gen_qwen["eos_token_id"] == [151643, 151645]
    assert tok_qwen["chat_template"] == "ORIGINAL_CHATML_TEMPLATE"
    # Source cache directory must remain untouched
    assert json.loads((mock_src / "generation_config.json").read_text())["eos_token_id"] == 151643

    view_r1 = prepare_verl_model_dir(mock_src, "r1_think", tmp_path / "views")
    tok_r1 = json.loads((view_r1 / "tokenizer_config.json").read_text())
    assert tok_r1["chat_template"] == PASSTHROUGH_CHAT_TEMPLATE


def test_sft_replay_restores_stripped_chatml_prompts_and_eos(tmp_path: Path) -> None:
    import pandas as pd

    from rlvr_analysis.train.run_sft_replay import (
        _resolve_completion_eos_id,
        build_prompt_lookup,
        strip_chatml_special_tokens,
    )
    from rlvr_analysis.train.telemetry import _infer_difficulty

    full_prompt = render_prompt(
        "You meet 5 inhabitants: A, B, C, D, and E.", task="kk", template="qwen_math"
    )
    stripped_prompt = strip_chatml_special_tokens(full_prompt)
    assert "<|im_start|>" not in stripped_prompt

    pq_path = tmp_path / "train.parquet"
    pd.DataFrame([{"prompt_text": full_prompt}]).to_parquet(pq_path, index=False)
    lookup = build_prompt_lookup(pq_path)

    rdir = tmp_path / "rollouts_train"
    rdir.mkdir()
    (rdir / "1.jsonl").write_text(
        json.dumps({"input": stripped_prompt, "output": "Final Answer!<|im_end|>", "score": 1.0})
        + "\n"
    )
    # Test both exact Parquet lookup and fallback regex restoration
    recs_lookup = load_rollout_records(rdir, template="qwen_math", prompt_lookup=lookup)
    recs_regex = load_rollout_records(rdir, template="qwen_math", prompt_lookup=None)
    assert recs_lookup[0].prompt == full_prompt
    assert recs_regex[0].prompt == full_prompt
    assert recs_lookup[0].completion == "Final Answer!"

    class _BaseTok:
        eos_token_id = 151643
        unk_token_id = None

        @staticmethod
        def convert_tokens_to_ids(tok: str) -> int:
            return 151645 if tok == "<|im_end|>" else -1

    class _ChatTok:
        eos_token_id = 151645

    # Base models must train toward their trained native EOS (<|endoftext|>, 151643), never an
    # untrained <|im_end|> row under frozen lm_head; Chat models naturally use their own 151645.
    assert _resolve_completion_eos_id(_BaseTok(), "qwen_math") == 151643
    assert _resolve_completion_eos_id(_BaseTok(), "no_template") == 151643
    assert _resolve_completion_eos_id(_BaseTok(), "r1_think") == 151643
    assert _resolve_completion_eos_id(_ChatTok(), "qwen_math") == 151645

    # Ensure 1-shot n=2 prefix never shadows the actual puzzle n in telemetry._infer_difficulty
    one_shot_prompt = render_prompt(
        "A very special island... You meet 5 inhabitants: A, B, C, D, and E.",
        task="kk",
        template="qwen_math",
        use_one_shot_n2=True,
    )
    assert _infer_difficulty({}, one_shot_prompt) == "n=5"


def test_pass_at_k_curve_and_numeric_sft_window(tmp_path: Path) -> None:
    from rlvr_analysis.eval.eval_checkpoint import compute_pass_at_k_curve
    from rlvr_analysis.train.run_sft_replay import load_rollout_steps

    curve = compute_pass_at_k_curve([(64, 0), (64, 2), (64, 64)])
    assert set(curve.keys()) == {"1", "2", "4", "8", "16", "32", "64"}
    assert curve["64"] > curve["16"] > curve["1"]

    # Ensure unpadded step filenames (2.jsonl.gz vs 10.jsonl.gz) sort numerically, not lexicographically
    rdir = tmp_path / "rollouts_train"
    rdir.mkdir()
    for s in (1, 2, 9, 10, 11):
        with gzip.open(rdir / f"{s}.jsonl.gz", "wt", encoding="utf-8") as fh:
            fh.write(json.dumps({"input": f"P{s}", "output": f"C{s}", "score": 1.0}) + "\n")

    last_one = load_rollout_records(rdir, mode="last_batch")
    assert len(last_one) == 1
    assert last_one[0].completion == "C11"

    last_win = load_rollout_steps(rdir, mode="last_window", window_steps=3)
    assert [step for step, _ in last_win] == [9, 10, 11]


def test_safetensors_lora_telemetry_diff_knockout_and_pruning(tmp_path: Path) -> None:
    import numpy as np

    from rlvr_analysis.train.telemetry import (
        archive_and_prune_checkpoints,
        build_rollout_metrics_jsonl,
        compare_lora_checkpoints,
        compute_lora_step_stats,
        create_masked_lora_adapter,
        load_safetensors_as_fp32,
        save_safetensors_numpy,
    )

    def _write_adapter(path: Path, rank: int, alpha: int, tensors: dict[str, np.ndarray]) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "adapter_config.json").write_text(
            json.dumps({"r": rank, "lora_alpha": alpha, "target_modules": ["q_proj", "down_proj"]})
        )
        save_safetensors_numpy(tensors, path / "adapter_model.safetensors", dtype="BF16")

    rng = np.random.default_rng(7)
    a0_q = rng.standard_normal((4, 16), dtype=np.float32)
    a0_d = rng.standard_normal((4, 16), dtype=np.float32)
    b0 = np.zeros((12, 4), dtype=np.float32)

    ckpt_dir = tmp_path / "run" / "checkpoints"
    step0 = ckpt_dir / "step_0"
    _write_adapter(
        step0,
        rank=4,
        alpha=32,
        tensors={
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": a0_q,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": b0,
            "base_model.model.model.layers.2.mlp.down_proj.lora_A.weight": a0_d,
            "base_model.model.model.layers.2.mlp.down_proj.lora_B.weight": b0,
        },
    )

    # Check BF16 round-trip accuracy
    loaded0 = load_safetensors_as_fp32(step0 / "adapter_model.safetensors")
    assert np.allclose(
        loaded0["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"], a0_q, atol=2e-2
    )

    # Simulate verl writing global_step_10 and global_step_20 with heavy optimizer shards
    for step, scale in ((10, 0.5), (20, 1.0)):
        gs = ckpt_dir / f"global_step_{step}"
        (gs / "actor" / "optim_shard.pt").parent.mkdir(parents=True, exist_ok=True)
        (gs / "actor" / "optim_shard.pt").write_bytes(b"heavy_optim_state")
        ak_q = a0_q + scale * rng.standard_normal((4, 16), dtype=np.float32)
        bk_q = scale * rng.standard_normal((12, 4), dtype=np.float32)
        ak_d = a0_d.copy()  # zero A rotation on down_proj
        bk_d = np.outer(
            np.ones(12, dtype=np.float32), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        )
        _write_adapter(
            gs / "actor" / "lora_adapter",
            rank=4,
            alpha=32,
            tensors={
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": ak_q,
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": bk_q,
                "base_model.model.model.layers.2.mlp.down_proj.lora_A.weight": ak_d,
                "base_model.model.model.layers.2.mlp.down_proj.lora_B.weight": bk_d,
            },
        )

    lora_stats_path = tmp_path / "run" / "lora_stats.jsonl"
    milestones = {0, 10, 20}

    # Mid-run prune (is_final=False): deletes global_step_10, keeps global_step_20 intact for resume!
    archive_and_prune_checkpoints(
        ckpt_dir, milestones, lora_stats_path=lora_stats_path, is_final=False
    )
    assert not (ckpt_dir / "global_step_10").exists()
    assert (ckpt_dir / "global_step_20" / "actor" / "optim_shard.pt").exists()
    assert (ckpt_dir / "step_10" / "adapter_model.safetensors").exists()
    assert (ckpt_dir / "step_20" / "adapter_model.safetensors").exists()

    # Final prune (is_final=True): moves global_step_20 (with optim) into checkpoints/latest/
    archive_and_prune_checkpoints(
        ckpt_dir, milestones, lora_stats_path=lora_stats_path, is_final=True
    )
    assert not (ckpt_dir / "global_step_20").exists()
    assert (ckpt_dir / "latest" / "actor" / "optim_shard.pt").exists()

    stats_20 = compute_lora_step_stats(step0, ckpt_dir / "step_20", step=20)
    assert len(stats_20) == 2
    down_row = next(r for r in stats_20 if r.module == "down_proj")
    assert down_row.cos_A_A0 > 0.999
    assert abs(down_row.stable_rank - 1.0) < 1e-4  # rank-1 outer product B -> stable_rank == 1

    # Verify cross-rank compare_lora_checkpoints matches dense Frobenius cosine
    r1_ckpt = tmp_path / "r1_ckpt"
    a1_q = rng.standard_normal((1, 16), dtype=np.float32)
    b1_q = rng.standard_normal((12, 1), dtype=np.float32)
    _write_adapter(
        r1_ckpt,
        rank=1,
        alpha=32,
        tensors={
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": a1_q,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": b1_q,
        },
    )
    diff_rows = compare_lora_checkpoints(ckpt_dir / "step_20", r1_ckpt)
    assert len(diff_rows) == 1
    t20 = load_safetensors_as_fp32(ckpt_dir / "step_20" / "adapter_model.safetensors")
    t1 = load_safetensors_as_fp32(r1_ckpt / "adapter_model.safetensors")
    dw_20 = (32.0 / 4.0) * (
        t20["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"]
        @ t20["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]
    )
    dw_1 = 32.0 * (
        t1["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"]
        @ t1["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]
    )
    dense_cos = float(np.sum(dw_20 * dw_1) / (np.linalg.norm(dw_20) * np.linalg.norm(dw_1)))
    assert abs(diff_rows[0].cos_delta_W - dense_cos) < 1e-4

    # Verify surgical LoRA knockouts (drop_attn & keep_layers)
    masked_dir = tmp_path / "masked_drop_attn"
    info = create_masked_lora_adapter(ckpt_dir / "step_20", masked_dir, "drop_attn")
    assert info.to_row() == {"kept_modules": 1, "zeroed_modules": 1}
    masked_t = load_safetensors_as_fp32(masked_dir / "adapter_model.safetensors")
    assert np.all(masked_t["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"] == 0.0)
    assert np.any(masked_t["base_model.model.model.layers.2.mlp.down_proj.lora_B.weight"] != 0.0)

    # Verify rollout metrics.jsonl builder + train.log merging
    rtrain = tmp_path / "run" / "rollouts_train"
    rtrain.mkdir(parents=True)
    p_a = "You meet 3 inhabitants: Alice, Bob, and Chloe."
    p_b = "You meet 7 inhabitants: Alice, Bob, Chloe, David, Emma, Frank, and Grace."
    step10_lines = [
        {"input": p_a, "output": "ok", "score": 1.0, "parse_ok": True, "completion_len": 100},
        {"input": p_a, "output": "ok2", "score": 1.0, "parse_ok": True, "completion_len": 120},
        {"input": p_b, "output": "bad", "score": 0.0, "parse_ok": False, "completion_len": 400},
        {"input": p_b, "output": "bad2", "score": 0.0, "parse_ok": True, "completion_len": 500},
    ]
    (rtrain / "10.jsonl").write_text("\n".join(json.dumps(x) for x in step10_lines) + "\n")
    tlog = tmp_path / "run" / "train.log"
    tlog.write_text("step:10 - actor/ppo_kl:0.0042 - actor/entropy:0.315 - actor/grad_norm:0.88\n")
    mpath = tmp_path / "run" / "metrics.jsonl"
    assert build_rollout_metrics_jsonl(rtrain, mpath, train_log_path=tlog, group_size=2) == 1
    mrow = json.loads(mpath.read_text().strip())
    assert mrow["step"] == 10
    assert mrow["all_one_group_frac"] == 0.5
    assert mrow["all_zero_group_frac"] == 0.5
    assert mrow["zero_var_group_frac"] == 1.0
    assert mrow["reward_by_difficulty"] == {"n=3": 1.0, "n=7_ood": 0.0}
    assert mrow["kl_sampler_learner"] == 0.0042
    assert mrow["grad_norm"] == 0.88


def test_central_config_enums_paths_and_env_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rlvr_analysis.config import EnvSettings, WorkspacePaths
    from rlvr_analysis.constants import FailureMode, PromptTemplate, ReplayMode, TaskName

    assert f"{ReplayMode.LAST_WINDOW}" == "last_window"
    assert PromptTemplate("qwen_math") is PromptTemplate.QWEN_MATH
    assert TaskName("kk") is TaskName.KK
    assert FailureMode.DOOM_LOOP == "doom_loop"
    with pytest.raises(ValueError, match="invalid_mode"):
        ReplayMode("invalid_mode")

    ws = WorkspacePaths(runs_root=tmp_path / "runs", artifacts_root=tmp_path / "artifacts")
    rp = ws.run("post1_kk_r32_s1")
    assert rp.checkpoints_dir == tmp_path / "runs" / "post1_kk_r32_s1" / "checkpoints"
    assert rp.step0_dir == rp.checkpoints_dir / "step_0"
    assert rp.step_ckpt_dir(50) == rp.checkpoints_dir / "step_50"
    assert rp.rollouts_train_dir == rp.root / "rollouts_train"
    assert rp.lora_stats_file == rp.root / "lora_stats.jsonl"
    assert rp.metrics_file == rp.root / "metrics.jsonl"
    assert rp.train_log_file == rp.root / "train.log"
    assert rp.done_file == rp.root / "DONE"
    assert ws.model_views_dir == tmp_path / "artifacts" / "model_views"

    for key in (
        "WANDB_API_KEY",
        "WANDB_ENTITY",
        "WANDB_PROJECT",
        "WANDB_MODE",
        "HF_TOKEN",
        "HF_BACKUP_REPO",
        "HF_SYNC_ENABLED",
        "CACHE_ROOT",
        "HF_HOME",
        "TORCH_HOME",
        "VLLM_CACHE_ROOT",
        "WANDB_DIR",
        "RAY_TMPDIR",
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.chdir(tmp_path)
    cache_base = tmp_path / "vast_cache"
    (tmp_path / ".env").write_text(
        "WANDB_API_KEY=\n"
        "WANDB_ENTITY=test-org\n"
        "WANDB_PROJECT=\n"
        "HF_TOKEN=hf_super_secret_token\n"
        "HF_BACKUP_REPO=test-org/rlvr-backup\n"
        "HF_SYNC_ENABLED=0\n"
        f"CACHE_ROOT={cache_base}\n",
        encoding="utf-8",
    )
    settings = EnvSettings()
    assert settings.wandb_api_key is None
    assert settings.wandb_entity == "test-org"
    assert settings.wandb_project == "rlvr-analysis"
    assert settings.hf_backup_repo == "test-org/rlvr-backup"
    assert settings.hf_sync_enabled is False
    assert settings.resolve_hf_sync_enabled(True) is True
    assert "hf_super_secret_token" not in repr(settings)

    rt_env = settings.to_runtime_env()
    assert rt_env["HF_HOME"] == str(cache_base / "huggingface")
    assert rt_env["VLLM_CACHE_ROOT"] == str(cache_base / "vllm")
    assert rt_env["RAY_TMPDIR"] == str(cache_base / "ray")
    assert rt_env["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    assert rt_env["TOKENIZERS_PARALLELISM"] == "false"
    assert rt_env["HYDRA_FULL_ERROR"] == "1"
    assert rt_env["PYTHONUNBUFFERED"] == "1"

    masked = settings.masked_summary()
    assert masked["HF_TOKEN"] == "set (***)"
    assert masked["WANDB_API_KEY"] is None

    wb_env = settings.build_wandb_env(
        exp_group="post1_kk_r32",
        tags=["post1", "kk"],
        run_id="abcd1234",
    )
    assert wb_env["WANDB_PROJECT"] == "rlvr-analysis"
    assert wb_env["WANDB_ENTITY"] == "test-org"
    assert wb_env["WANDB_RUN_ID"] == "abcd1234"
    assert "WANDB_API_KEY" not in wb_env

    from typer.testing import CliRunner

    from rlvr_analysis.cli import app

    res_env = CliRunner().invoke(app, ["env"])
    assert res_env.exit_code == 0
    assert "set (***)" in res_env.stdout
    assert "hf_super_secret_token" not in res_env.stdout


def test_stall_watchdog_auto_resume_and_safe_midrun_gzip(tmp_path: Path) -> None:
    import os
    import sys

    from rlvr_analysis.config import RunPaths
    from rlvr_analysis.train.launch_verl import run_verl_with_resilience

    paths = RunPaths(root=tmp_path / "run_stall")
    paths.rollouts_train_dir.mkdir(parents=True)
    for step in (1, 2, 10):
        (paths.rollouts_train_dir / f"{step}.jsonl").write_text(
            json.dumps({"input": "Q", "output": "A", "score": 1.0}) + "\n"
        )

    # Mid-run gzip leaves newest file (10.jsonl) uncompressed so active writers are never raced
    assert compress_train_rollouts(paths.rollouts_train_dir, keep_newest_uncompressed=True) == 2
    assert (paths.rollouts_train_dir / "1.jsonl.gz").exists()
    assert (paths.rollouts_train_dir / "2.jsonl.gz").exists()
    assert (paths.rollouts_train_dir / "10.jsonl").exists()

    # Simulate a child job that hangs silently on attempt 1, gets terminated by stall watchdog,
    # syncs partial artifacts, and succeeds on attempt 2
    marker = tmp_path / "attempt_marker.txt"
    script = (
        "import pathlib, time\n"
        f"m = pathlib.Path({str(marker)!r})\n"
        "if not m.exists():\n"
        "    m.write_text('1')\n"
        "    print('step:1 starting...', flush=True)\n"
        "    time.sleep(10)\n"
        "print('step:2 resumed and finished!', flush=True)\n"
    )
    sync_calls: list[int] = []
    rc = run_verl_with_resilience(
        cmd=[sys.executable, "-c", script],
        env=os.environ.copy(),
        paths=paths,
        milestones={0, 10},
        allow_auto_resume=True,
        max_retries=1,
        retry_backoff_sec=0.05,
        poll_interval_sec=0.05,
        stall_timeout_sec=0.2,
        sync_fn=lambda: sync_calls.append(1),
        stop_ray_on_stall=False,
    )
    assert rc == 0
    assert len(sync_calls) >= 1
    assert "step:2 resumed and finished!" in paths.train_log_file.read_text(encoding="utf-8")


def test_vast_watch_alerts_auto_stop_and_eval_wandb_table_sampling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rlvr_analysis.ops as ops
    from rlvr_analysis.config import EnvSettings
    from rlvr_analysis.constants import WatchAlertKind
    from rlvr_analysis.train.telemetry import (
        collect_verl_eval_table_rows,
        sample_eval_rollout_table_rows,
    )

    monkeypatch.delenv("VAST_INSTANCE_ID", raising=False)
    monkeypatch.setenv("CONTAINER_ID", "424242")
    monkeypatch.setenv("VAST_API_KEY", "vast_secret_key")
    monkeypatch.setenv("VAST_AUTO_STOP", "1")
    settings = EnvSettings()
    assert settings.vast_instance_id == 424242
    assert "vast_secret_key" not in repr(settings)

    api_calls: list[tuple[str, str, dict | None]] = []

    def _fake_api(
        method: str, path: str, api_key: str, payload: dict | None = None, **_: object
    ) -> dict:
        api_calls.append((method, path, payload))
        return {
            "instances": {
                "id": 424242,
                "actual_status": "exited",
                "dph_total": 2.35,
                "gpu_util": 0.0,
                "ssh_host": "ssh5.vast.ai",
                "ssh_port": 41822,
            }
        }

    monkeypatch.setattr(ops, "_vast_api_request", _fake_api)
    info = ops.fetch_vast_instance(424242, "vast_secret_key")
    assert info.status == "exited"
    assert info.ssh_port == 41822

    snap = ops.RemoteRunSnapshot(
        ok=True,
        gpu_util=0.0,
        disk_free_gb=8.5,
        active_run="post1_kk_r32_s1",
        latest_step=140,
        log_age_sec=1800.0,
        done_runs=2,
        total_runs=2,
    )
    alerts = ops.evaluate_watch_health(
        vast_info=ops.VastInstanceInfo(instance_id=424242, status="running", dph_total=2.35),
        ssh_snap=snap,
        stall_minutes=20.0,
        consecutive_idle_checks=2,
        min_disk_gb=20.0,
        expected_runs=2,
    )
    kinds = {a.kind for a in alerts}
    assert WatchAlertKind.JOB_STALLED in kinds
    assert WatchAlertKind.LOW_DISK in kinds
    assert WatchAlertKind.IDLE_GPU_BURN in kinds
    assert WatchAlertKind.ALL_DONE in kinds

    assert ops.maybe_auto_stop_vast_instance(settings=settings) is True
    assert api_calls[-1] == ("PUT", "instances/424242/", {"state": "stopped"})

    # Stratified W&B eval rollout Table sampling across difficulties & pass/fail
    eval_dir = tmp_path / "rollouts_eval"
    eval_dir.mkdir()
    eval_recs = [
        {
            "prompt_id": "p1",
            "difficulty": "n=3",
            "reward": 1.0,
            "completion": "c1",
            "sample_idx": 0,
        },
        {
            "prompt_id": "p1",
            "difficulty": "n=3",
            "reward": 1.0,
            "completion": "dup",
            "sample_idx": 1,
        },
        {
            "prompt_id": "p2",
            "difficulty": "n=3",
            "reward": 0.0,
            "completion": "c2",
            "sample_idx": 0,
        },
        {
            "prompt_id": "p3",
            "difficulty": "n=7_ood",
            "reward": 0.0,
            "completion": "c3",
            "sample_idx": 0,
        },
        {
            "prompt_id": "p4",
            "difficulty": "n=7_ood",
            "reward": 1.0,
            "completion": "c4",
            "sample_idx": 0,
        },
    ]
    rows = sample_eval_rollout_table_rows(eval_recs, max_rows=4, step=50)
    assert len(rows) == 4
    assert {r.prompt_id for r in rows} == {"p1", "p2", "p3", "p4"}

    (eval_dir / "50.jsonl").write_text("\n".join(json.dumps(r) for r in eval_recs) + "\n")
    collected = collect_verl_eval_table_rows(eval_dir, milestone_steps={0, 50}, per_step_rows=3)
    assert len(collected) == 3
    assert all(r.step == 50 for r in collected)


# ---------------------------------------------------------------------------
# 7. Typed Schemas, Path Models, Settings Hygiene & Remote Probe
# ---------------------------------------------------------------------------
def test_dataset_rows_roundtrip_parquet_and_keep_verl_schema(tmp_path: Path) -> None:
    import pandas as pd

    from rlvr_analysis.data.build_math import format_math_rows
    from rlvr_analysis.schemas import EvalQuestion, KKExtraInfo, MathExtraInfo, load_dataset_rows

    kk_df, _ = build_kk_split(
        counts_by_n={3: 2, 7: 1}, seed=5, template="qwen_math", use_one_shot_n2=False, split="val"
    )
    assert list(kk_df.columns) == [
        "data_source",
        "prompt",
        "prompt_text",
        "ability",
        "reward_model",
        "extra_info",
    ]
    assert list(kk_df.iloc[0]["reward_model"]) == ["style", "ground_truth"]
    assert kk_df.iloc[0]["reward_model"]["style"] == "rule"
    assert kk_df.iloc[0]["prompt"][0] == {
        "role": "system",
        "content": kk_df.iloc[0]["prompt"][0]["content"],
    }

    kk_path = tmp_path / "kk.parquet"
    kk_df.to_parquet(kk_path, index=False)
    kk_rows = load_dataset_rows(kk_path)
    assert [r.prompt_text for r in kk_rows] == kk_df["prompt_text"].tolist()
    assert all(isinstance(r.extra_info, KKExtraInfo) for r in kk_rows)
    assert [r.extra_info.difficulty for r in kk_rows] == ["n=3", "n=3", "n=7_ood"]
    assert [m.role for m in kk_rows[0].prompt] == ["system", "user"]
    assert verify_kk("nothing", kk_rows[0].reward_model.ground_truth).parse_ok is False
    # Re-serializing the validated rows reproduces the original frame exactly
    assert pd.DataFrame([r.to_row() for r in kk_rows]).equals(kk_df)

    math_df = format_math_rows(
        [{"problem": "Compute 3+4.", "answer": "7", "level": "Level 5", "subject": "Algebra"}],
        template="no_template",
        split="val_200",
    )
    math_path = tmp_path / "math.parquet"
    math_df.to_parquet(math_path, index=False)
    (math_row,) = load_dataset_rows(math_path)
    assert isinstance(math_row.extra_info, MathExtraInfo)
    question = EvalQuestion.from_dataset_row(math_row)
    assert question.model_dump() == {
        "prompt_id": "math_val_200_00000",
        "question": "Compute 3+4.",
        "difficulty": "hard_l5",
        "ground_truth": "7",
    }


def test_path_and_record_models_are_frozen_and_validated() -> None:
    from pydantic import ValidationError

    from rlvr_analysis.config import AdapterPaths, RunPaths, WorkspacePaths
    from rlvr_analysis.schemas import (
        EVAL_TABLE_COLUMNS,
        AdapterConfig,
        AuditVariantSummary,
        LoraModuleStats,
        StepMetrics,
        SweepEntry,
    )

    rp = RunPaths(root=Path("runs") / "x")
    assert RunPaths.coerce(rp) is rp
    assert RunPaths.coerce(Path("runs") / "x") == rp
    assert hash(rp) == hash(RunPaths(root=Path("runs/x")))
    with pytest.raises(ValidationError):
        rp.root = Path("elsewhere")  # ty: ignore[invalid-assignment]
    assert WorkspacePaths().run("x") == rp
    assert AdapterPaths(root=rp.step0_dir).weights_file.name == "adapter_model.safetensors"

    cfg = AdapterConfig.model_validate({"r": 4, "lora_alpha": 32, "peft_type": "LORA"})
    assert cfg.scaling == 8.0
    assert cfg.target_modules == []

    # Unknown / misspelled record keys are rejected instead of silently written to disk
    with pytest.raises(ValidationError):
        SweepEntry.model_validate({"exp": "killswitch_kk", "sed": 2})
    entry = SweepEntry(exp="post1_kk_r32", seed=2, overrides=["algo.lr=1e-4"])
    assert entry.exp_name == "post1_kk_r32_s2"
    assert SweepEntry(exp="e", overrides=["exp_name=custom", "algo.lr=1"]).exp_name == "custom"

    stats = LoraModuleStats(
        step=1,
        layer=0,
        module="q_proj",
        rank=4,
        alpha=32.0,
        norm_B=0.123456789,
        norm_A=1.0,
        norm_A_delta=0.0,
        cos_A_A0=1.0,
        subspace_overlap_A0=1.0,
        norm_BA=0.0,
        sigma_1=0.0,
        stable_rank=0.0,
    )
    assert stats.norm_B == 0.123457
    assert list(stats.to_row())[:5] == ["step", "layer", "module", "rank", "alpha"]

    # Nullable-but-always-present fields are kept; unset optional scalars are omitted
    metrics = StepMetrics(
        step=3,
        n_rollouts=8,
        reward_mean=0.123456,
        parse_ok_rate=None,
        all_zero_group_frac=0.5,
        all_one_group_frac=0.25,
        zero_var_group_frac=0.75,
        len_correct=101.26,
        len_incorrect=None,
    ).to_row()
    assert metrics["reward_mean"] == 0.1235
    assert metrics["len_correct"] == 101.3
    assert metrics["parse_ok_rate"] is None
    assert "kl_sampler_learner" not in metrics
    assert "reward_by_difficulty" not in metrics

    audit_row = AuditVariantSummary(
        task="kk",
        template="qwen_math",
        one_shot_n2=False,
        pass_at_1=0.1,
        pass_at_8=0.4,
        parse_fail_rate=0.05,
        avg_len=512.04,
        pass_at_1_by_bucket={"n=3": 0.2},
        pass_at_8_by_bucket={"n=3": 0.6},
    ).to_row()
    assert audit_row["pass@1"] == 0.1
    assert audit_row["pass@8_by_bucket"] == {"n=3": 0.6}
    assert EVAL_TABLE_COLUMNS[:3] == ("step", "prompt_id", "difficulty")


def test_sweep_manifest_cli_overrides_and_blank_env_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml
    from pydantic import TypeAdapter

    from rlvr_analysis.cli import hydra_override
    from rlvr_analysis.config import EnvSettings, is_null_like, optional_path
    from rlvr_analysis.constants import DEFAULT_SWEEP_FILE, SweepPhase, TaskName
    from rlvr_analysis.schemas import SweepEntry

    manifest = yaml.safe_load(DEFAULT_SWEEP_FILE.read_text(encoding="utf-8"))
    for phase in SweepPhase:
        entries = TypeAdapter(list[SweepEntry]).validate_python(manifest[phase.value])
        assert entries
        assert len({e.exp_name for e in entries}) == len(entries)

    assert hydra_override("dry_run", True) == "dry_run=true"
    assert hydra_override("eval.adapter_path", None) == "eval.adapter_path=null"
    assert hydra_override("task", TaskName.KK) == "task=kk"
    assert hydra_override("eval.n_samples", 16) == "eval.n_samples=16"

    assert is_null_like(None)
    assert is_null_like("None")
    assert not is_null_like("")
    assert is_null_like("  ", blank_is_null=True)
    assert optional_path("null_like/file.parquet") == Path("null_like/file.parquet")
    assert optional_path("none") is None

    for key in ("HF_SYNC_ENABLED", "VAST_AUTO_STOP", "LOG_LEVEL", "WANDB_MODE", "HF_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "HF_SYNC_ENABLED=\nVAST_AUTO_STOP=\nLOG_LEVEL=\nWANDB_MODE=offline\nHF_TOKEN=s3cr3t-value\n",
        encoding="utf-8",
    )
    settings = EnvSettings()
    assert settings.hf_sync_enabled is True
    assert settings.vast_auto_stop is False
    assert settings.log_level == "INFO"
    assert settings.wandb_mode == "offline"
    assert settings.hf_token_value == "s3cr3t-value"
    assert (
        "s3cr3t-value" not in f"{settings!r} {settings.model_dump()} {settings.model_dump_json()}"
    )
    assert settings.to_runtime_env()["HF_TOKEN"] == "s3cr3t-value"


def test_remote_probe_command_runs_under_a_real_shell(tmp_path: Path) -> None:
    import subprocess

    import rlvr_analysis.ops as ops

    watch_dir = tmp_path / "remote repo"  # the space exercises shell quoting
    done_run = watch_dir / "runs" / "run_done"
    live_run = watch_dir / "runs" / "run_live"
    done_run.mkdir(parents=True)
    live_run.mkdir(parents=True)
    (done_run / "DONE").write_text("ok\n")
    (live_run / "train.log").write_text("step:7 - actor/entropy:0.3\nglobal_step = 12 done\n")

    raw = subprocess.check_output(
        ["bash", "-c", ops.build_remote_probe_command(str(watch_dir))], text=True
    )
    snap = ops.parse_remote_probe_output("Welcome to vast.ai\n" + raw)
    assert snap.ok is True
    assert (snap.done_runs, snap.total_runs) == (1, 2)
    assert snap.active_run == "run_live"
    assert snap.latest_step == 12
    assert snap.log_age_sec is not None
    assert snap.disk_free_gb is not None

    info = ops.VastInstanceInfo.from_api(
        7, {"cur_state": "Running", "dph_total": "n/a", "disk_space": "80", "ssh_port": "22"}
    )
    assert info.is_running
    assert info.dph_total is None
    assert info.disk_space_gb == 80.0
    assert info.ssh_port == 22
    assert info.ssh_host is None
