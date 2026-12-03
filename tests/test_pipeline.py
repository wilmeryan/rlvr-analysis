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
    assert "actor_rollout_ref.rollout.load_format=safetensors" in cmd_str
    assert "actor_rollout_ref.model.lora.merge" not in cmd_str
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
    assert "actor_rollout_ref.rollout.load_format=safetensors" in cmd_str
    assert "actor_rollout_ref.model.lora.merge" not in cmd_str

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
    from rlvr_analysis.data.templates import build_prompt_messages, stop_policy_for_template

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

    qwen_policy = stop_policy_for_template("qwen_math")
    assert "<|im_end|>" in qwen_policy.stop_tokens
    assert qwen_policy.text_stops == ()
    assert qwen_policy.include_text_stop_in_output is False
    r1_policy = stop_policy_for_template("r1_think")
    assert "</answer>" in r1_policy.text_stops
    assert r1_policy.include_text_stop_in_output is True

    # Defense-in-depth: if literal special tokens are present in raw text, verifier cuts on them.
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

    # Realistic vLLM output when skip_special_tokens=True and stop_token_ids failed to halt:
    # special markers are already stripped, so the verifier CANNOT rescue this — a later
    # hallucinated turn overwrites the answer. Explicit `stop_token_ids` (+ the eval canary)
    # are the only real protection.
    stripped_hallucination_math = (
        "Step 1: 3+4=7. \\boxed{7}\nuser\nWhat is 10+10?\nassistant\n\\boxed{20}"
    )
    res_stripped_m = verify_math(stripped_hallucination_math, "7")
    assert res_stripped_m.extracted == "20"
    assert res_stripped_m.score == 0.0

    stripped_hallucination_kk = (
        "Alice is a knight. Bob is a knave.\n"
        "user\nAnother puzzle...\n"
        "assistant\nAlice is a knave. Bob is a knight."
    )
    res_stripped_k = verify_kk(stripped_hallucination_kk, {"Alice": "knight", "Bob": "knave"})
    assert res_stripped_k.score == 0.0

    unclosed_r1 = "Thinking...</think><answer>Alice is a pioneer. Bob is a laggard."
    res_r1 = verify_kk(unclosed_r1, {"Alice": "pioneer", "Bob": "laggard"})
    assert res_r1.score == 1.0


def test_prepare_verl_model_dir_eos_and_passthrough_template(tmp_path: Path) -> None:
    from rlvr_analysis.data.templates import stop_policy_for_template
    from rlvr_analysis.train.launch_verl import PASSTHROUGH_CHAT_TEMPLATE, prepare_verl_model_dir

    mock_src = tmp_path / "mock_qwen3_base"
    mock_src.mkdir()
    (mock_src / "model.safetensors").write_bytes(b"fake_weights")
    (mock_src / "config.json").write_text(json.dumps({"eos_token_id": 151643}))
    (mock_src / "generation_config.json").write_text(json.dumps({"eos_token_id": 151643}))
    token_to_id = {"<|endoftext|>": 151643, "<|im_start|>": 151644, "<|im_end|>": 151645}
    orig_tok_cfg = {
        "chat_template": "ORIGINAL_CHATML_TEMPLATE",
        "added_tokens_decoder": {
            str(tid): {"content": tok, "special": True} for tok, tid in token_to_id.items()
        },
    }
    (mock_src / "tokenizer_config.json").write_text(json.dumps(orig_tok_cfg))

    for tpl in VALID_TEMPLATES:
        view = prepare_verl_model_dir(mock_src, tpl, tmp_path / "views")
        assert (view / "model.safetensors").is_symlink()
        gen_cfg = json.loads((view / "generation_config.json").read_text())
        tok_cfg = json.loads((view / "tokenizer_config.json").read_text())
        expected_ids = [token_to_id[t] for t in stop_policy_for_template(tpl).stop_tokens]
        assert gen_cfg["eos_token_id"] == expected_ids
        assert set(gen_cfg["eos_token_id"]) == set(expected_ids)
        if tpl == "qwen_math":
            assert tok_cfg["chat_template"] == "ORIGINAL_CHATML_TEMPLATE"
        else:
            assert tok_cfg["chat_template"] == PASSTHROUGH_CHAT_TEMPLATE

    # Source cache directory must remain untouched
    assert json.loads((mock_src / "generation_config.json").read_text())["eos_token_id"] == 151643

    # Missing required policy token in tokenizer_config.json must fail loudly
    bad_src = tmp_path / "mock_missing_tok"
    bad_src.mkdir()
    (bad_src / "config.json").write_text(json.dumps({"eos_token_id": 151643}))
    (bad_src / "tokenizer_config.json").write_text(
        json.dumps({"added_tokens_decoder": {"151643": {"content": "<|endoftext|>"}}})
    )
    with pytest.raises(ValueError, match="<\\|im_end\\|>"):
        prepare_verl_model_dir(bad_src, "qwen_math", tmp_path / "views_bad")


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

    # Verify surgical LoRA knockouts (drop_attn, drop_layers, keep_layers, and invalid empty masks)
    masked_dir = tmp_path / "masked_drop_attn"
    info = create_masked_lora_adapter(ckpt_dir / "step_20", masked_dir, "drop_attn")
    assert info.to_row() == {"kept_modules": 1, "zeroed_modules": 1}
    masked_t = load_safetensors_as_fp32(masked_dir / "adapter_model.safetensors")
    assert np.all(masked_t["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"] == 0.0)
    assert np.any(masked_t["base_model.model.model.layers.2.mlp.down_proj.lora_B.weight"] != 0.0)

    keep_l2 = create_masked_lora_adapter(
        ckpt_dir / "step_20", tmp_path / "masked_keep_l2", "keep_layers:2-2"
    )
    assert keep_l2.to_row() == {"kept_modules": 1, "zeroed_modules": 1}
    drop_l0 = create_masked_lora_adapter(
        ckpt_dir / "step_20", tmp_path / "masked_drop_l0", "drop_layers:0-0"
    )
    assert drop_l0.to_row() == {"kept_modules": 1, "zeroed_modules": 1}

    for bad_mask, err_pat in (
        ("drop_layers:99-100", "zeroed 0 modules"),
        ("keep_layers:99-100", "kept 0 modules"),
        ("drop_layers:5-2", "Invalid layer range"),
    ):
        with pytest.raises(ValueError, match=err_pat):
            create_masked_lora_adapter(ckpt_dir / "step_20", tmp_path / "masked_bad", bad_mask)

    # Verify rollout metrics.jsonl builder + real verl train.log parsing (incl. np.float64 wrappers)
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
    tlog.write_text(
        "step:10 - actor/ppo_kl:np.float64(-6.8e-05) - actor/kl_loss:np.float64(0.0) "
        "- rollout_corr/kl:np.float64(0.0042) - training/rollout_probs_diff_mean:np.float32(0.0015) "
        "- actor/entropy:np.float64(0.315) - actor/grad_norm:0.88\n"
    )
    mpath = tmp_path / "run" / "metrics.jsonl"
    assert build_rollout_metrics_jsonl(rtrain, mpath, train_log_path=tlog, group_size=2) == 1
    mrow = json.loads(mpath.read_text().strip())
    assert mrow["step"] == 10
    assert mrow["all_one_group_frac"] == 0.5
    assert mrow["all_zero_group_frac"] == 0.5
    assert mrow["zero_var_group_frac"] == 1.0
    assert mrow["reward_by_difficulty"] == {"n=3": 1.0, "n=7_ood": 0.0}
    assert mrow["kl_sampler_learner"] == 0.0042
    assert mrow["ppo_kl"] == -6.8e-05
    assert mrow["rollout_probs_diff_mean"] == 0.0015
    assert mrow["entropy"] == 0.315
    assert mrow["grad_norm"] == 0.88

    # actor/ppo_kl alone must never populate kl_sampler_learner
    tlog_ppo_only = tmp_path / "run" / "train_ppo_only.log"
    tlog_ppo_only.write_text("step:10 - actor/ppo_kl:np.float64(0.0001) - actor/kl_loss:0.0\n")
    mpath2 = tmp_path / "run" / "metrics2.jsonl"
    build_rollout_metrics_jsonl(rtrain, mpath2, train_log_path=tlog_ppo_only, group_size=2)
    mrow2 = json.loads(mpath2.read_text().strip())
    assert mrow2["ppo_kl"] == 0.0001
    assert "kl_sampler_learner" not in mrow2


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
    # Active run is still present, so ALL_DONE must NOT fire!
    assert WatchAlertKind.ALL_DONE not in kinds

    done_snap = ops.RemoteRunSnapshot(
        ok=True,
        gpu_util=0.0,
        disk_free_gb=50.0,
        active_run=None,
        done_runs=2,
        total_runs=2,
        done_run_names=("run_a", "run_b"),
    )
    done_alerts = ops.evaluate_watch_health(
        vast_info=ops.VastInstanceInfo(instance_id=424242, status="running", dph_total=2.35),
        ssh_snap=done_snap,
        expected_runs=2,
    )
    assert {a.kind for a in done_alerts} == {WatchAlertKind.ALL_DONE}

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
    from rlvr_analysis.constants import SweepPhase, TaskName
    from rlvr_analysis.schemas import SweepEntry

    sweep_path = tmp_path / "sweep.yaml"
    sweep_path.write_text(
        yaml.safe_dump(
            {
                SweepPhase.KILLSWITCH.value: [
                    {"exp": "killswitch_kk", "seed": 1, "overrides": []},
                    {"exp": "killswitch_math", "seed": 1, "overrides": []},
                ],
                SweepPhase.LR_SWEEP.value: [
                    {
                        "exp": "post1_kk_r32",
                        "seed": 1,
                        "overrides": ["algo.lr=1e-4", "exp_name=lr_kk_r32_1e4"],
                    },
                    {
                        "exp": "post1_kk_r1",
                        "seed": 1,
                        "overrides": ["algo.lr=3e-5", "exp_name=lr_kk_r1_3e5"],
                    },
                ],
                SweepPhase.MATRIX.value: [
                    {"exp": "post1_math_r32", "seed": 1, "overrides": []},
                    {"exp": "post1_kk_r1", "seed": 2, "overrides": []},
                ],
            }
        ),
        encoding="utf-8",
    )
    manifest = yaml.safe_load(sweep_path.read_text(encoding="utf-8"))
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
    assert snap.done_run_names == ("run_done",)


# ---------------------------------------------------------------------------
# 8. Regression Tests: Ops Auto-Stop, Partial Pruning, Env/Secrets, Tags, Legacy Parquet
# ---------------------------------------------------------------------------
def test_watch_auto_stop_safety_and_target_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    import rlvr_analysis.ops as ops
    from rlvr_analysis.config import EnvSettings
    from rlvr_analysis.constants import WatchAlertKind

    monkeypatch.setenv("VAST_API_KEY", "vast_test_key")
    monkeypatch.setenv("VAST_INSTANCE_ID", "777")
    settings = EnvSettings(_env_file=None)

    running_info = ops.VastInstanceInfo(
        instance_id=777, status="running", dph_total=2.0, ssh_host="ssh.vast.ai", ssh_port=2222
    )
    stopped_ids: list[int] = []
    monkeypatch.setattr(ops, "fetch_vast_instance", lambda _id, _key: running_info)
    monkeypatch.setattr(
        ops,
        "stop_vast_instance",
        lambda inst_id, _key: stopped_ids.append(inst_id) or True,
    )
    monkeypatch.setattr(ops, "_notify_local_desktop", lambda _t, _m: None)

    # Scenario 1: Earlier phases already produced 8 DONE runs, while matrix run 1 is active
    mid_matrix = ops.RemoteRunSnapshot(
        ok=True,
        gpu_util=95.0,
        disk_free_gb=80.0,
        active_run="post1_math_r32_s1",
        latest_step=12,
        log_age_sec=5.0,
        done_runs=8,
        total_runs=9,
        done_run_names=tuple(f"lr_{i}" for i in range(8)),
    )
    monkeypatch.setattr(ops, "probe_remote_ssh", lambda *_a, **_kw: mid_matrix)
    rc = ops.watch_vast_instance(
        expected_runs=8, auto_stop_on_done=True, once=True, settings=settings
    )
    assert rc == 0
    assert stopped_ids == []

    # Scenario 2: GPU still busy even if active_run temporarily cleared -> do NOT stop
    busy_gpu = ops.RemoteRunSnapshot(
        ok=True,
        gpu_util=50.0,
        disk_free_gb=80.0,
        active_run=None,
        done_runs=8,
        total_runs=8,
        done_run_names=("post1_math_r32_s1", "post1_kk_r32_s1"),
    )
    monkeypatch.setattr(ops, "probe_remote_ssh", lambda *_a, **_kw: busy_gpu)
    assert (
        ops.watch_vast_instance(
            target_runs=["post1_math_r32_s1", "post1_kk_r32_s1"],
            auto_stop_on_done=True,
            once=True,
            settings=settings,
        )
        == 0
    )
    assert stopped_ids == []

    # Scenario 3: Earlier phases DONE (8 runs), target_runs incomplete -> do NOT stop
    wrong_runs_done = ops.RemoteRunSnapshot(
        ok=True,
        gpu_util=0.0,
        disk_free_gb=80.0,
        active_run=None,
        done_runs=8,
        total_runs=8,
        done_run_names=tuple(f"lr_{i}" for i in range(8)),
    )
    assert not any(
        a.kind is WatchAlertKind.ALL_DONE
        for a in ops.evaluate_watch_health(
            vast_info=running_info,
            ssh_snap=wrong_runs_done,
            target_runs=["post1_math_r32_s1", "post1_kk_r32_s1"],
        )
    )

    # Scenario 4: All target_runs DONE, no active run, GPU idle -> auto-stop fires!
    all_targets_done = ops.RemoteRunSnapshot(
        ok=True,
        gpu_util=0.0,
        disk_free_gb=80.0,
        active_run=None,
        done_runs=10,
        total_runs=10,
        done_run_names=(*(f"lr_{i}" for i in range(8)), "post1_math_r32_s1", "post1_kk_r32_s1"),
    )
    monkeypatch.setattr(ops, "probe_remote_ssh", lambda *_a, **_kw: all_targets_done)
    assert (
        ops.watch_vast_instance(
            target_runs=["post1_math_r32_s1", "post1_kk_r32_s1"],
            auto_stop_on_done=True,
            once=True,
            settings=settings,
        )
        == 0
    )
    assert stopped_ids == [777]

    # Scenario 5: All target_runs DONE + GPU idle + an old crashed non-target dir -> still auto-stops!
    stopped_ids.clear()
    with_crashed_old = ops.RemoteRunSnapshot(
        ok=True,
        gpu_util=0.0,
        disk_free_gb=80.0,
        active_run="debug_crashed_s1",
        latest_step=3,
        log_age_sec=7200.0,
        done_runs=2,
        total_runs=3,
        done_run_names=("post1_math_r32_s1", "post1_kk_r32_s1"),
    )
    alerts_crashed = ops.evaluate_watch_health(
        vast_info=running_info,
        ssh_snap=with_crashed_old,
        stall_minutes=20.0,
        target_runs=["post1_math_r32_s1", "post1_kk_r32_s1"],
    )
    assert {a.kind for a in alerts_crashed} == {WatchAlertKind.ALL_DONE}
    monkeypatch.setattr(ops, "probe_remote_ssh", lambda *_a, **_kw: with_crashed_old)
    assert (
        ops.watch_vast_instance(
            target_runs=["post1_math_r32_s1", "post1_kk_r32_s1"],
            auto_stop_on_done=True,
            once=True,
            settings=settings,
        )
        == 0
    )
    assert stopped_ids == [777]

    # Scenario 6: A freshly active non-target run still blocks auto-stop even if target_runs are DONE
    with_fresh_other = with_crashed_old.model_copy(update={"log_age_sec": 10.0})
    assert not any(
        a.kind is WatchAlertKind.ALL_DONE
        for a in ops.evaluate_watch_health(
            vast_info=running_info,
            ssh_snap=with_fresh_other,
            stall_minutes=20.0,
            target_runs=["post1_math_r32_s1", "post1_kk_r32_s1"],
        )
    )


def test_done_marker_waits_for_final_hf_push_and_blocks_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rlvr_analysis.train.launch_verl as lv

    init_dir = tmp_path / "init_adapter"
    init_dir.mkdir()
    (init_dir / "adapter_config.json").write_text('{"r": 4, "lora_alpha": 32}')
    (init_dir / "adapter_model.safetensors").write_bytes(b"weights")

    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(
            config_name="config",
            overrides=[
                "+exp=killswitch_kk",
                f"runs_root={tmp_path / 'runs'}",
                f"artifacts_root={tmp_path / 'artifacts'}",
                f"lora.init_adapter_dir={init_dir}",
                "logging.use_wandb=false",
            ],
        )

    monkeypatch.setattr(lv, "prepare_verl_model_dir", lambda **_kw: tmp_path / "view")
    monkeypatch.setattr(lv, "_HF_PUSH_BASE_BACKOFF_SEC", 0.0)
    monkeypatch.setattr(lv.time, "sleep", lambda _s: None)
    train_calls: list[int] = []
    monkeypatch.setattr(lv, "run_verl_with_resilience", lambda **_kw: train_calls.append(1) or 0)

    # 1. Transient push failure recovers automatically via push_hf_with_retries
    flaky_calls = 0

    def _flaky() -> None:
        nonlocal flaky_calls
        flaky_calls += 1
        if flaky_calls < 3:
            raise RuntimeError("HF 503")

    lv.push_hf_with_retries(_flaky, max_attempts=3, base_backoff_sec=0.0)
    assert flaky_calls == 3

    # 2. If all final HF push attempts fail, TRAINED is written, DONE is absent, and main raises
    def _fail_sync(*_a: object, **_kw: object) -> bool:
        raise RuntimeError("HF 503")

    monkeypatch.setattr(lv, "sync_hf_artifacts", _fail_sync)
    with pytest.raises(RuntimeError, match="HF 503"):
        lv.main.__wrapped__(cfg)
    run_root = tmp_path / "runs" / cfg.exp_name
    trained_file = run_root / "TRAINED"
    done_file = run_root / "DONE"
    assert trained_file.exists()
    assert not done_file.exists()
    assert len(train_calls) == 1

    # 3. Re-running after TRAINED exists must NEVER retrain verl; only retry sync -> write DONE
    done_seen_during_push: list[bool] = []

    def _ok_sync(*_a: object, **_kw: object) -> bool:
        done_seen_during_push.append(done_file.exists())
        return True

    monkeypatch.setattr(lv, "sync_hf_artifacts", _ok_sync)
    lv.main.__wrapped__(cfg)
    assert len(train_calls) == 1  # verl was NOT relaunched!
    assert done_seen_during_push == [False]
    assert done_file.exists()

    # 4. rlvr sweep also skips retraining when TRAINED exists without DONE (re-pushes only)
    import rlvr_analysis.cli as cli

    done_file.unlink()
    sweep_file = tmp_path / "sweep.yaml"
    sweep_file.write_text(
        f"killswitch:\n  - exp: killswitch_kk\n    seed: 1\n    overrides: ['exp_name={cfg.exp_name}']\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    sweep_train_calls: list[str] = []
    sweep_push_calls: list[Path | None] = []
    monkeypatch.setattr(cli, "train", lambda **_kw: sweep_train_calls.append("called"))
    monkeypatch.setattr(
        cli,
        "sync_hf_artifacts",
        lambda *_a, **kw: sweep_push_calls.append(kw.get("subpath")) or True,
    )
    cli.sweep(file=sweep_file, phase="killswitch", auto_stop=False)
    assert sweep_train_calls == []
    assert any(p == Path("runs") / cfg.exp_name for p in sweep_push_calls)
    assert done_file.exists()


def test_checkpoint_pruning_preserves_older_checkpoint_while_newest_is_partial(
    tmp_path: Path,
) -> None:
    import numpy as np

    from rlvr_analysis.train.telemetry import archive_and_prune_checkpoints, save_safetensors_numpy

    def _write_adapter(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "adapter_config.json").write_text('{"r": 2, "lora_alpha": 32}')
        save_safetensors_numpy(
            {
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": np.ones(
                    (2, 4), dtype=np.float32
                ),
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": np.ones(
                    (4, 2), dtype=np.float32
                ),
            },
            path / "adapter_model.safetensors",
            dtype="BF16",
        )

    # Case A: verl's latest_checkpointed_iteration.txt still points to 10 while step 20 is saving
    ckpt_a = tmp_path / "run_a" / "checkpoints"
    _write_adapter(ckpt_a / "step_0")
    _write_adapter(ckpt_a / "global_step_10" / "actor" / "lora_adapter")
    (ckpt_a / "global_step_10" / "actor" / "optim.pt").write_bytes(b"ok")
    (ckpt_a / "latest_checkpointed_iteration.txt").write_text("10\n")
    # global_step_20 already wrote its adapter, but FSDP shards haven't committed yet
    _write_adapter(ckpt_a / "global_step_20" / "actor" / "lora_adapter")

    archive_and_prune_checkpoints(ckpt_a, milestone_steps={10, 20}, is_final=False)
    assert (ckpt_a / "global_step_10" / "actor" / "optim.pt").exists()
    assert not (ckpt_a / "step_20").exists()

    # Once verl atomically commits 20, global_step_10 is safely archived & pruned
    (ckpt_a / "latest_checkpointed_iteration.txt").write_text("20\n")
    archive_and_prune_checkpoints(ckpt_a, milestone_steps={10, 20}, is_final=False)
    assert not (ckpt_a / "global_step_10").exists()
    assert (ckpt_a / "step_10" / "adapter_model.safetensors").exists()
    assert (ckpt_a / "step_20" / "adapter_model.safetensors").exists()
    assert (ckpt_a / "global_step_20").exists()

    # Case B: No marker file, newest global_step_20 has a half-written (truncated) safetensors file
    ckpt_b = tmp_path / "run_b" / "checkpoints"
    _write_adapter(ckpt_b / "step_0")
    _write_adapter(ckpt_b / "global_step_10" / "actor" / "lora_adapter")
    (ckpt_b / "global_step_10" / "actor" / "optim.pt").write_bytes(b"ok")
    _write_adapter(ckpt_b / "global_step_20" / "actor" / "lora_adapter")
    trunc_sf = ckpt_b / "global_step_20" / "actor" / "lora_adapter" / "adapter_model.safetensors"
    trunc_sf.write_bytes(trunc_sf.read_bytes()[:-4])  # non-empty, but body truncated mid-write
    (ckpt_b / "global_step_20" / "actor" / "optim.pt").write_bytes(b"partial")

    # Live verl polling (`require_verl_marker=True`) does nothing at all before the first marker
    assert (
        archive_and_prune_checkpoints(
            ckpt_b, milestone_steps={10, 20}, is_final=False, require_verl_marker=True
        )
        == []
    )
    assert not (ckpt_b / "step_10").exists()

    # Even without require_verl_marker, byte-length validation rejects the truncated step 20
    archive_and_prune_checkpoints(ckpt_b, milestone_steps={10, 20}, is_final=False)
    assert (ckpt_b / "global_step_10" / "actor" / "optim.pt").exists()
    assert not (ckpt_b / "step_20").exists()

    # Finalize moves the complete step 10 (never the partial step 20) into latest/
    archive_and_prune_checkpoints(ckpt_b, milestone_steps={10, 20}, is_final=True)
    assert (ckpt_b / "latest" / "actor" / "optim.pt").read_bytes() == b"ok"


def test_dry_run_masks_wandb_api_key_in_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import subprocess
    import sys

    from rlvr_analysis.train.launch_verl import format_dry_run_command

    secret = "wandb_live_super_secret_987654321"
    rendered = format_dry_run_command(
        ["python", "-m", "verl.trainer.main_ppo"],
        {"WANDB_PROJECT": "rlvr-analysis", "WANDB_API_KEY": secret},
    )
    assert secret not in rendered
    assert "WANDB_API_KEY='set (***)'" in rendered

    env = os.environ.copy()
    env["WANDB_API_KEY"] = secret
    dry_out = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "rlvr_analysis.cli",
            "train",
            "--exp",
            "killswitch_kk",
            "--dry-run",
            "-o",
            f"runs_root={tmp_path}",
        ],
        env=env,
        text=True,
    )
    assert secret not in dry_out
    assert "WANDB_API_KEY=" in dry_out
    assert "set (***)" in dry_out


def test_blank_existing_env_vars_and_env_example_off_vast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from rlvr_analysis.config import EnvSettings
    from rlvr_analysis.constants import REPO_ROOT

    # Pre-existing blank env vars (e.g. from shell or .env) must never hide GPUs,
    # redirect caches to cwd, or shadow Vast.ai's CONTAINER_ID.
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("HF_HOME", "")
    monkeypatch.setenv("TORCH_HOME", "")
    monkeypatch.setenv("VAST_INSTANCE_ID", "")
    monkeypatch.setenv("CONTAINER_ID", "424242")
    monkeypatch.setenv("CACHE_ROOT", str(cache_root))

    settings = EnvSettings(_env_file=None)
    assert settings.vast_instance_id == 424242

    sub_env = settings.build_subprocess_env()
    assert "CUDA_VISIBLE_DEVICES" not in sub_env
    assert sub_env["HF_HOME"] == str(cache_root / "huggingface")
    assert sub_env["TORCH_HOME"] == str(cache_root / "torch")

    settings.apply_runtime_env(create_cache_dirs=True)
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert os.environ["HF_HOME"] == str(cache_root / "huggingface")

    # Without CACHE_ROOT, blank HF_HOME is stripped rather than left as ""
    monkeypatch.delenv("CACHE_ROOT", raising=False)
    monkeypatch.setenv("HF_HOME", "")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    sub_no_cache = EnvSettings(_env_file=None).build_subprocess_env()
    assert "HF_HOME" not in sub_no_cache
    assert sub_no_cache["CUDA_VISIBLE_DEVICES"] == "0,1"

    # Copying .env.example off Vast must not try to mkdir /workspace/.cache
    for key in (
        "CACHE_ROOT",
        "HF_HOME",
        "TORCH_HOME",
        "VLLM_CACHE_ROOT",
        "WANDB_DIR",
        "RAY_TMPDIR",
    ):
        monkeypatch.delenv(key, raising=False)
    example_settings = EnvSettings(_env_file=REPO_ROOT / ".env.example")
    assert example_settings.cache_root is None
    assert example_settings.resolved_cache_dirs() == {}


def test_eval_adapter_tag_distinguishes_runs() -> None:
    from rlvr_analysis.eval.eval_checkpoint import eval_adapter_tag

    assert eval_adapter_tag(None) == "base"
    assert eval_adapter_tag("none") == "base"
    r32 = eval_adapter_tag("runs/post1_kk_r32_s1/checkpoints/step_500")
    r1 = eval_adapter_tag("runs/post1_kk_r1_s1/checkpoints/step_500")
    assert r32 == "post1_kk_r32_s1_step_500"
    assert r1 == "post1_kk_r1_s1_step_500"
    assert r32 != r1
    assert eval_adapter_tag("runs/post1_kk_sft_r32/checkpoints/final") == "post1_kk_sft_r32_final"
    assert eval_adapter_tag("custom_dir/adapter_v1") == "custom_dir_adapter_v1"


def test_legacy_kk_parquet_without_perturbation_loads_cleanly(tmp_path: Path) -> None:
    import pandas as pd

    from rlvr_analysis.schemas import KKExtraInfo, load_dataset_rows

    legacy_row = {
        "data_source": "kk",
        "prompt": [{"role": "user", "content": "Puzzle?"}],
        "prompt_text": "Puzzle?",
        "ability": "logic",
        "reward_model": {"style": "rule", "ground_truth": '{"Alice": "knight"}'},
        "extra_info": {
            "prompt_id": "kk_val_00001",
            "split": "val",
            "difficulty": "n=3",
            "n_people": 3,
            "signature": "abc123",
            "question": "Puzzle?",
        },
    }
    pq = tmp_path / "legacy_kk.parquet"
    pd.DataFrame([legacy_row]).to_parquet(pq, index=False)
    (loaded,) = load_dataset_rows(pq)
    assert isinstance(loaded.extra_info, KKExtraInfo)
    assert loaded.extra_info.perturbation == "none"


def test_step0_audit_fails_loudly_when_kk_dataset_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datasets

    from rlvr_analysis.config import WorkspacePaths
    from rlvr_analysis.constants import TaskName
    from rlvr_analysis.eval.step0_audit import _load_eval_questions

    def _boom(*_a: object, **_kw: object) -> object:
        raise ConnectionError("offline")

    monkeypatch.setattr(datasets, "load_dataset", _boom)
    ws = WorkspacePaths(processed_data_dir=tmp_path / "empty_processed")
    with pytest.raises(RuntimeError, match="refusing to silently fall back"):
        _load_eval_questions(TaskName.KK, ws)


# ---------------------------------------------------------------------------
# 9. White-Box SVD Trajectory Tracker, Adapter Surgery & Bridge Gate
# ---------------------------------------------------------------------------
def test_compute_lora_qr_svd_matches_dense_svd_without_materializing_ba() -> None:
    import importlib.util

    import numpy as np

    from rlvr_analysis.autopsy.svd_tracks import compute_lora_qr_svd, orient_singular_pair

    rng = np.random.default_rng(2026)
    for rank in (1, 32):
        d_out, d_in = 64, 48
        alpha = 32.0
        scale = alpha / rank
        b_mat = rng.standard_normal((d_out, rank)).astype(np.float32)
        a_mat = rng.standard_normal((rank, d_in)).astype(np.float32)

        u, s, v = compute_lora_qr_svd(b_mat, a_mat, scale)
        assert u.shape == (d_out, rank)
        assert s.shape == (rank,)
        assert v.shape == (d_in, rank)

        dense = scale * (b_mat @ a_mat)
        u_ref, s_ref, vh_ref = np.linalg.svd(dense, full_matrices=False)
        s_ref = s_ref[:rank]
        rel_s_err = float(np.linalg.norm(s - s_ref) / max(float(np.linalg.norm(s_ref)), 1e-12))
        assert rel_s_err < 1e-5

        outer_qr = float(s[0]) * np.outer(u[:, 0], v[:, 0])
        outer_ref = float(s_ref[0]) * np.outer(u_ref[:, 0], vh_ref[0, :])
        rel_outer_err = float(
            np.linalg.norm(outer_qr - outer_ref) / max(float(np.linalg.norm(outer_ref)), 1e-12)
        )
        assert rel_outer_err < 1e-5

        # Batched 3D path matches single-matrix results
        b_batch = np.stack([b_mat, -b_mat], axis=0)
        a_batch = np.stack([a_mat, a_mat], axis=0)
        ub, sb, vb = compute_lora_qr_svd(b_batch, a_batch, scale)
        assert np.allclose(sb[0], s, rtol=1e-5, atol=1e-5)
        assert np.allclose(sb[1], s, rtol=1e-5, atol=1e-5)
        assert abs(float(np.dot(ub[0, :, 0], ub[1, :, 0]))) > 1.0 - 1e-5
        assert abs(float(np.dot(vb[0, :, 0], vb[1, :, 0]))) > 1.0 - 1e-5

        # Deterministic sign orientation resolves ±1 ambiguity
        u_pos, v_pos = orient_singular_pair(u[:, 0], v[:, 0], reference_u=u_ref[:, 0])
        u_neg, v_neg = orient_singular_pair(-u[:, 0], -v[:, 0], reference_u=u_ref[:, 0])
        assert np.allclose(u_pos, u_neg, atol=1e-5)
        assert np.allclose(v_pos, v_neg, atol=1e-5)

        if importlib.util.find_spec("torch") is not None:
            import torch

            bt = torch.from_numpy(b_mat)
            at = torch.from_numpy(a_mat)
            ut, st, vt = compute_lora_qr_svd(bt, at, scale)
            u_tref, s_tref, vh_tref = torch.linalg.svd(scale * (bt @ at), full_matrices=False)
            assert (torch.linalg.norm(st - s_tref[:rank]) / torch.linalg.norm(s_tref[:rank])) < 1e-5
            t_outer_qr = st[0] * torch.outer(ut[:, 0], vt[:, 0])
            t_outer_ref = s_tref[0] * torch.outer(u_tref[:, 0], vh_tref[0, :])
            assert (
                torch.linalg.norm(t_outer_qr - t_outer_ref) / torch.linalg.norm(t_outer_ref)
            ) < 1e-5


def test_logit_lens_logits_folds_final_norm_gain() -> None:
    import numpy as np

    from rlvr_analysis.autopsy.svd_tracks import logit_lens_logits

    rng = np.random.default_rng(7)
    w_u = rng.standard_normal((20, 6)).astype(np.float32)
    u_k = rng.standard_normal(6).astype(np.float32)
    gain = np.array([2.0, 0.0, 10.0, 1.0, -0.5, 3.0], dtype=np.float32)

    np.testing.assert_allclose(logit_lens_logits(w_u, u_k), w_u @ u_k, rtol=1e-6)
    np.testing.assert_allclose(
        logit_lens_logits(w_u, u_k, gain), (w_u * gain[None, :]) @ u_k, rtol=1e-5, atol=1e-6
    )

    # A direction living only in a zero-gain channel writes nothing to the vocab.
    dead = np.zeros(6, dtype=np.float32)
    dead[1] = 1.0
    assert np.all(logit_lens_logits(w_u, dead, gain) == 0.0)
    assert np.any(logit_lens_logits(w_u, dead) != 0.0)

    with pytest.raises(ValueError, match="does not match u_k shape"):
        logit_lens_logits(w_u, u_k, gain[:5])


def test_svd_trajectory_sign_invariance_a0_escape_and_compare_run(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd

    from rlvr_analysis.autopsy.svd_tracks import (
        analyze_svd_trajectory,
        compute_a0_subspace_energy_frac,
        compute_lora_qr_svd,
        layer_band_bounds,
    )
    from rlvr_analysis.constants import LayerBand
    from rlvr_analysis.train.telemetry import save_safetensors_numpy

    # Verify exact 36-layer Qwen3-8B band bounds and proportional scaling
    assert layer_band_bounds(36) == {
        LayerBand.EARLY: (0, 9),
        LayerBand.MID: (10, 26),
        LayerBand.LATE: (27, 35),
    }
    assert layer_band_bounds(6) == {
        LayerBand.EARLY: (0, 1),
        LayerBand.MID: (2, 3),
        LayerBand.LATE: (4, 5),
    }

    rng = np.random.default_rng(1337)
    rank, d_out, d_in = 4, 24, 32
    scale = 32.0 / rank

    # Construct orthogonal input bases Q0 (for A_0) and Q_orth (orthogonal to span(A_0))
    q_full, _ = np.linalg.qr(rng.standard_normal((d_in, 2 * rank)).astype(np.float32))
    q0 = q_full[:, :rank]
    q_orth = q_full[:, rank : 2 * rank]
    a0 = q0.T.copy()  # [r, d_in]
    a_orth = q_orth.T.copy()  # [r, d_in], strictly orthogonal to span(A_0)
    b0 = np.zeros((d_out, rank), dtype=np.float32)
    b1 = rng.standard_normal((d_out, rank)).astype(np.float32)

    # Direct unit test of a0_subspace_energy_frac
    _u1, s1, v1 = compute_lora_qr_svd(b1, a0, scale)
    assert abs(compute_a0_subspace_energy_frac(s1, v1, q0) - 1.0) < 1e-5
    _u2, s2, v2 = compute_lora_qr_svd(b1, a_orth, scale)
    assert compute_a0_subspace_energy_frac(s2, v2, q0) < 1e-5

    def _write_peft(dst: Path, tensors: dict[str, np.ndarray], *, dtype: str = "F32") -> None:
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "adapter_config.json").write_text(
            json.dumps({"r": rank, "lora_alpha": 32, "target_modules": ["o_proj", "down_proj"]})
        )
        save_safetensors_numpy(tensors, dst / "adapter_model.safetensors", dtype=dtype)

    run_a = tmp_path / "runs" / "post1_kk_r32_s1"
    ckpt_a = run_a / "checkpoints"
    prefixes = [
        "base_model.model.model.layers.0.self_attn.o_proj",
        "base_model.model.model.layers.2.mlp.down_proj",
        "base_model.model.model.layers.5.mlp.down_proj",
    ]
    _write_peft(
        ckpt_a / "step_0",
        {
            **{f"{p}.lora_A.weight": a0 for p in prefixes},
            **{f"{p}.lora_B.weight": b0 for p in prefixes},
        },
    )
    # Step 10 (flat PEFT layout): A_10 = A_0 (pure A_0 subspace), flipped sign (-b1, -a0)
    _write_peft(
        ckpt_a / "step_10",
        {
            **{f"{p}.lora_A.weight": -a0 for p in prefixes},
            **{f"{p}.lora_B.weight": -b1 for p in prefixes},
        },
    )
    # Step 20 (nested verl actor/lora_adapter layout): exact same ΔW as step 10 on layer 0,
    # orthogonal A_t on layer 2 & 5 to exercise A_0 escape
    _write_peft(
        ckpt_a / "step_20" / "actor" / "lora_adapter",
        {
            f"{prefixes[0]}.lora_A.weight": a0,
            f"{prefixes[0]}.lora_B.weight": b1,
            f"{prefixes[1]}.lora_A.weight": a_orth,
            f"{prefixes[1]}.lora_B.weight": b1,
            f"{prefixes[2]}.lora_A.weight": a_orth,
            f"{prefixes[2]}.lora_B.weight": b1,
        },
    )

    # Compare run (simulating SFT replay with checkpoints/final/)
    run_sft = tmp_path / "runs" / "post1_kk_sft_last_r32"
    _write_peft(
        run_sft / "checkpoints" / "final",
        {
            f"{prefixes[0]}.lora_A.weight": a0,
            f"{prefixes[0]}.lora_B.weight": -b1,
            f"{prefixes[1]}.lora_A.weight": a0,
            f"{prefixes[1]}.lora_B.weight": b1,
            f"{prefixes[2]}.lora_A.weight": a_orth,
            f"{prefixes[2]}.lora_B.weight": b1,
        },
    )

    rows, summary = analyze_svd_trajectory(run_a, compare_run_dir=run_sft)
    assert summary["steps"] == [10, 20]
    assert summary["has_step0_a0"] is True
    assert (run_a / "autopsy_svd" / "svd_trajectory.parquet").exists()
    assert (run_a / "autopsy_svd" / "summary.json").exists()
    assert (run_a / "autopsy_svd" / "logit_lens_tracks.md").exists()
    assert (run_a / "autopsy_svd" / f"compare_{run_sft.name}.parquet").exists()

    # Sign-flip invariance on layer 0: (-b1, -a0) at step 10 vs (b1, a0) at step 20 -> cos == 1.0
    row_l0_s10 = next(r for r in rows if r.step == 10 and r.layer == 0)
    assert row_l0_s10.abs_cos_u_to_final["1"] >= 1.0 - 1e-5
    assert row_l0_s10.abs_cos_v_to_final["1"] >= 1.0 - 1e-5
    assert row_l0_s10.subspace_overlap_u_to_final["1"] >= 1.0 - 1e-5
    assert row_l0_s10.a0_subspace_energy_frac is not None
    assert abs(row_l0_s10.a0_subspace_energy_frac - 1.0) < 1e-5

    # Orthogonal A_t on layer 2 at step 20 -> escaped A_0 subspace (< 0.2)
    row_l2_s20 = next(r for r in rows if r.step == 20 and r.layer == 2)
    assert row_l2_s20.a0_subspace_energy_frac is not None
    assert row_l2_s20.a0_subspace_energy_frac < 0.2

    # Parquet round-trip succeeds cleanly
    loaded_df = pd.read_parquet(run_a / "autopsy_svd" / "svd_trajectory.parquet")
    assert len(loaded_df) == len(rows) == 6
    assert summary["compare"]["overall"]["abs_cos_u1"] >= 0.99


def test_build_modified_lora_adapter_and_bridge_eval_and_figure(tmp_path: Path) -> None:
    import numpy as np
    from typer.testing import CliRunner

    from rlvr_analysis.autopsy.svd_tracks import analyze_svd_trajectory, compute_lora_qr_svd
    from rlvr_analysis.cli import app
    from rlvr_analysis.config import WorkspacePaths
    from rlvr_analysis.constants import FailureMode, SafetensorsDtype, SvdBridgeVariant
    from rlvr_analysis.eval.eval_svd_bridge import (
        build_modified_lora_adapter,
        evaluate_bridge_results,
    )
    from rlvr_analysis.plots.svd_figures import render_svd_bridge_figure
    from rlvr_analysis.schemas import (
        ChatMessage,
        DatasetRow,
        EvalRolloutRecord,
        KKExtraInfo,
        RewardModelSpec,
    )
    from rlvr_analysis.train.telemetry import load_safetensors_as_fp32, save_safetensors_numpy

    rng = np.random.default_rng(42)
    rank, alpha = 32, 32.0
    scale = alpha / rank
    d_out, d_in = 48, 48

    # Build a synthetic 6-layer r=32 adapter (early: L0-1, mid: L2-3, late: L4-5)
    src_f32 = tmp_path / "src_f32"
    src_bf16 = tmp_path / "src_bf16"
    src_tensors: dict[str, np.ndarray] = {}
    for layer in range(6):
        p = f"base_model.model.model.layers.{layer}.mlp.down_proj"
        src_tensors[f"{p}.lora_A.weight"] = rng.standard_normal((rank, d_in)).astype(np.float32)
        src_tensors[f"{p}.lora_B.weight"] = rng.standard_normal((d_out, rank)).astype(np.float32)

    for dst, dt in ((src_f32, SafetensorsDtype.F32), (src_bf16, SafetensorsDtype.BF16)):
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "adapter_config.json").write_text(
            json.dumps({"r": rank, "lora_alpha": int(alpha), "target_modules": ["down_proj"]})
        )
        save_safetensors_numpy(src_tensors, dst / "adapter_model.safetensors", dtype=dt)

    # 1. Exact FP32 verification of mute_track1_mid
    mod_f32 = tmp_path / "mod_mute_mid_f32"
    meta_f32 = build_modified_lora_adapter(
        src_f32,
        mod_f32,
        variant=SvdBridgeVariant.MUTE_TRACK1_MID,
        mid_band=(2, 3),
        track1_scale=0.0,
        output_dtype=SafetensorsDtype.F32,
    )
    assert meta_f32["modified_modules"] == 2
    assert meta_f32["untouched_modules"] == 4
    out_f32 = load_safetensors_as_fp32(mod_f32 / "adapter_model.safetensors")

    for layer in range(6):
        p = f"base_model.model.model.layers.{layer}.mlp.down_proj"
        a_src, b_src = src_tensors[f"{p}.lora_A.weight"], src_tensors[f"{p}.lora_B.weight"]
        a_mod, b_mod = out_f32[f"{p}.lora_A.weight"], out_f32[f"{p}.lora_B.weight"]
        assert a_mod.shape == (rank, d_in)
        assert b_mod.shape == (d_out, rank)
        if layer in (0, 1, 4, 5):
            # Early & late layers must be bit-identical to source B and A (and B @ A)
            assert np.array_equal(a_mod, a_src)
            assert np.array_equal(b_mod, b_src)
            assert np.array_equal(b_mod @ a_mod, b_src @ a_src)
        else:
            # Middle layers satisfy ||(B_mod @ A_mod) - (B @ A - (r/alpha) * sigma_1 u_1 v_1^T)||_F < 1e-4
            u, s, v = compute_lora_qr_svd(b_src, a_src, scale)
            expected_ba = (b_src @ a_src) - (rank / alpha) * float(s[0]) * np.outer(
                u[:, 0], v[:, 0]
            )
            err = float(np.linalg.norm((b_mod @ a_mod) - expected_ba))
            assert err < 1e-4

    # 2. Default BF16 output writes valid BF16 safetensors preserving exact r=32, lora_alpha=32
    mod_bf16 = tmp_path / "mod_mute_mid_bf16"
    build_modified_lora_adapter(
        src_bf16,
        mod_bf16,
        variant=SvdBridgeVariant.MUTE_TRACK1_MID,
        mid_band=(2, 3),
    )
    with (mod_bf16 / "adapter_model.safetensors").open("rb") as fh:
        hlen = int.from_bytes(fh.read(8), "little")
        hdr = json.loads(fh.read(hlen))
    assert {m["dtype"] for k, m in hdr.items() if k != "__metadata__"} == {"BF16"}
    src_bf16_loaded = load_safetensors_as_fp32(src_bf16 / "adapter_model.safetensors")
    mod_bf16_loaded = load_safetensors_as_fp32(mod_bf16 / "adapter_model.safetensors")
    # Early/late layers remain bit-identical across BF16 round-trip
    for layer in (0, 1, 4, 5):
        p = f"base_model.model.model.layers.{layer}.mlp.down_proj"
        assert np.array_equal(
            mod_bf16_loaded[f"{p}.lora_A.weight"], src_bf16_loaded[f"{p}.lora_A.weight"]
        )
        assert np.array_equal(
            mod_bf16_loaded[f"{p}.lora_B.weight"], src_bf16_loaded[f"{p}.lora_B.weight"]
        )

    # Verify chord_0p4 scaling
    mod_chord = tmp_path / "mod_chord"
    build_modified_lora_adapter(
        src_f32, mod_chord, variant=SvdBridgeVariant.CHORD_0P4, output_dtype=SafetensorsDtype.F32
    )
    chord_t = load_safetensors_as_fp32(mod_chord / "adapter_model.safetensors")
    p0 = "base_model.model.model.layers.0.mlp.down_proj"
    assert np.allclose(
        chord_t[f"{p0}.lora_B.weight"] @ chord_t[f"{p0}.lora_A.weight"],
        0.4 * (src_tensors[f"{p0}.lora_B.weight"] @ src_tensors[f"{p0}.lora_A.weight"]),
        atol=1e-5,
    )

    # 3. Bridge evaluation stratification, unlocked traps, oracle upper bound & unlocked_examples.md
    ds_rows = [
        DatasetRow(
            data_source="kk",
            prompt=[ChatMessage(role="user", content=f"Puzzle {i}")],
            prompt_text=f"Puzzle {i}",
            ability="logic",
            reward_model=RewardModelSpec(ground_truth='{"Alice": "knight"}'),
            extra_info=KKExtraInfo(
                prompt_id=f"p{i}",
                split="val",
                difficulty="n=5",
                n_people=5,
                signature=f"sig{i}",
                question=f"Puzzle {i}",
            ),
        )
        for i in range(4)
    ]

    def _make_records(correct_counts: dict[str, int]) -> list[EvalRolloutRecord]:
        out: list[EvalRolloutRecord] = []
        for pid, c in correct_counts.items():
            for s_idx in range(8):
                ok = s_idx < c
                out.append(
                    EvalRolloutRecord(
                        prompt_id=pid,
                        difficulty="n=5",
                        sample_idx=s_idx,
                        completion=f"{'Correct' if ok else 'Loop'} answer for {pid} #{s_idx}",
                        reward=1.0 if ok else 0.0,
                        parse_ok=ok,
                        completion_len=100 if ok else 2048,
                        stop_reason="stop" if ok else "length",
                        failure_mode=FailureMode.CORRECT if ok else FailureMode.DOOM_LOOP,
                    )
                )
        return out

    # p0: routine_solved (6/8), p1: frontier (2/8), p2 & p3: trap_0of8 (0/8); mute_mid unlocks p2 (2/8)
    rollouts_by_var = {
        SvdBridgeVariant.FULL.value: _make_records({"p0": 6, "p1": 2, "p2": 0, "p3": 0}),
        SvdBridgeVariant.CHORD_0P4.value: _make_records({"p0": 4, "p1": 1, "p2": 0, "p3": 0}),
        SvdBridgeVariant.MUTE_TRACK1_ALL.value: _make_records({"p0": 2, "p1": 1, "p2": 1, "p3": 0}),
        SvdBridgeVariant.MUTE_TRACK1_MID.value: _make_records({"p0": 5, "p1": 2, "p2": 2, "p3": 0}),
    }
    bridge_summary, unlocked_md = evaluate_bridge_results(
        ds_rows,
        rollouts_by_var,
        task="kk",
        val_file="kk_val_200.parquet",
        adapter=str(src_bf16),
        mid_band=(2, 3),
        track1_scale=0.0,
        chord_scale=0.4,
        n_samples=8,
    )
    assert bridge_summary.stratum_counts == {"routine_solved": 1, "frontier": 1, "trap_0of8": 2}
    assert bridge_summary.unlocked_count == 1
    assert bridge_summary.unlocked_frac == 0.5
    # Oracle picks full on p0 (6/8) and mute_mid on p2 (2/8) -> beats both individual adapters!
    assert (
        bridge_summary.oracle_routed_pass_at_1 > bridge_summary.variants["full"].overall.pass_at_1
    )
    assert bridge_summary.oracle_routed_pass_at_8 == 0.75
    assert "## `p2`" in unlocked_md
    assert "## `p3`" not in unlocked_md

    # 4. Render fig5_svd_tracks_bridge.{svg,png} end-to-end on CPU
    ws = WorkspacePaths(runs_root=tmp_path / "runs")
    run_dir = ws.run("post1_kk_r32_s1").root
    for step, mult in ((10, 0.5), (20, 1.0)):
        step_dir = run_dir / "checkpoints" / f"step_{step}"
        step_dir.mkdir(parents=True, exist_ok=True)
        (step_dir / "adapter_config.json").write_text(
            json.dumps({"r": rank, "lora_alpha": int(alpha), "target_modules": ["down_proj"]})
        )
        save_safetensors_numpy(
            {k: (v * mult if ".lora_B." in k else v) for k, v in src_tensors.items()},
            step_dir / "adapter_model.safetensors",
            dtype=SafetensorsDtype.F32,
        )
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"step": 10, "zero_var_group_frac": 0.3})
        + "\n"
        + json.dumps({"step": 20, "zero_var_group_frac": 0.75})
        + "\n"
    )
    analyze_svd_trajectory(run_dir)
    bridge_sum_path = tmp_path / "bridge_summary.json"
    bridge_sum_path.write_text(json.dumps(bridge_summary.to_row()))
    svg_path, png_path = render_svd_bridge_figure(
        run_dir,
        bridge_summary_path=bridge_sum_path,
        out_dir=tmp_path / "figs",
        ws=ws,
    )
    assert svg_path.exists()
    assert svg_path.stat().st_size > 1000
    assert png_path.exists()
    assert png_path.stat().st_size > 1000

    # 5. CLI registration & Hydra entrypoint round-trip (`rlvr svd-tracks` + `rlvr svd-plots`)
    import subprocess
    import sys

    res_help = CliRunner().invoke(app, ["--help"])
    assert res_help.exit_code == 0
    for cmd in ("svd-tracks", "eval-svd-bridge", "svd-plots"):
        assert cmd in res_help.stdout

    subprocess.run(
        [
            sys.executable,
            "-m",
            "rlvr_analysis.cli",
            "svd-tracks",
            "--run",
            "post1_kk_r32_s1",
            "-o",
            f"runs_root={tmp_path / 'runs'}",
        ],
        check=True,
    )
    cli_figs = tmp_path / "cli_figs"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "rlvr_analysis.cli",
            "svd-plots",
            "--run",
            "post1_kk_r32_s1",
            "--bridge-summary",
            str(bridge_sum_path),
            "--out-dir",
            str(cli_figs),
            "-o",
            f"runs_root={tmp_path / 'runs'}",
        ],
        check=True,
    )
    assert (cli_figs / "fig5_svd_tracks_bridge.svg").exists()
    assert (cli_figs / "fig5_svd_tracks_bridge.png").exists()


def test_eval_svd_bridge_main_multi_lora_orchestration_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    import numpy as np

    from rlvr_analysis.constants import SafetensorsDtype, SvdBridgeVariant
    from rlvr_analysis.eval import eval_svd_bridge
    from rlvr_analysis.io_utils import read_json, read_jsonl
    from rlvr_analysis.schemas import load_dataset_rows
    from rlvr_analysis.train.telemetry import save_safetensors_numpy

    # 1. Build a real 3-puzzle K&K val parquet
    val_df, _ = build_kk_split(
        counts_by_n={3: 3}, seed=77, template="qwen_math", use_one_shot_n2=False, split="val"
    )
    val_path = tmp_path / "kk_val_tiny.parquet"
    val_df.to_parquet(val_path, index=False)
    ds_rows = load_dataset_rows(val_path)

    # 2. Build a synthetic 6-layer r=32 BF16 checkpoint
    rng = np.random.default_rng(99)
    rank, alpha = 32, 32
    ckpt_dir = tmp_path / "runs" / "post1_kk_r32_s1" / "checkpoints" / "step_500"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "adapter_config.json").write_text(
        json.dumps({"r": rank, "lora_alpha": alpha, "target_modules": ["down_proj"]})
    )
    tensors = {}
    for layer in range(6):
        p = f"base_model.model.model.layers.{layer}.mlp.down_proj"
        tensors[f"{p}.lora_A.weight"] = rng.standard_normal((rank, 40)).astype(np.float32)
        tensors[f"{p}.lora_B.weight"] = rng.standard_normal((40, rank)).astype(np.float32)
    save_safetensors_numpy(
        tensors, ckpt_dir / "adapter_model.safetensors", dtype=SafetensorsDtype.BF16
    )

    # 3. Mock vLLM (LLM, SamplingParams, LoRARequest) to verify single-load multi-LoRA execution
    llm_init_calls: list[dict[str, object]] = []
    seen_loras: list[tuple[str, int, str, int | None]] = []

    def _gold_answer_text(gt_json: str) -> str:
        sol: dict[str, str] = json.loads(gt_json)
        return "Final Answer: " + " ".join(f"{name} is a {role}." for name, role in sol.items())

    gold_texts = [_gold_answer_text(r.reward_model.ground_truth) for r in ds_rows]
    loop_text = ("Wait let me check if everyone is a knight or knave again. " * 14).strip()

    # Exact correct counts per (variant, prompt_idx) out of 8 samples:
    # prompt 0 -> routine_solved (full 6/8); prompt 1 -> frontier (full 2/8);
    # prompt 2 -> trap_0of8 (full 0/8, full_null 0/8, unlocked by mute_track1_mid 3/8!)
    hit_schedule: dict[str, list[int]] = {
        SvdBridgeVariant.FULL.value: [6, 2, 0],
        "full_null": [6, 1, 0],
        SvdBridgeVariant.CHORD_0P4.value: [4, 1, 0],
        SvdBridgeVariant.MUTE_TRACK1_ALL.value: [2, 1, 1],
        SvdBridgeVariant.MUTE_TRACK1_MID.value: [5, 2, 3],
    }

    class _FakeSamplingParams:
        def __init__(self, n: int = 1, seed: int | None = None, **kwargs: object) -> None:
            self.kwargs = kwargs
            self.n = int(n)
            self.seed = seed

    class _FakeLoRARequest:
        def __init__(self, lora_name: str, lora_int_id: int, lora_path: str) -> None:
            self.lora_name = lora_name
            self.lora_int_id = lora_int_id
            self.lora_path = lora_path

    class _FakeCand:
        def __init__(self, text: str, finish_reason: str, tok_len: int) -> None:
            self.text = text
            self.finish_reason = finish_reason
            self.token_ids = list(range(tok_len))

    class _FakeOut:
        def __init__(self, outputs: list[_FakeCand]) -> None:
            self.outputs = outputs

    class _FakeTokenizer:
        unk_token_id = 0

        def __init__(self) -> None:
            self._vocab = {"<|endoftext|>": 151643, "<|im_start|>": 151644, "<|im_end|>": 151645}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [self._vocab[text]] if text in self._vocab else [10, 20]

        def convert_tokens_to_ids(self, token: str) -> int | None:
            return self._vocab.get(token)

    class _FakeLLM:
        def __init__(self, **kwargs: object) -> None:
            llm_init_calls.append(kwargs)
            self._tokenizer = _FakeTokenizer()

        def get_tokenizer(self) -> _FakeTokenizer:
            return self._tokenizer

        def generate(
            self,
            prompts: list[str],
            sp: _FakeSamplingParams,
            lora_request: _FakeLoRARequest | None = None,
        ) -> list[_FakeOut]:
            assert lora_request is not None
            assert sp.kwargs["stop"] is None
            assert sp.kwargs["stop_token_ids"] == [151643, 151645, 151644]
            seen_loras.append(
                (lora_request.lora_name, lora_request.lora_int_id, lora_request.lora_path, sp.seed)
            )
            # Verify materialized PEFT adapter on disk is complete and BF16
            ad_dir = Path(lora_request.lora_path)
            assert (ad_dir / "adapter_config.json").exists()
            sf_path = ad_dir / "adapter_model.safetensors"
            assert sf_path.exists()
            with sf_path.open("rb") as fh:
                hlen = int.from_bytes(fh.read(8), "little")
                hdr = json.loads(fh.read(hlen))
            assert {m["dtype"] for k, m in hdr.items() if k != "__metadata__"} == {"BF16"}

            # The null control is explicitly the second generate() call on the `full` LoRA
            # (never inferred from a seed threshold that per-variant seeds could cross).
            n_full_calls = sum(1 for name, *_ in seen_loras if name == "full")
            sched_key = (
                "full_null"
                if lora_request.lora_name == "full" and n_full_calls == 2
                else lora_request.lora_name
            )
            hits = hit_schedule[sched_key]
            outs: list[_FakeOut] = []
            for p_idx in range(len(prompts)):
                cands: list[_FakeCand] = []
                for s_idx in range(sp.n):
                    if s_idx < hits[p_idx]:
                        cands.append(_FakeCand(gold_texts[p_idx], "stop", 42))
                    else:
                        cands.append(_FakeCand(loop_text, "length", 2048))
                outs.append(_FakeOut(cands))
            return outs

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.__dict__.update({"LLM": _FakeLLM, "SamplingParams": _FakeSamplingParams})
    fake_vllm_lora = types.ModuleType("vllm.lora")
    fake_vllm_req = types.ModuleType("vllm.lora.request")
    fake_vllm_req.__dict__["LoRARequest"] = _FakeLoRARequest
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.lora", fake_vllm_lora)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", fake_vllm_req)

    # 4. Run real Hydra entrypoint eval_svd_bridge.main
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(
            config_name="config",
            overrides=[
                "task=kk",
                f"runs_root={tmp_path / 'runs'}",
                f"+bridge.adapter_path={ckpt_dir}",
                f"+bridge.val_file={val_path}",
                "+bridge.n_samples=8",
                "+bridge.mid_start=2",
                "+bridge.mid_end=3",
                "+bridge.track1_scale=0.0",
                "+bridge.chord_scale=0.4",
            ],
        )

    eval_svd_bridge.main.__wrapped__(cfg)

    # Single vLLM load with multi-LoRA enabled (4 variants + 5th fresh null draw reusing full LoRA)
    assert len(llm_init_calls) == 1
    assert llm_init_calls[0]["enable_lora"] is True
    assert llm_init_calls[0]["max_loras"] == 4
    assert llm_init_calls[0]["max_lora_rank"] == 32
    # Every variant is an independent draw (own seed), like the null control: sharing `full`'s
    # seed would replay its random numbers and bias net_unlocked_frac downward.
    assert [(name, seed) for name, _, _, seed in seen_loras] == [
        ("full", 1),
        ("chord_0p4", 101),
        ("mute_track1_all", 201),
        ("mute_track1_mid", 301),
        ("full", 1001),
    ]
    expected_seeds = {
        "full": 1,
        "chord_0p4": 101,
        "mute_track1_all": 201,
        "mute_track1_mid": 301,
        "full_null": 1001,
    }
    assert eval_svd_bridge.bridge_variant_seeds(1) == expected_seeds
    for base_seed in (0, 1, 7, 900, 1000, 12345):
        seeds = eval_svd_bridge.bridge_variant_seeds(base_seed)
        assert seeds["full"] == base_seed
        assert len(set(seeds.values())) == len(seeds) == 5

    out_dir = tmp_path / "runs" / "evals" / "svd_bridge_kk_post1_kk_r32_s1_step_500"
    summary = read_json(out_dir / "summary.json")
    assert summary["mid_band"] == [2, 3]
    assert summary["sampling_seed"] == 1
    assert summary["null_sampling_seed"] == 1001
    assert summary["variant_seeds"] == expected_seeds
    assert summary["stratum_counts"] == {"routine_solved": 1, "frontier": 1, "trap_0of8": 1}
    assert summary["unlocked_count"] == 1
    assert summary["unlocked_frac"] == 1.0
    assert summary["null_unlocked_count"] == 0
    assert summary["null_unlocked_frac"] == 0.0
    assert summary["net_unlocked_frac"] == 1.0
    assert summary["oracle_routed_pass@8"] == 1.0
    assert summary["null_oracle_routed_pass@8"] == round(2 / 3, 4)
    assert summary["net_oracle_gain_pass@8"] == round(1 / 3, 4)
    assert summary["variants"]["full"]["by_stratum"]["trap_0of8"]["failure_modes"]["doom_loop"] == 8
    assert "full_null" in summary["variants"]

    for var in ("full", "full_null", "chord_0p4", "mute_track1_all", "mute_track1_mid"):
        assert len(read_jsonl(out_dir / f"rollouts_{var}.jsonl")) == 24
    unlocked_md = (out_dir / "unlocked_examples.md").read_text(encoding="utf-8")
    assert ds_rows[2].extra_info.prompt_id in unlocked_md
    assert ds_rows[0].extra_info.prompt_id not in unlocked_md
    assert "Null control" in unlocked_md


def test_svd_review_regressions_null_control_discovery_and_hydra_preservation(
    tmp_path: Path,
) -> None:
    import subprocess
    import sys

    import numpy as np

    from rlvr_analysis.autopsy.svd_tracks import (
        _find_eval_pass8_by_prompt,
        analyze_svd_trajectory,
        discover_run_checkpoints,
    )
    from rlvr_analysis.config import WorkspacePaths
    from rlvr_analysis.constants import (
        FailureMode,
        SafetensorsDtype,
        SvdBridgeVariant,
    )
    from rlvr_analysis.eval.eval_svd_bridge import (
        bridge_adapter_tag,
        evaluate_bridge_results,
        stratify_prompts_by_full_counts,
    )
    from rlvr_analysis.plots.svd_figures import _discover_bridge_summary
    from rlvr_analysis.schemas import (
        ChatMessage,
        DatasetRow,
        EvalRolloutRecord,
        KKExtraInfo,
        RewardModelSpec,
    )
    from rlvr_analysis.train.telemetry import save_safetensors_numpy

    # 1. Binomial null-control regression test: two independent draws of the same policy
    # must give raw unlocked_frac > 0 (selection bias) while net_unlocked_frac ≈ 0!
    rng = np.random.default_rng(2026)
    n_prompts = 400
    probs = np.where(rng.random(n_prompts) < 0.30, 0.0, rng.uniform(0.05, 0.70, n_prompts))
    ds_rows = [
        DatasetRow(
            data_source="kk",
            prompt=[ChatMessage(role="user", content=f"Q{i}")],
            prompt_text=f"Q{i}",
            ability="logic",
            reward_model=RewardModelSpec(ground_truth='{"A": "knight"}'),
            extra_info=KKExtraInfo(
                prompt_id=f"p{i:04d}",
                split="val",
                difficulty="n=5",
                n_people=5,
                signature=f"s{i}",
                question=f"Q{i}",
            ),
        )
        for i in range(n_prompts)
    ]

    def _sample_policy(p_vec: np.ndarray) -> list[EvalRolloutRecord]:
        out: list[EvalRolloutRecord] = []
        draws = rng.random((len(p_vec), 8)) < p_vec[:, None]
        for idx, row in enumerate(ds_rows):
            for s_idx in range(8):
                ok = bool(draws[idx, s_idx])
                out.append(
                    EvalRolloutRecord(
                        prompt_id=row.extra_info.prompt_id,
                        difficulty="n=5",
                        sample_idx=s_idx,
                        completion="ok" if ok else "bad",
                        reward=1.0 if ok else 0.0,
                        parse_ok=ok,
                        completion_len=50,
                        stop_reason="stop",
                        failure_mode=FailureMode.CORRECT if ok else FailureMode.CLEAN_WRONG,
                    )
                )
        return out

    null_summary, _ = evaluate_bridge_results(
        ds_rows,
        {
            SvdBridgeVariant.FULL.value: _sample_policy(probs),
            "full_null": _sample_policy(probs),
            SvdBridgeVariant.MUTE_TRACK1_MID.value: _sample_policy(probs),
        },
        task="kk",
        val_file="val.parquet",
        adapter="runs/post1_kk_r32_s1/checkpoints/step_500",
        mid_band=(10, 26),
        track1_scale=0.0,
        chord_scale=0.4,
        n_samples=8,
    )
    assert null_summary.unlocked_frac > 0.03  # raw metric has positive selection bias
    assert null_summary.null_unlocked_frac is not None
    assert null_summary.null_unlocked_frac > 0.03
    assert null_summary.net_unlocked_frac is not None
    assert abs(null_summary.net_unlocked_frac) < 0.05  # bias-corrected net effect ≈ 0
    assert null_summary.net_oracle_gain_pass_at_1 is not None
    assert abs(null_summary.net_oracle_gain_pass_at_1) < 0.03
    assert null_summary.net_oracle_gain_pass_at_8 is not None
    assert abs(null_summary.net_oracle_gain_pass_at_8) < 0.03

    # n_samples < 8 must be rejected loudly rather than mislabeling pass@n as pass@8 / trap_0of8
    with pytest.raises(ValueError, match="n_samples >= 8"):
        stratify_prompts_by_full_counts({"p0": 0}, n_samples=4)

    # 2. Strict bridge summary discovery (no cross-run fallback, no s1/s10 collision, numeric sort)
    assert (
        bridge_adapter_tag("runs/post1_kk_r32_s1/checkpoints/step_200/actor/lora_adapter")
        == "post1_kk_r32_s1_step_200"
    )
    ws = WorkspacePaths(runs_root=tmp_path / "runs")
    (ws.evals_dir / "svd_bridge_kk_post1_kk_r32_s10_step_500").mkdir(parents=True)
    (ws.evals_dir / "svd_bridge_kk_post1_kk_r32_s10_step_500" / "summary.json").write_text(
        json.dumps({"task": "kk", "adapter": "runs/post1_kk_r32_s10/checkpoints/step_500"})
    )
    (ws.evals_dir / "svd_bridge_kk_other_run_step_500").mkdir(parents=True)
    (ws.evals_dir / "svd_bridge_kk_other_run_step_500" / "summary.json").write_text(
        json.dumps({"task": "kk", "adapter": "runs/other_run/checkpoints/step_500"})
    )
    assert _discover_bridge_summary("post1_kk_r32_s1", ws) is None

    for step in (50, 200):
        d = ws.evals_dir / f"svd_bridge_kk_post1_kk_r32_s1_step_{step}"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(
            json.dumps({"task": "kk", "adapter": f"runs/post1_kk_r32_s1/checkpoints/step_{step}"})
        )
    chosen_bridge = _discover_bridge_summary("post1_kk_r32_s1", ws)
    assert chosen_bridge is not None
    assert chosen_bridge.parent.name == "svd_bridge_kk_post1_kk_r32_s1_step_200"

    # 3. _find_eval_pass8_by_prompt: exact run boundary, skips masked & n=1 rollouts_eval, numeric sort
    def _write_eval_dump(path: Path, n_per_prompt: int, score: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps({"prompt_id": "p0", "sample_idx": s, "reward": score})
            for s in range(n_per_prompt)
        ]
        path.write_text("\n".join(lines) + "\n")

    _write_eval_dump(ws.evals_dir / "kk_post1_kk_r32_s1_step_50_n8" / "rollouts.jsonl", 8, 0.0)
    _write_eval_dump(ws.evals_dir / "kk_post1_kk_r32_s1_step_200_n8" / "rollouts.jsonl", 8, 1.0)
    _write_eval_dump(
        ws.evals_dir / "kk_post1_kk_r32_s1_step_200_drop_attn_n8" / "rollouts.jsonl", 8, 0.0
    )
    _write_eval_dump(ws.evals_dir / "kk_post1_kk_r32_s10_step_500_n8" / "rollouts.jsonl", 8, 0.0)
    # n=1 training eval under runs/<run>/rollouts_eval/ must NOT shadow n=8 eval!
    _write_eval_dump(ws.run("post1_kk_r32_s1").rollouts_eval_dir / "500.jsonl", 1, 0.0)

    pass8_map, chosen_eval = _find_eval_pass8_by_prompt("post1_kk_r32_s1", ws, final_step=200)
    assert chosen_eval == ws.evals_dir / "kk_post1_kk_r32_s1_step_200_n8" / "rollouts.jsonl"
    assert pass8_map == {"p0": (8, 8)}

    # Even without final_step, numeric sorting picks step_200 over step_50
    _, chosen_eval_auto = _find_eval_pass8_by_prompt("post1_kk_r32_s1", ws, final_step=None)
    assert chosen_eval_auto == ws.evals_dir / "kk_post1_kk_r32_s1_step_200_n8" / "rollouts.jsonl"

    # 4. global_step_* discovery, step_k precedence over global_step_k, final/ step from metrics.jsonl,
    #    abs_cos_u_step values None on first step, and Hydra training directory preservation
    def _write_tiny_adapter(dst: Path, b_scale: float) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "adapter_config.json").write_text(
            json.dumps({"r": 2, "lora_alpha": 32, "target_modules": ["down_proj"]})
        )
        p = "base_model.model.model.layers.0.mlp.down_proj"
        save_safetensors_numpy(
            {
                f"{p}.lora_A.weight": np.eye(2, 8, dtype=np.float32),
                f"{p}.lora_B.weight": b_scale * np.eye(8, 2, dtype=np.float32),
            },
            dst / "adapter_model.safetensors",
            dtype=SafetensorsDtype.F32,
        )

    run_gs = ws.run("post1_kk_r32_s1")
    _write_tiny_adapter(run_gs.checkpoints_dir / "step_10", b_scale=1.0)
    _write_tiny_adapter(
        run_gs.checkpoints_dir / "global_step_10" / "actor" / "lora_adapter", b_scale=9.0
    )
    _write_tiny_adapter(
        run_gs.checkpoints_dir / "global_step_20" / "actor" / "lora_adapter", b_scale=2.0
    )
    _, discovered = discover_run_checkpoints(run_gs.root)
    assert [s for s, _ in discovered] == [10, 20]
    assert (
        discovered[0][1] == run_gs.checkpoints_dir / "step_10"
    )  # step_10 wins over global_step_10
    assert discovered[1][1] == run_gs.checkpoints_dir / "global_step_20" / "actor" / "lora_adapter"

    # SFT-style final/ infers step=64 from metrics.jsonl
    run_sft = ws.run("post1_kk_sft_last_r32")
    _write_tiny_adapter(run_sft.checkpoints_dir / "final", b_scale=1.5)
    run_sft.metrics_file.write_text(
        json.dumps({"step": 32, "sft_loss": 1.2})
        + "\n"
        + json.dumps({"step": 64, "sft_loss": 0.4})
        + "\n"
    )
    _, sft_ckpts = discover_run_checkpoints(run_sft.root)
    assert [s for s, _ in sft_ckpts] == [64]

    # abs_cos_u_step keeps its track keys with None on first step (no fake 0.0, and no empty
    # struct that Parquet cannot write), populated on second step
    traj_rows, traj_sum = analyze_svd_trajectory(run_gs.root)
    first_step_cos = next(r for r in traj_rows if r.step == 10).abs_cos_u_step
    assert first_step_cos
    assert all(v is None for v in first_step_cos.values())
    assert traj_sum["by_step"]["10"]["abs_cos_u_step"] == {}
    assert traj_sum["by_step"]["20"]["abs_cos_u_step"]["1"] >= 0.99

    # Hydra training config/overrides under runs/<run>/hydra/.hydra/ must never be overwritten!
    hydra_dot = run_gs.root / "hydra" / ".hydra"
    hydra_dot.mkdir(parents=True)
    orig_overrides = "- +exp=post1_kk_r32\n- seed=1\n"
    orig_cfg = "exp_name: post1_kk_r32_s1\n"
    (hydra_dot / "overrides.yaml").write_text(orig_overrides)
    (hydra_dot / "config.yaml").write_text(orig_cfg)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "rlvr_analysis.cli",
            "svd-tracks",
            "--run",
            "post1_kk_r32_s1",
            "-o",
            f"runs_root={ws.runs_root}",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "rlvr_analysis.cli",
            "svd-plots",
            "--run",
            "post1_kk_r32_s1",
            "--out-dir",
            str(tmp_path / "figs_out"),
            "-o",
            f"runs_root={ws.runs_root}",
        ],
        check=True,
    )
    assert (hydra_dot / "overrides.yaml").read_text() == orig_overrides
    assert (hydra_dot / "config.yaml").read_text() == orig_cfg


def test_svd_trajectory_single_positive_checkpoint_parquet_and_figure(tmp_path: Path) -> None:
    """A run with exactly one positive checkpoint (e.g. non-chrono SFT `final/`) must not crash."""
    import numpy as np
    import pandas as pd

    from rlvr_analysis.autopsy.svd_tracks import analyze_svd_trajectory
    from rlvr_analysis.config import WorkspacePaths
    from rlvr_analysis.plots.svd_figures import render_svd_bridge_figure
    from rlvr_analysis.train.telemetry import save_safetensors_numpy

    rng = np.random.default_rng(7)
    rank = 4
    prefix = "base_model.model.model.layers.0.self_attn.o_proj"

    def _write_adapter(dst: Path, *, zero_b: bool = False) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "adapter_config.json").write_text(
            json.dumps({"r": rank, "lora_alpha": 32, "target_modules": ["o_proj"]})
        )
        b = np.zeros((12, rank)) if zero_b else rng.standard_normal((12, rank))
        save_safetensors_numpy(
            {
                f"{prefix}.lora_A.weight": rng.standard_normal((rank, 12)).astype(np.float32),
                f"{prefix}.lora_B.weight": b.astype(np.float32),
            },
            dst / "adapter_model.safetensors",
        )

    ws = WorkspacePaths(runs_root=tmp_path / "runs")

    # (a) RL-style: step_0 A_0 plus a single milestone step_10
    run_single = ws.run("post1_kk_r4_single")
    _write_adapter(run_single.checkpoints_dir / "step_0", zero_b=True)
    _write_adapter(run_single.checkpoints_dir / "step_10")

    # (b) SFT-style: only checkpoints/final/, step inferred from metrics.jsonl
    run_sft = ws.run("post1_kk_sft_last_r4")
    _write_adapter(run_sft.checkpoints_dir / "final")
    run_sft.root.mkdir(parents=True, exist_ok=True)
    run_sft.metrics_file.write_text(
        json.dumps({"step": 32, "sft_loss": 1.2})
        + "\n"
        + json.dumps({"step": 64, "sft_loss": 0.4})
        + "\n"
    )

    for run_paths, expected_step in ((run_single, 10), (run_sft, 64)):
        rows, summary = analyze_svd_trajectory(run_paths.root)
        assert summary["steps"] == [expected_step]
        assert len(rows) == 1
        track_keys = {str(k) for k in summary["track_indices"]}
        assert track_keys

        # First (and only) step: keys present, values None (no previous step, not a fake 0.0)
        assert set(rows[0].abs_cos_u_step) == track_keys
        assert all(v is None for v in rows[0].abs_cos_u_step.values())
        assert summary["by_step"][str(expected_step)]["abs_cos_u_step"] == {}
        # Real (non-null) lock-in vs. final stays populated
        assert rows[0].abs_cos_u_to_final["1"] >= 0.99

        # Parquet round-trip keeps the struct children and the nulls
        df = pd.read_parquet(run_paths.svd_trajectory_file)
        assert len(df) == 1
        assert int(df["step"].iloc[0]) == expected_step
        step_cos = df["abs_cos_u_step"].iloc[0]
        assert set(step_cos) == track_keys
        assert all(pd.isna(v) for v in step_cos.values())
        assert all(v is not None and v == v for v in df["abs_cos_u_to_final"].iloc[0].values())

        svg_path, png_path = render_svd_bridge_figure(
            run_paths.root, out_dir=tmp_path / f"figs_{run_paths.root.name}", ws=ws
        )
        assert svg_path.stat().st_size > 1000
        assert png_path.stat().st_size > 1000
