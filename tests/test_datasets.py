"""Dataset building & loading: determinism, zero leakage, scoreable ground truths, stable schema.

A broken dataset silently corrupts every downstream number, and Posts 2 & 3 re-read these
Parquets without rebuilding them.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from rlvr_analysis.config import WorkspacePaths
from rlvr_analysis.constants import MATH_AUDIT_STRATA, PerturbationSplit, PromptTemplate
from rlvr_analysis.data.build_kk import (
    build_kk_split,
    format_hf_kk_rows,
    generate_unique_puzzle,
    puzzle_signature,
    sample_hf_kk_by_n,
    sample_hf_perturbed_kk,
)
from rlvr_analysis.data.build_math import format_math_rows, level_to_bucket, stratify_math_500
from rlvr_analysis.data.templates import render_prompt
from rlvr_analysis.data.verifiers import compute_score, verify_kk
from rlvr_analysis.schemas import (
    DatasetRow,
    KKExtraInfo,
    MathExtraInfo,
    dataset_rows_from_frame,
    load_dataset_rows,
)

DATASET_COLUMNS = ["data_source", "prompt", "prompt_text", "ability", "reward_model", "extra_info"]
KK_EXTRA_KEYS = [
    "prompt_id",
    "split",
    "difficulty",
    "n_people",
    "perturbation",
    "signature",
    "question",
]
MATH_EXTRA_KEYS = ["prompt_id", "split", "difficulty", "level", "subject", "question"]


def _kk_split(seed: int = 11, split: str = "val", **kwargs: object) -> pd.DataFrame:
    params: dict = {
        "counts_by_n": {3: 4, 5: 3, 7: 2},
        "seed": seed,
        "template": "qwen_math",
        "use_one_shot_n2": False,
        "split": split,
    }
    params.update(kwargs)
    return build_kk_split(**params)[0]


def _hf_kk_record(names: list[str], index: int, solution: list[bool] | None = None) -> dict:
    return {
        "quiz": f"You meet {len(names)} inhabitants: {', '.join(names)}. Puzzle #{index}.",
        "names": names,
        "knight_knave": {"knight": "knight", "knave": "knave"},
        "solution": solution or [i % 2 == 0 for i in range(len(names))],
        "index": index,
    }


def _kk_info(row: DatasetRow) -> KKExtraInfo:
    assert isinstance(row.extra_info, KKExtraInfo)
    return row.extra_info


def _math_info(row: DatasetRow) -> MathExtraInfo:
    assert isinstance(row.extra_info, MathExtraInfo)
    return row.extra_info


def _stated_answer(solution: dict[str, str]) -> str:
    return "Final Answer: " + " ".join(f"{name} is a {role}." for name, role in solution.items())


# ---------------------------------------------------------------------------
# Synthetic K&K generator
# ---------------------------------------------------------------------------
def test_kk_split_is_deterministic_per_seed() -> None:
    assert _kk_split(seed=11).equals(_kk_split(seed=11))
    sig = lambda df: [x["signature"] for x in df["extra_info"]]  # noqa: E731
    assert sig(_kk_split(seed=11)) != sig(_kk_split(seed=12))


def test_kk_split_schema_ids_and_difficulty_labels() -> None:
    df = _kk_split()
    assert list(df.columns) == DATASET_COLUMNS
    assert len(df) == 9
    assert set(df["data_source"]) == {"kk"}
    assert set(df["ability"]) == {"logic"}

    infos = list(df["extra_info"])
    assert all(list(info) == KK_EXTRA_KEYS for info in infos)
    assert len({info["prompt_id"] for info in infos}) == len(infos)
    assert len({info["signature"] for info in infos}) == len(infos)
    assert [info["difficulty"] for info in infos] == ["n=3"] * 4 + ["n=5"] * 3 + ["n=7_ood"] * 2
    assert {info["split"] for info in infos} == {"val"}
    assert {info["perturbation"] for info in infos} == {"none"}
    for info, reward_model in zip(infos, df["reward_model"], strict=True):
        assert list(reward_model) == ["style", "ground_truth"]
        assert reward_model["style"] == "rule"
        assert len(json.loads(reward_model["ground_truth"])) == info["n_people"]
        assert info["signature"] == puzzle_signature(info["question"])
        assert f"You meet {info['n_people']} inhabitants:" in info["question"]


def test_kk_train_and_val_never_share_a_puzzle() -> None:
    val_df, val_sigs = build_kk_split(
        counts_by_n={2: 6, 3: 6}, seed=1, template="qwen_math", use_one_shot_n2=False, split="val"
    )
    # Same seed + same sizes would regenerate the identical puzzles without the exclusion set
    train_df, train_sigs = build_kk_split(
        counts_by_n={2: 6, 3: 6},
        seed=1,
        template="qwen_math",
        use_one_shot_n2=False,
        split="train",
        forbidden_signatures=val_sigs,
    )
    assert len(val_sigs) == len(train_sigs) == 12
    assert val_sigs.isdisjoint(train_sigs)
    assert set(val_df["prompt_text"]).isdisjoint(train_df["prompt_text"])


@pytest.mark.parametrize("n", [2, 3, 5, 8])
def test_generated_puzzle_solution_is_graded_correct_and_any_flip_is_wrong(n: int) -> None:
    puzzle = generate_unique_puzzle(n, random.Random(n))
    assert puzzle.n_people == n
    assert set(puzzle.solution.values()) <= {"knight", "knave"}
    assert all(name in puzzle.question for name in puzzle.solution)

    assert verify_kk(_stated_answer(puzzle.solution), puzzle.solution).score == 1.0
    for name, role in puzzle.solution.items():
        flipped = {**puzzle.solution, name: "knave" if role == "knight" else "knight"}
        wrong = verify_kk(_stated_answer(flipped), puzzle.solution)
        assert wrong.parse_ok is True
        assert wrong.score == 0.0


def test_generate_unique_puzzle_rejects_unsupported_sizes() -> None:
    with pytest.raises(ValueError, match="out of supported range"):
        generate_unique_puzzle(1, random.Random(0))
    with pytest.raises(ValueError, match="out of supported range"):
        generate_unique_puzzle(21, random.Random(0))


# ---------------------------------------------------------------------------
# Every stored row must be self-consistent: prompts match the templates, gold answers score 1
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("template", list(PromptTemplate))
@pytest.mark.parametrize("one_shot", [False, True])
def test_kk_rows_prompt_text_matches_template_and_gold_scores_one(
    template: PromptTemplate, one_shot: bool
) -> None:
    df = _kk_split(template=template, use_one_shot_n2=one_shot)
    for row in dataset_rows_from_frame(df):
        question = row.extra_info.question
        assert row.prompt_text == render_prompt(
            question, task="kk", template=template, use_one_shot_n2=one_shot
        )
        if template is PromptTemplate.QWEN_MATH:
            chatml = "".join(f"<|im_start|>{m.role}\n{m.content}<|im_end|>\n" for m in row.prompt)
            assert chatml + "<|im_start|>assistant\n" == row.prompt_text
        else:
            assert [m.content for m in row.prompt] == [row.prompt_text]

        gold = json.loads(row.reward_model.ground_truth)
        # Graded exactly the way verl does: (data_source, completion, ground_truth string)
        assert compute_score(
            row.data_source, _stated_answer(gold), row.reward_model.ground_truth
        ) == {
            "score": 1.0,
            "parse_ok": 1.0,
        }


def test_math_rows_schema_fallbacks_and_gold_scores_one() -> None:
    records = [
        {"problem": " Compute 3+4. ", "answer": "7", "level": "Level 1", "subject": "Algebra"},
        {
            "problem": "Half?",
            "solution": r"So \boxed{\frac{1}{2}}.",
            "level": 5,
            "type": "Geometry",
        },
        {"problem": "Bare?", "answer": " 2 "},
    ]
    df = format_math_rows(records, template="qwen_math", split="val_200")
    assert list(df.columns) == DATASET_COLUMNS
    rows = dataset_rows_from_frame(df)
    assert [list(info) for info in df["extra_info"]] == [MATH_EXTRA_KEYS] * 3

    assert [r.extra_info.prompt_id for r in rows] == [
        "math_val_200_00000",
        "math_val_200_00001",
        "math_val_200_00002",
    ]
    assert [r.extra_info.question for r in rows] == ["Compute 3+4.", "Half?", "Bare?"]
    # answer falls back to the solution's last \boxed{}; subject to `type`; level to "Level 3"
    assert [r.reward_model.ground_truth for r in rows] == ["7", r"\frac{1}{2}", "2"]
    assert [_math_info(r).subject for r in rows] == ["Algebra", "Geometry", "unknown"]
    assert [_math_info(r).level for r in rows] == ["Level 1", "5", "Level 3"]
    assert [r.extra_info.difficulty for r in rows] == ["easy_l1_2", "hard_l5", "med_l3_4"]

    for row in rows:
        assert row.data_source == "math"
        assert row.ability == "math"
        assert row.prompt_text == render_prompt(row.extra_info.question, task="math")
        gold_completion = f"Therefore \\boxed{{{row.reward_model.ground_truth}}}"
        assert compute_score("math", gold_completion, row.reward_model.ground_truth)["score"] == 1.0


def test_math_gold_extraction_handles_braceless_boxes_and_drops_unanswerable_rows() -> None:
    """Regression for real Hendrycks MATH train rows found by building the official dataset."""
    records = [
        {"problem": "p0", "solution": r"our answer is $\boxed 2$.", "level": "Level 3"},
        {
            "problem": "p1",
            "solution": r"there are $\boxed{}$ primes in that range.",
            "level": "Level 5",
        },
        {"problem": "p2", "solution": r"first \boxed{3}, so $x^2 + y^2 = \boxed 9$."},
        {"problem": "p3", "solution": "no box at all"},
        {"problem": "p4", "solution": r"so \boxed{\frac{1}{2}}"},
        {"problem": "p5", "answer": "", "solution": r"\boxed{7}"},
        {"problem": "p6", "solution": r"$\boxed 4$ is wrong; the answer is \boxed{5}."},
    ]
    rows = dataset_rows_from_frame(format_math_rows(records, template="qwen_math", split="train"))
    # Unanswerable records (empty box, no box, explicitly empty answer) are dropped, and the
    # surviving rows keep their source index in `prompt_id`
    assert [(r.extra_info.prompt_id, r.reward_model.ground_truth) for r in rows] == [
        ("math_train_00000", "2"),
        ("math_train_00002", "9"),  # the last box wins, braced or not
        ("math_train_00004", r"\frac{1}{2}"),
        ("math_train_00006", "5"),
    ]
    assert all(r.reward_model.ground_truth for r in rows)


# ---------------------------------------------------------------------------
# Official K-and-K (HuggingFace) formatting & sampling
# ---------------------------------------------------------------------------
def test_hf_kk_rows_ids_difficulty_and_role_mapping() -> None:
    records = [
        _hf_kk_record(["Ann", "Ben", "Cid"], index=41, solution=[True, False, False]),
        {
            k: v
            for k, v in _hf_kk_record(["A", "B", "C", "D", "E", "F", "G"], 0).items()
            if k != "index"
        },
    ]
    rows = dataset_rows_from_frame(
        format_hf_kk_rows(records, template="qwen_math", use_one_shot_n2=False, split="val_200")
    )
    assert [r.extra_info.prompt_id for r in rows] == ["kk_val_200_n3_0041", "kk_val_200_n7_0001"]
    assert [r.extra_info.difficulty for r in rows] == ["n=3", "n=7_ood"]
    assert json.loads(rows[0].reward_model.ground_truth) == {
        "Ann": "knight",
        "Ben": "knave",
        "Cid": "knave",
    }
    assert _kk_info(rows[0]).signature == puzzle_signature(rows[0].extra_info.question)


@pytest.mark.parametrize(
    ("perturbation", "keeps_one_shot"),
    [
        (None, True),
        (PerturbationSplit.PERTURBED_LEAF, True),
        # Role vocabulary changes, so the knight/knave worked example would be misleading
        (PerturbationSplit.FLIP_ROLE, False),
        (PerturbationSplit.RANDOM_PAIR, False),
    ],
)
def test_hf_kk_one_shot_is_dropped_only_for_role_changing_perturbations(
    perturbation: PerturbationSplit | None, keeps_one_shot: bool
) -> None:
    df = format_hf_kk_rows(
        [_hf_kk_record(["Ann", "Ben"], index=3)],
        template="qwen_math",
        use_one_shot_n2=True,
        split="perturbed",
        perturbation=perturbation,
    )
    (row,) = dataset_rows_from_frame(df)
    assert ("Example:" in row.prompt_text) is keeps_one_shot
    if perturbation is None:
        assert row.extra_info.difficulty == "n=2"
        assert _kk_info(row).perturbation == "none"
        assert row.extra_info.prompt_id == "kk_perturbed_n2_0003"
    else:
        assert row.extra_info.difficulty == f"n=2_{perturbation}"
        assert _kk_info(row).perturbation == perturbation
        assert row.extra_info.prompt_id == f"kk_{perturbation}_n2_0003"


def test_sample_hf_kk_by_n_is_deterministic_disjoint_by_seed_and_bounds_checked() -> None:
    ds = {
        "3ppl": [_hf_kk_record(["A", "B", "C"], i) for i in range(20)],
        "4ppl": [_hf_kk_record(["A", "B", "C", "D"], i) for i in range(5)],
    }
    picked = sample_hf_kk_by_n(ds, {4: 5, 3: 6, 5: 0}, seed=9000)
    assert picked == sample_hf_kk_by_n(ds, {4: 5, 3: 6, 5: 0}, seed=9000)
    assert [len(r["names"]) for r in picked] == [3] * 6 + [4] * 5
    assert len({r["index"] for r in picked[:6]}) == 6
    # Taking a whole split keeps the official order (no shuffle)
    assert [r["index"] for r in picked[6:]] == [0, 1, 2, 3, 4]
    assert picked[:6] != sample_hf_kk_by_n(ds, {3: 6}, seed=1)
    # The source dataset is never mutated by sampling
    assert [r["index"] for r in ds["3ppl"]] == list(range(20))

    with pytest.raises(ValueError, match="only 5 available"):
        sample_hf_kk_by_n(ds, {4: 6}, seed=0)


def test_sample_hf_perturbed_kk_groups_by_puzzle_size() -> None:
    pool = [_hf_kk_record(["A"] * n, i) for i, n in enumerate([6, 7, 6, 7, 6, 6, 7, 5])]
    ds = {"flip_role": pool, "random_pair": []}
    picked = sample_hf_perturbed_kk(ds, "flip_role", {6: 3, 7: 2}, seed=5)
    assert picked == sample_hf_perturbed_kk(ds, PerturbationSplit.FLIP_ROLE, {6: 3, 7: 2}, seed=5)
    assert [len(r["names"]) for r in picked] == [6, 6, 6, 7, 7]
    assert len({r["index"] for r in picked}) == 5

    with pytest.raises(ValueError, match="only 3 available"):
        sample_hf_perturbed_kk(ds, "flip_role", {7: 4}, seed=5)
    with pytest.raises(ValueError, match="not_a_split"):
        sample_hf_perturbed_kk(ds, "not_a_split", {6: 1}, seed=5)


# ---------------------------------------------------------------------------
# MATH stratification
# ---------------------------------------------------------------------------
def test_level_to_bucket_covers_all_levels_and_defaults_to_medium() -> None:
    assert [level_to_bucket(f"Level {i}") for i in range(1, 6)] == [
        "easy_l1_2",
        "easy_l1_2",
        "med_l3_4",
        "med_l3_4",
        "hard_l5",
    ]
    assert level_to_bucket(4) == "med_l3_4"
    assert level_to_bucket("Level ?") == "med_l3_4"


def test_stratify_math_500_is_deterministic_exact_and_bounds_checked() -> None:
    records = [
        {"problem": f"p{i}", "answer": str(i), "level": f"Level {1 + i % 5}"} for i in range(100)
    ]
    strata = {"easy_l1_2": 10, "med_l3_4": 15, "hard_l5": 5}
    picked = stratify_math_500(records, strata, seed=42)
    assert picked == stratify_math_500(records, strata, seed=42)
    assert picked != stratify_math_500(records, strata, seed=43)
    assert len({r["problem"] for r in picked}) == 30
    counts: dict[str, int] = {}
    for rec in picked:
        bucket = level_to_bucket(rec["level"]).value
        counts[bucket] = counts.get(bucket, 0) + 1
    assert counts == strata

    with pytest.raises(ValueError, match="only 20 available"):
        stratify_math_500(records, {"hard_l5": 21}, seed=42)


# ---------------------------------------------------------------------------
# Loading: Parquet round-trip & validation
# ---------------------------------------------------------------------------
def test_parquet_roundtrip_preserves_every_field(tmp_path: Path) -> None:
    for name, df in {
        "kk": _kk_split(use_one_shot_n2=True),
        "math": format_math_rows(
            [{"problem": "Compute 3+4.", "answer": "7", "level": "Level 2"}],
            template="r1_think",
            split="math_500",
        ),
    }.items():
        path = tmp_path / f"{name}.parquet"
        df.to_parquet(path, index=False)
        loaded = load_dataset_rows(path)
        assert loaded == dataset_rows_from_frame(df)
        assert pd.DataFrame([row.to_row() for row in loaded]).equals(df)


def test_loading_tolerates_extra_fields_but_rejects_missing_ones(tmp_path: Path) -> None:
    (record,) = _kk_split(counts_by_n={3: 1}).to_dict(orient="records")

    # Older / hand-built Parquets with additional columns or metadata still load
    legacy = {**record, "legacy_col": 1, "extra_info": {**record["extra_info"], "source": "v0"}}
    row = DatasetRow.model_validate(legacy)
    assert row.extra_info.prompt_id == record["extra_info"]["prompt_id"]
    assert "legacy_col" not in row.to_row()

    for missing in ("prompt_text", "reward_model", "extra_info"):
        broken = {k: v for k, v in record.items() if k != missing}
        with pytest.raises(ValidationError, match=missing):
            DatasetRow.model_validate(broken)
    no_gold = {**record, "reward_model": {"style": "rule"}}
    with pytest.raises(ValidationError, match="ground_truth"):
        DatasetRow.model_validate(no_gold)
    no_id = {
        **record,
        "extra_info": {k: v for k, v in record["extra_info"].items() if k != "prompt_id"},
    }
    with pytest.raises(ValidationError, match="prompt_id"):
        DatasetRow.model_validate(no_id)

    path = tmp_path / "broken.parquet"
    pd.DataFrame([{"prompt_text": record["prompt_text"]}]).to_parquet(path, index=False)
    with pytest.raises(ValidationError):
        load_dataset_rows(path)


# ---------------------------------------------------------------------------
# Config contract: fixed eval sizes and the file paths shared by builders and readers
# ---------------------------------------------------------------------------
def test_eval_sets_are_fixed_at_200_prompts(compose_cfg) -> None:
    kk = compose_cfg("task=kk").task
    assert sum(int(v) for v in kk.val_counts_by_n.values()) == 200
    assert list(kk.train_n_counts) == [3, 4, 5, 6]
    # n=7 is evaluated but never trained on (the OOD bucket)
    assert set(kk.val_counts_by_n) - set(kk.train_n_counts) == {7}
    assert [PerturbationSplit(s) for s in kk.perturbed_splits] == list(PerturbationSplit)
    assert kk.train_seed != kk.val_seed

    math = compose_cfg("task=math").task
    assert sum(int(v) for v in math.val_strata.values()) == 200
    # step0_audit's HF fallback must sample the same strata as the built val set
    assert dict(math.val_strata) == MATH_AUDIT_STRATA


def test_builder_output_paths_match_the_paths_readers_expect(compose_cfg) -> None:
    ws = WorkspacePaths()
    kk = compose_cfg("task=kk").task
    math = compose_cfg("task=math").task
    assert Path(kk.val_file) == ws.kk_val_200_file
    assert Path(kk.full_val_file) == ws.kk_test_full_file
    assert Path(math.val_file) == ws.math_val_200_file
    assert Path(compose_cfg("+exp=smoke_e2e").task.train_file) == ws.smoke_kk_train_file
    for task in (kk, math):
        assert task.template == PromptTemplate.QWEN_MATH
        assert Path(task.train_file) != Path(task.val_file)
