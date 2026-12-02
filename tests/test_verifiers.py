"""The verifier *is* the reward: it must be strictly binary, never reward formatting, and be
robust to the answer formats Base models actually produce."""

from __future__ import annotations

import json

import pytest

from rlvr_analysis.data.verifiers import (
    KNOWN_KK_ROLE_PAIRS,
    compute_score,
    extract_last_boxed,
    verify_completion,
    verify_kk,
    verify_math,
)
from rlvr_analysis.eval.step0_audit import pass_at_k

KK_GT = {"Alice": "knight", "Bob": "knave"}


# ---------------------------------------------------------------------------
# Knights & Knaves
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "completion",
    [
        "Final Answer: Alice is a knight. Bob is a knave.",
        "ALICE IS A KNIGHT. BOB IS A KNAVE.",
        "**Alice**: knight\n**Bob**: knave",
        "- Alice: **knight**\n- Bob: **knave**",
        "Alice -> knight, Bob → knave",
        "Alice = knight, Bob = knave",
        "Alice - knight\nBob - knave",
        "Alice must be a knight and Bob must be a knave.",
        "Alice is the knight; Bob is the knave",
        "\\boxed{Alice is a knight, Bob is a knave}",
        "<think>Bob is a knight?</think><answer>Alice is a knight. Bob is a knave.</answer>",
        "Alice is not a knave. Alice is a knight. Bob is a knave.",
    ],
)
def test_kk_accepts_common_answer_formats(completion: str) -> None:
    result = verify_kk(completion, KK_GT)
    assert result.score == 1.0
    assert result.parse_ok is True
    assert result.extracted == KK_GT


@pytest.mark.parametrize(
    ("completion", "parse_ok"),
    [
        ("Alice is a knight. Bob is a knight.", True),  # fully parsed, one role wrong
        ("Alice is a knave. Bob is a knight.", True),  # fully parsed, all roles wrong
        ("Alice is a knight.", False),  # incomplete assignment never earns reward
        ("Alice and Bob are knights.", False),
        ("Bobby is a knave. Alice is a knight.", False),  # `Bobby` must not match `Bob`
        ("I think the answer is obvious.", False),
        ("", False),
    ],
)
def test_kk_wrong_or_incomplete_answers_score_zero(completion: str, parse_ok: bool) -> None:
    result = verify_kk(completion, KK_GT)
    assert result.score == 0.0
    assert result.parse_ok is parse_ok


def test_kk_incomplete_answer_tag_never_falls_back_to_think() -> None:
    """When `<answer>` is present, `<think>` hypotheses must never supply missing or overridden roles."""
    negated_in_answer = (
        "<think>Suppose Alice is a knight and Bob is a knave.</think>"
        "<answer>Alice is a knight. Bob is not a knave</answer>"
    )
    res1 = verify_kk(negated_in_answer, KK_GT)
    assert res1.score == 0.0
    assert res1.parse_ok is False

    contradicted_partial = (
        "<think>Alice is a knight. Bob is a knave.</think><answer>Alice is a knave.</answer>"
    )
    res2 = verify_kk(contradicted_partial, KK_GT)
    assert res2.score == 0.0
    assert res2.parse_ok is False

    # A complete <answer> still wins over earlier wrong hypotheses in <think>
    complete = (
        "<think>Suppose Alice is a knave and Bob is a knight.</think>"
        "<answer>Alice is a knight. Bob is a knave.</answer>"
    )
    res3 = verify_kk(complete, KK_GT)
    assert res3.score == 1.0
    assert res3.parse_ok is True


def test_kk_final_stated_assignment_wins_over_earlier_hypotheses() -> None:
    reasoning = "Suppose Alice is a knave and Bob is a knight. Contradiction. "
    assert (
        verify_kk(reasoning + "Final Answer: Alice is a knight. Bob is a knave.", KK_GT).score
        == 1.0
    )
    wrong_last = "Alice is a knight. Bob is a knave. Actually: Alice is a knave. Bob is a knight."
    assert verify_kk(wrong_last, KK_GT).score == 0.0


def test_kk_ground_truth_accepts_json_string_or_dict() -> None:
    completion = "Alice is a knight. Bob is a knave."
    assert verify_kk(completion, json.dumps(KK_GT)) == verify_kk(completion, KK_GT)
    upper_gt = {"Alice": "Knight", "Bob": " KNAVE "}
    assert verify_kk(completion, upper_gt).score == 1.0


@pytest.mark.parametrize(("role_true", "role_false"), KNOWN_KK_ROLE_PAIRS)
def test_kk_perturbed_role_vocabularies(role_true: str, role_false: str) -> None:
    """Official perturbed splits rename the roles; the opposite role must still parse (as wrong)."""
    gt = {"Alice": role_true, "Bob": role_true}  # the opposite role never appears in the gold
    assert verify_kk(f"Alice is a {role_true}. Bob: {role_true}", gt).score == 1.0
    wrong = verify_kk(f"Alice is a {role_true}. Bob is a {role_false}.", gt)
    assert wrong.parse_ok is True
    assert wrong.score == 0.0


def test_kk_text_after_end_of_turn_is_ignored() -> None:
    """Base models hallucinate follow-up turns; those must not overwrite (or supply) the answer."""
    for marker in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        rescued = f"Alice is a knave. Bob is a knight.{marker}Alice is a knight. Bob is a knave."
        assert verify_kk(rescued, KK_GT).score == 0.0
        spoiled = f"Alice is a knight. Bob is a knave.{marker}Alice is a knave. Bob is a knight."
        assert verify_kk(spoiled, KK_GT).score == 1.0


# ---------------------------------------------------------------------------
# MATH
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("completion", "gold"),
    [
        (r"So \boxed{7}.", "7"),
        (r"\boxed{7}", "$7$"),
        (r"\boxed{0.5}", r"\frac{1}{2}"),
        (r"\boxed{\frac{1}{\sqrt{2}}}", r"\frac{1}{\sqrt{2}}"),
        (r"\boxed{2\sqrt{3}}", r"\sqrt{12}"),
        (r"\boxed{(1,2)}", "(1,2)"),
        (r"\boxed{\text{east}}", r"\text{east}"),
        (r"First \boxed{3}, corrected: \boxed{4}", "4"),
        (r"<think>\boxed{1}</think><answer>\boxed{2}</answer>", "2"),
        (r"<think>hmm</think><answer>The value is \boxed{2}", "2"),  # unclosed answer tag
    ],
)
def test_math_accepts_equivalent_boxed_answers(completion: str, gold: str) -> None:
    result = verify_math(completion, gold)
    assert result.score == 1.0
    assert result.parse_ok is True


@pytest.mark.parametrize(
    ("completion", "gold", "parse_ok"),
    [
        (r"\boxed{41}", "42", True),
        (r"First \boxed{4}, corrected: \boxed{3}", "4", True),  # only the last box counts
        ("The answer is 42.", "42", False),  # right value, but unboxed -> no reward
        (r"\boxed{\frac{1}{2}", r"\frac{1}{2}", False),  # unbalanced braces
        (r"\boxed{}", "1", False),
        ("", "1", False),
    ],
)
def test_math_wrong_or_unparseable_answers_score_zero(
    completion: str, gold: str, parse_ok: bool
) -> None:
    result = verify_math(completion, gold)
    assert result.score == 0.0
    assert result.parse_ok is parse_ok


def test_math_unboxed_answer_tag_never_falls_back_to_think() -> None:
    """When `<answer>` is present without `\\boxed{}`, never grade a rejected box inside `<think>`."""
    rejected = r"<think>Wait, is it \boxed{7}? No, redo: 8.</think><answer>8</answer>"
    res = verify_math(rejected, "7")
    assert res.score == 0.0
    assert res.parse_ok is False


def test_math_text_after_end_of_turn_is_ignored() -> None:
    for marker in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        assert verify_math(rf"\boxed{{10}}{marker}user\nmore\n\boxed{{11}}", "10").score == 1.0
        assert verify_math(rf"\boxed{{11}}{marker}\boxed{{10}}", "10").score == 0.0
        assert verify_math(rf"no box{marker}\boxed{{10}}", "10").parse_ok is False


def test_math_verifier_works_in_non_main_thread() -> None:
    """verl runs custom reward functions in worker threads where signal.alarm() fails."""
    import threading

    cases = [
        (r"\boxed{\frac{\cos x}{\sin x}}", r"\cot x", 1.0),
        (r"\boxed{\frac{6}{5}}", r"\frac65", 1.0),
        (r"\boxed{58500}", "58,500", 1.0),
        (r"\boxed{0.5}", r"\frac{1}{2}", 1.0),
        (r"\boxed{0.6}", r"\frac{1}{2}", 0.0),
    ]
    results: list[tuple[float, float]] = []

    def _worker() -> None:
        for completion, gold, expected in cases:
            out = compute_score("math", completion, gold)
            results.append((out["score"], expected))

    thread = threading.Thread(target=_worker)
    thread.start()
    thread.join()
    assert len(results) == len(cases)
    for got, expected in results:
        assert got == expected


def test_extract_last_boxed() -> None:
    assert extract_last_boxed(r"\boxed{a} and \boxed{b{c}d}") == "b{c}d"
    assert extract_last_boxed(r"\boxed{ spaced }") == "spaced"
    assert extract_last_boxed(r"\boxed{unclosed") is None
    assert extract_last_boxed("nothing") is None


# ---------------------------------------------------------------------------
# verl reward interface: pure binary outcome, no format bonus
# ---------------------------------------------------------------------------
ALL_COMPLETIONS = [
    ("math", r"\boxed{7}", "7"),
    ("math", r"\boxed{8}", "7"),
    ("math", "seven", "7"),
    ("math", "", "7"),
    ("kk", "Alice is a knight. Bob is a knave.", json.dumps(KK_GT)),
    ("kk", "Alice is a knight. Bob is a knight.", json.dumps(KK_GT)),
    ("kk", "Alice is a knight.", json.dumps(KK_GT)),
    ("kk", "", json.dumps(KK_GT)),
]


@pytest.mark.parametrize(("source", "completion", "gold"), ALL_COMPLETIONS)
def test_compute_score_is_strictly_binary_with_only_the_verl_keys(
    source: str, completion: str, gold: str
) -> None:
    out = compute_score(source, completion, gold, extra_info={"anything": 1})
    assert set(out) == {"score", "parse_ok"}
    assert all(type(v) is float for v in out.values())
    assert out["score"] in (0.0, 1.0)
    assert out["parse_ok"] in (0.0, 1.0)
    # A correct answer is always parseable; parseability alone never earns reward
    assert out["score"] <= out["parse_ok"]
    typed = verify_completion(source, completion, gold)
    assert (typed.score, float(typed.parse_ok)) == (out["score"], out["parse_ok"])
    assert typed.passed is (out["score"] == 1.0)


def test_well_formatted_wrong_answer_earns_exactly_zero() -> None:
    assert compute_score("math", r"\boxed{8}", "7") == {"score": 0.0, "parse_ok": 1.0}
    assert compute_score("kk", "Alice is a knave. Bob is a knave.", KK_GT) == {
        "score": 0.0,
        "parse_ok": 1.0,
    }


def test_compute_score_dispatches_on_data_source() -> None:
    kk_answer = "Alice is a knight. Bob is a knave."
    for source in ("kk", "KK", "K-and-K/knights-and-knaves"):
        assert compute_score(source, kk_answer, KK_GT)["score"] == 1.0
    for source in ("math", "MATH", "hendrycks_math"):
        assert compute_score(source, r"\boxed{7}", 7)["score"] == 1.0
    with pytest.raises(ValueError, match="Unsupported data_source 'gsm8k'"):
        compute_score("gsm8k", r"\boxed{7}", "7")


# ---------------------------------------------------------------------------
# pass@k estimator
# ---------------------------------------------------------------------------
def test_pass_at_k_matches_closed_forms() -> None:
    for n, c in ((8, 0), (8, 3), (16, 16), (64, 1)):
        assert pass_at_k(n, c, 1) == pytest.approx(c / n)  # pass@1 is plain accuracy
        assert pass_at_k(n, c, n) == (1.0 if c > 0 else 0.0)
    assert pass_at_k(4, 1, 2) == pytest.approx(0.5)  # 1 - C(3,2)/C(4,2)
    assert pass_at_k(4, 2, 2) == pytest.approx(1 - 1 / 6)
    assert pass_at_k(8, 0, 8) == 0.0
    curve = [pass_at_k(64, 3, k) for k in (1, 2, 4, 8, 16, 32, 64)]
    assert curve == sorted(curve)
    assert all(0.0 <= p <= 1.0 for p in curve)
