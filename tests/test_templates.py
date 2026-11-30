"""Prompt templates are the scored input: any silent drift invalidates Base-vs-RL comparisons.

These tests pin the exact rendered text, train/eval parity, and the stop strings per template.
"""

from __future__ import annotations

import hashlib
import itertools

import pytest

from rlvr_analysis.constants import PromptTemplate, TaskName
from rlvr_analysis.data import templates
from rlvr_analysis.data.templates import (
    KK_ONE_SHOT_N2,
    build_prompt_messages,
    render_prompt,
    stop_strings_for_template,
)
from rlvr_analysis.data.verifiers import verify_kk
from rlvr_analysis.schemas import ChatMessage

QUESTION = "What is 2+2?"
MATH_SYS = "Please reason step by step, and put your final answer within \\boxed{}."
KK_SYS = (
    "Solve the logic puzzle carefully. Reason step by step, and conclude by stating "
    "the exact role of every person mentioned in the puzzle "
    "(for example: Final Answer: Alice is a knight. Bob is a knave.)."
)
ALL_TASKS = tuple(TaskName)
ALL_TEMPLATES = tuple(PromptTemplate)


def _apply_chatml(messages: list[ChatMessage]) -> str:
    """What Qwen's tokenizer chat template produces with `add_generation_prompt=True`."""
    turns = "".join(f"<|im_start|>{m.role}\n{m.content}<|im_end|>\n" for m in messages)
    return turns + "<|im_start|>assistant\n"


# ---------------------------------------------------------------------------
# Exact rendered text (written out literally, independent of the module's constants)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("task", "system"), [("math", MATH_SYS), ("kk", KK_SYS)])
def test_qwen_math_template_exact_chatml(task: str, system: str) -> None:
    assert render_prompt(QUESTION, task=task, template="qwen_math") == (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{QUESTION}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


@pytest.mark.parametrize(("task", "system"), [("math", MATH_SYS), ("kk", KK_SYS)])
def test_no_template_exact_text(task: str, system: str) -> None:
    assert render_prompt(QUESTION, task=task, template="no_template") == (
        f"{system}\n\nQuestion: {QUESTION}\nAnswer:"
    )


def test_r1_think_template_exact_text() -> None:
    math_prompt = render_prompt(QUESTION, task="math", template="r1_think")
    assert math_prompt == (
        "A conversation between User and Assistant. The User asks a question, "
        "and the Assistant solves it. The Assistant first thinks about the reasoning "
        "process in the mind inside <think>...</think> tags and then provides the "
        "final answer inside <answer>...</answer> tags with the final value in \\boxed{}."
        f"\nUser: {QUESTION}\nAssistant: <think>"
    )
    kk_prompt = render_prompt(QUESTION, task="kk", template="r1_think")
    assert kk_prompt.endswith(f"\nUser: {QUESTION}\nAssistant: <think>")
    assert "states the exact role of every person inside <answer>...</answer> tags" in kk_prompt
    assert "\\boxed" not in kk_prompt


@pytest.mark.parametrize(
    ("name", "digest"),
    [
        ("MATH_INSTRUCTION", "1ac42a4db949361d"),
        ("KK_INSTRUCTION", "a6e672366ba5ef33"),
        ("KK_ONE_SHOT_N2", "359a273364dd4024"),
        ("R1_MATH_SYSTEM", "1afb6a40c8a178a7"),
        ("R1_KK_SYSTEM", "6916d6d59beee75d"),
    ],
)
def test_locked_prompt_text_has_not_drifted(name: str, digest: str) -> None:
    """Changing locked prompt wording must be a deliberate act: update the digest in the same commit."""
    text = getattr(templates, name)
    assert hashlib.sha256(text.encode("utf-8")).hexdigest()[:16] == digest


# ---------------------------------------------------------------------------
# Train (`prompt` messages via verl's tokenizer) vs. eval (`prompt_text` via vLLM) parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("task", "one_shot"), list(itertools.product(ALL_TASKS, (False, True))))
def test_qwen_messages_render_to_exactly_the_eval_prompt(task: TaskName, one_shot: bool) -> None:
    messages = build_prompt_messages(
        QUESTION, task=task, template="qwen_math", use_one_shot_n2=one_shot
    )
    assert [m.role for m in messages] == ["system", "user"]
    assert _apply_chatml(messages) == render_prompt(
        QUESTION, task=task, template="qwen_math", use_one_shot_n2=one_shot
    )
    # Special tokens must only ever come from the tokenizer's template, never the content
    assert all("<|im_" not in m.content for m in messages)


@pytest.mark.parametrize(
    ("task", "template", "one_shot"),
    list(
        itertools.product(
            ALL_TASKS, (PromptTemplate.NO_TEMPLATE, PromptTemplate.R1_THINK), (False, True)
        )
    ),
)
def test_passthrough_templates_use_one_user_message_equal_to_eval_prompt(
    task: TaskName, template: PromptTemplate, one_shot: bool
) -> None:
    """`launch_verl` swaps in the `{{ messages[0]['content'] }}` template for these two."""
    messages = build_prompt_messages(
        QUESTION, task=task, template=template, use_one_shot_n2=one_shot
    )
    assert len(messages) == 1
    assert messages[0].role == "user"
    assert messages[0].content == render_prompt(
        QUESTION, task=task, template=template, use_one_shot_n2=one_shot
    )


# ---------------------------------------------------------------------------
# Question handling & the K&K one-shot example
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("task", "template"), list(itertools.product(ALL_TASKS, ALL_TEMPLATES)))
def test_question_is_stripped_and_embedded_verbatim_once(
    task: TaskName, template: PromptTemplate
) -> None:
    prompt = render_prompt(f"  \n{QUESTION}\n ", task=task, template=template)
    assert prompt == render_prompt(QUESTION, task=task, template=template)
    assert prompt.count(QUESTION) == 1


@pytest.mark.parametrize("template", ALL_TEMPLATES)
def test_one_shot_is_kk_only_and_precedes_the_question(template: PromptTemplate) -> None:
    kk = render_prompt(QUESTION, task="kk", template=template, use_one_shot_n2=True)
    assert f"{KK_ONE_SHOT_N2}{QUESTION}" in kk
    assert kk.count("Example:") == 1
    assert "Example:" not in render_prompt(QUESTION, task="kk", template=template)
    # MATH never receives the K&K example, even if the flag is set
    math = render_prompt(QUESTION, task="math", template=template, use_one_shot_n2=True)
    assert math == render_prompt(QUESTION, task="math", template=template)


def test_one_shot_example_is_logically_correct_and_parseable() -> None:
    """The demonstrated answer must be the puzzle's unique solution, in a format we grade as correct."""
    # Zoe: "Bram is a knave".  Bram: "Zoe and Bram are both knights or both knaves".
    solutions = [
        (zoe, bram)
        for zoe, bram in itertools.product((True, False), repeat=2)
        if ((not bram) == zoe) and ((zoe == bram) == bram)
    ]
    assert solutions == [(True, False)]

    demonstrated = KK_ONE_SHOT_N2.split("Solution:\n", 1)[1]
    result = verify_kk(demonstrated, {"Zoe": "knight", "Bram": "knave"})
    assert result.score == 1.0
    assert result.parse_ok is True


def test_unknown_template_or_task_is_rejected() -> None:
    with pytest.raises(ValueError, match="chatml"):
        render_prompt(QUESTION, task="math", template="chatml")
    with pytest.raises(ValueError, match="gsm8k"):
        render_prompt(QUESTION, task="gsm8k")
    with pytest.raises(ValueError, match="chatml"):
        stop_strings_for_template("chatml")


# ---------------------------------------------------------------------------
# Stop strings
# ---------------------------------------------------------------------------
def test_stop_strings_per_template() -> None:
    assert stop_strings_for_template("qwen_math") == (
        ["<|im_end|>", "<|endoftext|>", "<|im_start|>"],
        False,
    )
    # r1_think keeps `</answer>` in the output so the verifier sees a closed answer region
    assert stop_strings_for_template("r1_think") == (
        ["</answer>", "<|im_end|>", "<|endoftext|>"],
        True,
    )
    assert stop_strings_for_template("no_template") == (
        ["<|endoftext|>", "<|im_end|>", "\nQuestion:"],
        False,
    )


@pytest.mark.parametrize("template", ALL_TEMPLATES)
def test_every_template_stops_on_end_of_turn_tokens(template: PromptTemplate) -> None:
    stops, _ = stop_strings_for_template(template)
    assert {"<|im_end|>", "<|endoftext|>"} <= set(stops)
    assert len(stops) == len(set(stops))
