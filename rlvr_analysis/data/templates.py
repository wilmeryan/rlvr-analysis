"""Prompt templates and stop-string specs for Base-model RLVR training and evaluation."""

from __future__ import annotations

from rlvr_analysis.config import (
    ENDOFTEXT_TOKEN,
    IM_END_TOKEN,
    IM_START_TOKEN,
    PromptTemplate,
    TaskName,
)

VALID_TEMPLATES: tuple[PromptTemplate, ...] = tuple(PromptTemplate)

MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

KK_INSTRUCTION = (
    "Solve the logic puzzle carefully. Reason step by step, and conclude by stating "
    "the exact role of every person mentioned in the puzzle "
    "(for example: Final Answer: Alice is a knight. Bob is a knave.)."
)

# Disjoint n=2 format example (names Zoe, Bram are absent from K-and-K and NAME_POOL)
KK_ONE_SHOT_N2 = (
    "Example:\n"
    "A very special island is inhabited only by knights and knaves. "
    "Knights always tell the truth, and knaves always lie. "
    "You meet 2 inhabitants: Zoe, and Bram. "
    'Zoe remarked, "Bram is a knave". '
    'Bram stated, "Zoe and Bram are both knights or both knaves". '
    "So who is a knight and who is a knave?\n"
    "Solution:\n"
    "Suppose Bram is a knight. Then his statement is true, so Zoe and Bram have the same role, "
    "meaning Zoe is also a knight. But Zoe said Bram is a knave, which would be false—a contradiction. "
    "Therefore Bram is a knave. Since Bram lies, Zoe and Bram have different roles, so Zoe is a knight. "
    "Zoe's statement that Bram is a knave is true, which is consistent.\n"
    "Final Answer: Zoe is a knight. Bram is a knave.\n\n"
    "Now solve the following puzzle:\n"
)


def render_prompt(
    question: str,
    task: TaskName | str,
    template: PromptTemplate | str = PromptTemplate.QWEN_MATH,
    use_one_shot_n2: bool = False,
) -> str:
    """Render an exact raw prompt string for vLLM evaluation (`df["prompt_text"]`)."""
    t_name = TaskName(task)
    tpl = PromptTemplate(template)

    body = question.strip()
    if t_name is TaskName.KK and use_one_shot_n2:
        body = f"{KK_ONE_SHOT_N2}{body}"

    instruction = MATH_INSTRUCTION if t_name is TaskName.MATH else KK_INSTRUCTION

    if tpl is PromptTemplate.NO_TEMPLATE:
        return f"{instruction}\n\nQuestion: {body}\nAnswer:"

    if tpl is PromptTemplate.QWEN_MATH:
        return (
            f"{IM_START_TOKEN}system\n{instruction}{IM_END_TOKEN}\n"
            f"{IM_START_TOKEN}user\n{body}{IM_END_TOKEN}\n"
            f"{IM_START_TOKEN}assistant\n"
        )

    # PromptTemplate.R1_THINK
    if t_name is TaskName.MATH:
        r1_sys = (
            "A conversation between User and Assistant. The User asks a question, "
            "and the Assistant solves it. The Assistant first thinks about the reasoning "
            "process in the mind inside <think>...</think> tags and then provides the "
            "final answer inside <answer>...</answer> tags with the final value in \\boxed{}."
        )
    else:
        r1_sys = (
            "A conversation between User and Assistant. The User asks a logic puzzle, "
            "and the Assistant solves it. The Assistant first reasons inside <think>...</think> tags "
            "and then states the exact role of every person inside <answer>...</answer> tags "
            "(for example: Alice is a knight. Bob is a knave.)."
        )
    return f"{r1_sys}\nUser: {body}\nAssistant: <think>"


def build_prompt_messages(
    question: str,
    task: TaskName | str,
    template: PromptTemplate | str = PromptTemplate.QWEN_MATH,
    use_one_shot_n2: bool = False,
) -> list[dict[str, str]]:
    """Build structured chat messages for `verl` `RLHFDataset` (`df["prompt"]`)."""
    t_name = TaskName(task)
    tpl = PromptTemplate(template)

    if tpl is PromptTemplate.QWEN_MATH:
        body = question.strip()
        if t_name is TaskName.KK and use_one_shot_n2:
            body = f"{KK_ONE_SHOT_N2}{body}"
        instruction = MATH_INSTRUCTION if t_name is TaskName.MATH else KK_INSTRUCTION
        return [
            {"role": "system", "content": instruction},
            {"role": "user", "content": body},
        ]

    return [
        {
            "role": "user",
            "content": render_prompt(
                question,
                task=t_name,
                template=tpl,
                use_one_shot_n2=use_one_shot_n2,
            ),
        }
    ]


def stop_strings_for_template(template: PromptTemplate | str) -> tuple[list[str], bool]:
    """Return `(stop_strings, include_stop_str_in_output)` for Base-model vLLM generation."""
    tpl = PromptTemplate(template)
    if tpl is PromptTemplate.QWEN_MATH:
        return [IM_END_TOKEN, ENDOFTEXT_TOKEN, IM_START_TOKEN], False
    if tpl is PromptTemplate.R1_THINK:
        return ["</answer>", IM_END_TOKEN, ENDOFTEXT_TOKEN], True
    return [ENDOFTEXT_TOKEN, IM_END_TOKEN, "\nQuestion:"], False
