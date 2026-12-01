"""Prompt templates and stop policies for Base-model RLVR training and evaluation."""

from __future__ import annotations

from rlvr_analysis.constants import (
    ANSWER_CLOSE_TAG,
    BOXED_PREFIX,
    ENDOFTEXT_TOKEN,
    IM_END_TOKEN,
    IM_START_TOKEN,
    NO_TEMPLATE_QUESTION_STOP,
    THINK_OPEN_TAG,
    ChatRole,
    PromptTemplate,
    TaskName,
)
from rlvr_analysis.schemas import ChatMessage, StopPolicy

VALID_TEMPLATES: tuple[PromptTemplate, ...] = tuple(PromptTemplate)

MATH_INSTRUCTION = f"Please reason step by step, and put your final answer within {BOXED_PREFIX}}}."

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


R1_MATH_SYSTEM = (
    "A conversation between User and Assistant. The User asks a question, "
    "and the Assistant solves it. The Assistant first thinks about the reasoning "
    "process in the mind inside <think>...</think> tags and then provides the "
    f"final answer inside <answer>...</answer> tags with the final value in {BOXED_PREFIX}}}."
)

R1_KK_SYSTEM = (
    "A conversation between User and Assistant. The User asks a logic puzzle, "
    "and the Assistant solves it. The Assistant first reasons inside <think>...</think> tags "
    "and then states the exact role of every person inside <answer>...</answer> tags "
    "(for example: Alice is a knight. Bob is a knave.)."
)


def chatml_turn(role: ChatRole, content: str) -> str:
    """Render one closed ChatML turn (`<|im_start|>role\\ncontent<|im_end|>\\n`)."""
    return f"{IM_START_TOKEN}{role}\n{content}{IM_END_TOKEN}\n"


def render_chatml_prompt(system: str, user: str) -> str:
    """Render a system + user ChatML prompt ending in an open assistant turn."""
    return (
        chatml_turn(ChatRole.SYSTEM, system)
        + chatml_turn(ChatRole.USER, user)
        + f"{IM_START_TOKEN}{ChatRole.ASSISTANT}\n"
    )


def _instruction_for(task: TaskName) -> str:
    return MATH_INSTRUCTION if task is TaskName.MATH else KK_INSTRUCTION


def _question_body(question: str, task: TaskName, use_one_shot_n2: bool) -> str:
    body = question.strip()
    if task is TaskName.KK and use_one_shot_n2:
        body = f"{KK_ONE_SHOT_N2}{body}"
    return body


def render_prompt(
    question: str,
    task: TaskName | str,
    template: PromptTemplate | str = PromptTemplate.QWEN_MATH,
    use_one_shot_n2: bool = False,
) -> str:
    """Render an exact raw prompt string for vLLM evaluation (`df["prompt_text"]`)."""
    t_name = TaskName(task)
    tpl = PromptTemplate(template)
    body = _question_body(question, t_name, use_one_shot_n2)
    instruction = _instruction_for(t_name)

    if tpl is PromptTemplate.NO_TEMPLATE:
        return f"{instruction}\n\nQuestion: {body}\nAnswer:"

    if tpl is PromptTemplate.QWEN_MATH:
        return render_chatml_prompt(system=instruction, user=body)

    # PromptTemplate.R1_THINK
    r1_sys = R1_MATH_SYSTEM if t_name is TaskName.MATH else R1_KK_SYSTEM
    return f"{r1_sys}\nUser: {body}\nAssistant: {THINK_OPEN_TAG}"


def build_prompt_messages(
    question: str,
    task: TaskName | str,
    template: PromptTemplate | str = PromptTemplate.QWEN_MATH,
    use_one_shot_n2: bool = False,
) -> list[ChatMessage]:
    """Build structured chat messages for `verl` `RLHFDataset` (`df["prompt"]`)."""
    t_name = TaskName(task)
    tpl = PromptTemplate(template)

    if tpl is PromptTemplate.QWEN_MATH:
        return [
            ChatMessage(role=ChatRole.SYSTEM, content=_instruction_for(t_name)),
            ChatMessage(
                role=ChatRole.USER, content=_question_body(question, t_name, use_one_shot_n2)
            ),
        ]

    return [
        ChatMessage(
            role=ChatRole.USER,
            content=render_prompt(
                question,
                task=t_name,
                template=tpl,
                use_one_shot_n2=use_one_shot_n2,
            ),
        )
    ]


# Single source of truth for generation termination across training (`prepare_verl_model_dir`)
# and offline vLLM eval (`rlvr_analysis.eval.sampling`).
# - `qwen_math` has exact train/eval parity: both stop on the same 3 EOS token IDs and no text stops.
# - `r1_think` and `no_template` add literal text stops in offline vLLM eval (`</answer>` and
#   `\nQuestion:`), whereas `verl` training stops on `stop_tokens` (EOS token IDs) only.
_STOP_POLICIES: dict[PromptTemplate, StopPolicy] = {
    PromptTemplate.QWEN_MATH: StopPolicy(
        stop_tokens=(ENDOFTEXT_TOKEN, IM_END_TOKEN, IM_START_TOKEN),
    ),
    PromptTemplate.R1_THINK: StopPolicy(
        stop_tokens=(ENDOFTEXT_TOKEN, IM_END_TOKEN),
        text_stops=(ANSWER_CLOSE_TAG,),
        include_text_stop_in_output=True,
    ),
    PromptTemplate.NO_TEMPLATE: StopPolicy(
        stop_tokens=(ENDOFTEXT_TOKEN, IM_END_TOKEN),
        text_stops=(NO_TEMPLATE_QUESTION_STOP,),
    ),
}


def stop_policy_for_template(template: PromptTemplate | str) -> StopPolicy:
    """Return the separated special-token / text-stop policy for `template`."""
    return _STOP_POLICIES[PromptTemplate(template)]
