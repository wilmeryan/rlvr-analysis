"""Prompt templates for Step-0 template audit and locked training/eval builds.

Supports:
- `no_template`: Plain Question/Answer completion (minimal prior disruption on Base models).
- `qwen_math`: Standard Qwen chat-style math/logic prompt.
- `r1_think`: DeepSeek-R1-Zero <think>...</think><answer>...</answer> prompt.
"""

from __future__ import annotations

VALID_TEMPLATES = ("no_template", "qwen_math", "r1_think")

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


def _validate_task_and_template(task: str, template: str) -> None:
    if template not in VALID_TEMPLATES:
        raise ValueError(f"Unknown template '{template}'. Expected one of {VALID_TEMPLATES}.")
    if task not in ("math", "kk"):
        raise ValueError(f"Unknown task '{task}'. Expected 'math' or 'kk'.")


def render_prompt(
    question: str,
    task: str,
    template: str = "qwen_math",
    use_one_shot_n2: bool = False,
) -> str:
    """Render an exact raw prompt string for vLLM evaluation (`df["prompt_text"]`)."""
    _validate_task_and_template(task, template)

    body = question.strip()
    if task == "kk" and use_one_shot_n2:
        body = f"{KK_ONE_SHOT_N2}{body}"

    instruction = MATH_INSTRUCTION if task == "math" else KK_INSTRUCTION

    if template == "no_template":
        return f"{instruction}\n\nQuestion: {body}\nAnswer:"

    if template == "qwen_math":
        return (
            f"<|im_start|>system\n{instruction}<|im_end|>\n"
            f"<|im_start|>user\n{body}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    # r1_think
    if task == "math":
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
    task: str,
    template: str = "qwen_math",
    use_one_shot_n2: bool = False,
) -> list[dict[str, str]]:
    """Build structured chat messages for `verl` `RLHFDataset` (`df["prompt"]`).

    - For `qwen_math`, returns structured `system` + `user` messages so Qwen3's native
      `apply_chat_template(..., add_generation_prompt=True)` renders the exact same token
      sequence as `render_prompt(..., template="qwen_math")` without double ChatML wrapping.
    - For `no_template` and `r1_think`, returns a single message containing `render_prompt(...)`,
      paired with `prepare_verl_model_dir`'s passthrough `chat_template`.
    """
    _validate_task_and_template(task, template)

    if template == "qwen_math":
        body = question.strip()
        if task == "kk" and use_one_shot_n2:
            body = f"{KK_ONE_SHOT_N2}{body}"
        instruction = MATH_INSTRUCTION if task == "math" else KK_INSTRUCTION
        return [
            {"role": "system", "content": instruction},
            {"role": "user", "content": body},
        ]

    return [
        {
            "role": "user",
            "content": render_prompt(
                question,
                task=task,
                template=template,
                use_one_shot_n2=use_one_shot_n2,
            ),
        }
    ]


def stop_strings_for_template(template: str) -> tuple[list[str], bool]:
    """Return `(stop_strings, include_stop_str_in_output)` for Base-model vLLM generation."""
    if template not in VALID_TEMPLATES:
        raise ValueError(f"Unknown template '{template}'. Expected one of {VALID_TEMPLATES}.")
    if template == "qwen_math":
        return ["<|im_end|>", "<|endoftext|>", "<|im_start|>"], False
    if template == "r1_think":
        return ["</answer>", "<|im_end|>", "<|endoftext|>"], True
    return ["<|endoftext|>", "<|im_end|>", "\nQuestion:"], False
