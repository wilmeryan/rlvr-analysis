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
    "A very special island is inhabited only by knights and knaves. "
    "Knights always tell the truth, and knaves always lie. "
    "Reason step by step, and give your final answer by stating for every person "
    "whether they are a knight or a knave (e.g., `Alice is a knight. Bob is a knave.`)."
)

# Disjoint n=2 format example (names Zoe, Liam are excluded from the n=3..7 generator pool)
KK_ONE_SHOT_N2 = (
    "Example:\n"
    "You meet 2 inhabitants: Zoe and Liam.\n"
    '- Zoe said: "Liam is a knave."\n'
    '- Liam said: "Zoe and Liam are of the same type."\n'
    "Solution:\n"
    "If Liam were a knight, his statement would be true, so Zoe would also be a knight. "
    "Then Zoe's statement that Liam is a knave would be false, contradiction. "
    "Therefore Liam is a knave. Then Zoe's statement is true, so Zoe is a knight. "
    "Check Liam: Zoe (knight) and Liam (knave) are not the same type, so Liam's statement is false, consistent.\n"
    "Final Answer: Zoe is a knight. Liam is a knave.\n\n"
    "Now solve the following puzzle:\n"
)


def render_prompt(
    question: str,
    task: str,
    template: str = "qwen_math",
    use_one_shot_n2: bool = False,
) -> list[dict[str, str]] | str:
    """Render a raw prompt string for Base model generation / verl parquet.

    Returns a plain prompt string (for Base models without baked-in chat RL, we feed
    raw token prompts consistently across vLLM and verl).
    """
    if template not in VALID_TEMPLATES:
        raise ValueError(f"Unknown template '{template}'. Expected one of {VALID_TEMPLATES}.")
    if task not in ("math", "kk"):
        raise ValueError(f"Unknown task '{task}'. Expected 'math' or 'kk'.")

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
            "A conversation between User and Assistant. The User asks a Knights and Knaves "
            "logic puzzle, and the Assistant solves it. Knights always tell the truth and "
            "knaves always lie. The Assistant first reasons inside <think>...</think> tags "
            "and then states every person's identity inside <answer>...</answer> tags "
            "(e.g., Alice is a knight. Bob is a knave.)."
        )
    return f"{r1_sys}\nUser: {body}\nAssistant: <think>"
