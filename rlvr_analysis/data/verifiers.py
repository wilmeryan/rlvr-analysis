"""Rule-based pure binary (0/1) outcome verifiers for MATH and Knights & Knaves.

Exposes `compute_score(data_source, solution_str, ground_truth, extra_info)` matching
`verl`'s custom_reward_function interface. No format bonus is ever added to reward;
`parse_ok` is logged separately as a diagnostic metric.
"""

from __future__ import annotations

import json
import re
from typing import Any

from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify


def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last \\boxed{...} block, handling nested braces."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def _extract_answer_region(text: str) -> str:
    """Prefer content inside the last <answer>...</answer> tag if present."""
    matches = re.findall(r"<answer>(.*?)</answer>", text, flags=re.IGNORECASE | re.DOTALL)
    if matches:
        return matches[-1].strip()
    return text


def verify_math(solution_str: str, ground_truth: str) -> dict[str, Any]:
    """Verify a MATH completion with HuggingFace `math-verify` symbolic equivalence."""
    region = _extract_answer_region(solution_str)
    boxed = extract_last_boxed(region)
    if boxed is None and region != solution_str:
        boxed = extract_last_boxed(solution_str)

    parse_ok = boxed is not None and len(boxed) > 0
    if not parse_ok:
        return {"score": 0.0, "parse_ok": False, "extracted": None}

    try:
        gold_str = str(ground_truth).strip()
        if not gold_str.startswith("$") and "\\boxed" not in gold_str:
            gold_wrapped = f"${gold_str}$"
        else:
            gold_wrapped = gold_str
        pred_wrapped = f"${boxed}$"

        configs = [LatexExtractionConfig(), ExprExtractionConfig()]
        gold_parsed = parse(gold_wrapped, extraction_config=configs)
        pred_parsed = parse(pred_wrapped, extraction_config=configs)
        is_correct = bool(verify(gold_parsed, pred_parsed))
    except Exception:
        is_correct = boxed.strip() == str(ground_truth).strip()

    return {"score": 1.0 if is_correct else 0.0, "parse_ok": True, "extracted": boxed}


_KNOWN_ROLE_PAIRS: tuple[tuple[str, str], ...] = (
    ("knight", "knave"),
    ("vexon", "lorg"),
)


def _infer_valid_roles(gt_norm: dict[str, str]) -> tuple[str, ...]:
    roles = {v for v in gt_norm.values() if v}
    for r_true, r_false in _KNOWN_ROLE_PAIRS:
        if r_true in roles or r_false in roles:
            roles.add(r_true)
            roles.add(r_false)
    if not roles:
        roles = {"knight", "knave"}
    return tuple(sorted(roles, key=len, reverse=True))


def _parse_kk_assignments(
    text: str,
    names: list[str],
    valid_roles: tuple[str, ...] = ("knight", "knave"),
) -> dict[str, str]:
    """Extract the last explicit role assignment for each character name."""
    role_alt = "|".join(re.escape(r) for r in valid_roles)
    extracted: dict[str, str] = {}
    for name in names:
        escaped = re.escape(name)
        # Matches patterns like:
        # "Alice is a knight", "Alice: knave", "Alice - vexon", "**Alice** is a **lorg**"
        pattern = re.compile(
            rf"(?:\*\*|\b){escaped}(?:\*\*|\b)\s*"
            rf"(?:is\s+(?:a\s+|an\s+)?|must\s+be\s+(?:a\s+|an\s+)?|[:=\-–—]\s*(?:a\s+|an\s+)?)"
            rf"(?:\*\*)?({role_alt})(?:\*\*)?\b",
            flags=re.IGNORECASE,
        )
        matches = list(pattern.finditer(text))
        if matches:
            extracted[name] = matches[-1].group(1).lower()
    return extracted


def verify_kk(solution_str: str, ground_truth: str | dict[str, str]) -> dict[str, Any]:
    """Verify a Knights & Knaves (or isomorphic K&K-Iso) completion against the unique SAT truth table.

    Reward is 1.0 iff EVERY character in `ground_truth` is parsed and matches exactly.
    """
    if isinstance(ground_truth, str):
        gt_map: dict[str, str] = json.loads(ground_truth)
    else:
        gt_map = dict(ground_truth)

    gt_norm = {k: v.strip().lower() for k, v in gt_map.items()}
    names = list(gt_norm.keys())
    valid_roles = _infer_valid_roles(gt_norm)

    # Search priority: <answer>...</answer> -> last \boxed{...} -> tail after "Final Answer" -> full text
    region = _extract_answer_region(solution_str)
    boxed = extract_last_boxed(region)
    candidates: list[str] = []
    if region != solution_str:
        candidates.append(region)
    if boxed:
        candidates.append(boxed)

    final_ans_match = list(
        re.finditer(r"(?:final\s+answer|conclusion|therefore)\s*[:\-]", region, flags=re.IGNORECASE)
    )
    if final_ans_match:
        candidates.append(region[final_ans_match[-1].start() :])
    candidates.append(region)

    parsed: dict[str, str] = {}
    for cand in candidates:
        cand_parsed = _parse_kk_assignments(cand, names, valid_roles=valid_roles)
        if len(cand_parsed) == len(names):
            parsed = cand_parsed
            break
        if len(cand_parsed) > len(parsed):
            parsed = cand_parsed

    parse_ok = len(parsed) == len(names)
    is_correct = parse_ok and all(parsed[name] == gt_norm[name] for name in names)
    return {"score": 1.0 if is_correct else 0.0, "parse_ok": parse_ok, "extracted": parsed}


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
) -> dict[str, float]:
    """verl-compatible custom_reward_function returning pure binary 0/1 score + parse_ok."""
    source = data_source.lower()
    if "math" in source:
        res = verify_math(solution_str, str(ground_truth))
    elif "kk" in source or "knights" in source:
        res = verify_kk(solution_str, ground_truth)
    else:
        raise ValueError(f"Unsupported data_source '{data_source}'. Expected 'math' or 'kk'.")

    return {
        "score": float(res["score"]),
        "parse_ok": 1.0 if res["parse_ok"] else 0.0,
    }
