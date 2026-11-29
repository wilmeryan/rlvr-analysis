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


_POST_TURN_MARKERS: tuple[str, ...] = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")


def _strip_post_turn_tokens(text: str) -> str:
    """Truncate at the first special turn/EOS marker so post-turn Base hallucinations are ignored."""
    cut = len(text)
    for marker in _POST_TURN_MARKERS:
        idx = text.find(marker)
        if idx != -1 and idx < cut:
            cut = idx
    return text[:cut]


def _extract_answer_region(text: str) -> str:
    """Prefer content inside the last <answer>...</answer> tag (or trailing unclosed <answer>)."""
    matches = re.findall(r"<answer>(.*?)</answer>", text, flags=re.IGNORECASE | re.DOTALL)
    if matches:
        return matches[-1].strip()
    open_matches = list(re.finditer(r"<answer>", text, flags=re.IGNORECASE))
    if open_matches:
        tail = text[open_matches[-1].end() :].strip()
        if tail:
            return tail
    return text


def verify_math(solution_str: str, ground_truth: str) -> dict[str, Any]:
    """Verify a MATH completion with HuggingFace `math-verify` symbolic equivalence."""
    clean_str = _strip_post_turn_tokens(solution_str)
    region = _extract_answer_region(clean_str)
    boxed = extract_last_boxed(region)
    if boxed is None and region != clean_str:
        boxed = extract_last_boxed(clean_str)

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


# Official K-and-K/knights-and-knaves + K-and-K/perturbed-knights-and-knaves (Xie et al.) role pairs
_KNOWN_ROLE_PAIRS: tuple[tuple[str, str], ...] = (
    ("knight", "knave"),
    ("altruist", "egoist"),
    ("angel", "devil"),
    ("hero", "villain"),
    ("pioneer", "laggard"),
    ("sage", "fool"),
    ("saint", "sinner"),
)


def _infer_valid_roles(
    gt_norm: dict[str, str],
    explicit_roles: list[str] | None = None,
) -> tuple[str, ...]:
    roles = {v for v in gt_norm.values() if v}
    if explicit_roles:
        roles.update(r.strip().lower() for r in explicit_roles if r.strip())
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
        # "Alice is a knight", "Alice: knave", "**Alice:** hero", "Alice -> an altruist"
        pattern = re.compile(
            rf"\b{escaped}\b(?:\*\*)?\s*"
            rf"(?:is\s+(?:a\s+|an\s+|the\s+)?|must\s+be\s+(?:a\s+|an\s+)?|"
            rf"(?:->|→|[:=\-–—])\s*(?:\*\*)?\s*(?:a\s+|an\s+)?)"
            rf"(?:\*\*)?\s*\b({role_alt})\b",
            flags=re.IGNORECASE,
        )
        matches = list(pattern.finditer(text))
        if matches:
            extracted[name] = matches[-1].group(1).lower()
    return extracted


def verify_kk(solution_str: str, ground_truth: str | dict[str, Any]) -> dict[str, Any]:
    """Verify a Knights & Knaves (or perturbed K&K) completion against the unique SAT truth table.

    Reward is 1.0 iff EVERY character in `ground_truth` is parsed and matches exactly.
    """
    raw_gt: dict[str, Any] = (
        json.loads(ground_truth) if isinstance(ground_truth, str) else dict(ground_truth)
    )
    explicit_roles: list[str] | None = None
    if "assignments" in raw_gt and isinstance(raw_gt["assignments"], dict):
        gt_map: dict[str, str] = dict(raw_gt["assignments"])
        if isinstance(raw_gt.get("roles"), list):
            explicit_roles = [str(r) for r in raw_gt["roles"]]
    else:
        gt_map = {str(k): str(v) for k, v in raw_gt.items()}

    gt_norm = {k: v.strip().lower() for k, v in gt_map.items()}
    names = list(gt_norm.keys())
    valid_roles = _infer_valid_roles(gt_norm, explicit_roles=explicit_roles)

    # Search priority: <answer>...</answer> -> last \boxed{...} -> tail after "Final Answer" -> full text
    clean_str = _strip_post_turn_tokens(solution_str)
    region = _extract_answer_region(clean_str)
    boxed = extract_last_boxed(region)
    candidates: list[str] = []
    if region != clean_str:
        candidates.append(region)
    if boxed:
        candidates.append(boxed)

    final_ans_match = list(
        re.finditer(r"(?:final\s+answer|conclusion|therefore)\s*[:\-]", region, flags=re.IGNORECASE)
    )
    if final_ans_match:
        candidates.append(region[final_ans_match[-1].start() :])
    candidates.append(region)
    if region != clean_str:
        candidates.append(clean_str)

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
