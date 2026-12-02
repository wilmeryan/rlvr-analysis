"""Rule-based pure binary (0/1) outcome verifiers for MATH and Knights & Knaves.

Exposes `compute_score(data_source, solution_str, ground_truth, extra_info)` matching
`verl`'s custom_reward_function interface. No format bonus is ever added to reward;
`parse_ok` is logged separately as a diagnostic metric.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from typing import Any

from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

from rlvr_analysis.constants import (
    ANSWER_CLOSE_TAG,
    ANSWER_OPEN_TAG,
    BOXED_COMMAND,
    BOXED_PREFIX,
    KK_DATA_SOURCE_ALIAS,
    POST_TURN_MARKERS,
    KKRole,
    TaskName,
)
from rlvr_analysis.schemas import VerifierResult

_ANSWER_CLOSED_RE = re.compile(
    rf"{re.escape(ANSWER_OPEN_TAG)}(.*?){re.escape(ANSWER_CLOSE_TAG)}",
    flags=re.IGNORECASE | re.DOTALL,
)
_ANSWER_OPEN_RE = re.compile(re.escape(ANSWER_OPEN_TAG), flags=re.IGNORECASE)
_FINAL_ANSWER_RE = re.compile(
    r"(?:final\s+answer|conclusion|therefore)\s*[:\-]", flags=re.IGNORECASE
)
_GT_ASSIGNMENTS_KEY = "assignments"
_GT_ROLES_KEY = "roles"

# Official K-and-K/knights-and-knaves + K-and-K/perturbed-knights-and-knaves (Xie et al.) role pairs
KNOWN_KK_ROLE_PAIRS: tuple[tuple[str, str], ...] = (
    (KKRole.KNIGHT.value, KKRole.KNAVE.value),
    ("altruist", "egoist"),
    ("angel", "devil"),
    ("hero", "villain"),
    ("pioneer", "laggard"),
    ("sage", "fool"),
    ("saint", "sinner"),
)


def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last \\boxed{...} block, handling nested braces."""
    idx = text.rfind(BOXED_PREFIX)
    if idx == -1:
        return None
    start = idx + len(BOXED_PREFIX)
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


def _prepare_answer_regions(solution_str: str) -> tuple[str, str]:
    """Strip post-turn Base hallucinations and isolate `<answer>...</answer>` if present."""
    cut = len(solution_str)
    for marker in POST_TURN_MARKERS:
        idx = solution_str.find(marker)
        if idx != -1 and idx < cut:
            cut = idx
    clean_str = solution_str[:cut]

    closed = _ANSWER_CLOSED_RE.findall(clean_str)
    if closed:
        return clean_str, closed[-1].strip()
    opened = list(_ANSWER_OPEN_RE.finditer(clean_str))
    if opened:
        tail = clean_str[opened[-1].end() :].strip()
        if tail:
            return clean_str, tail
    return clean_str, clean_str


_MATH_VERIFY_TIMEOUT_SEC = 5
_MAX_SYMBOLIC_BOXED_CHARS = 1024


def verify_math(solution_str: str, ground_truth: str) -> VerifierResult:
    """Verify a MATH completion with HuggingFace `math-verify` symbolic equivalence."""
    _clean_str, region = _prepare_answer_regions(solution_str)
    boxed = extract_last_boxed(region)

    if not boxed:
        return VerifierResult(score=0.0, parse_ok=False)

    gold_str = str(ground_truth).strip()
    if len(boxed) > _MAX_SYMBOLIC_BOXED_CHARS:
        return VerifierResult(
            score=float(boxed.strip() == gold_str), parse_ok=True, extracted=boxed
        )

    # math-verify uses signal.alarm() when timeouts are enabled, which raises ValueError inside
    # non-main threads (such as verl's Ray asyncio RewardLoopWorker). Disable signal timeouts
    # off the main thread so symbolic equivalence never silently degrades to raw string equality.
    is_main_thread = threading.current_thread() is threading.main_thread()
    timeout_sec: Any = _MATH_VERIFY_TIMEOUT_SEC if is_main_thread else None
    if not is_main_thread:
        logging.getLogger("math_verify").setLevel(logging.ERROR)

    try:
        gold_wrapped = (
            f"${gold_str}$"
            if (not gold_str.startswith("$") and BOXED_COMMAND not in gold_str)
            else gold_str
        )
        configs = [LatexExtractionConfig(), ExprExtractionConfig()]
        is_correct = bool(
            verify(
                parse(gold_wrapped, extraction_config=configs, parsing_timeout=timeout_sec),
                parse(f"${boxed}$", extraction_config=configs, parsing_timeout=timeout_sec),
                timeout_seconds=timeout_sec,
            )
        )
    except Exception:
        is_correct = boxed.strip() == gold_str

    return VerifierResult(score=float(is_correct), parse_ok=True, extracted=boxed)


def verify_kk(solution_str: str, ground_truth: str | dict[str, Any]) -> VerifierResult:
    """Verify a Knights & Knaves (or perturbed K&K) completion against the unique SAT truth table."""
    raw_gt: dict[str, Any] = (
        json.loads(ground_truth) if isinstance(ground_truth, str) else dict(ground_truth)
    )
    explicit_roles: list[str] | None = None
    if isinstance(raw_gt.get(_GT_ASSIGNMENTS_KEY), dict):
        gt_map: dict[str, str] = dict(raw_gt[_GT_ASSIGNMENTS_KEY])
        if isinstance(raw_gt.get(_GT_ROLES_KEY), list):
            explicit_roles = [str(r) for r in raw_gt[_GT_ROLES_KEY]]
    else:
        gt_map = {str(k): str(v) for k, v in raw_gt.items()}

    gt_norm = {k: v.strip().lower() for k, v in gt_map.items()}
    names = list(gt_norm.keys())

    roles = {v for v in gt_norm.values() if v}
    if explicit_roles:
        roles.update(r.strip().lower() for r in explicit_roles if r.strip())
    for r_true, r_false in KNOWN_KK_ROLE_PAIRS:
        if r_true in roles or r_false in roles:
            roles.add(r_true)
            roles.add(r_false)
    valid_roles = tuple(sorted(roles or {r.value for r in KKRole}, key=len, reverse=True))
    role_alt = "|".join(re.escape(r) for r in valid_roles)

    def _parse_assignments(text: str) -> dict[str, str]:
        extracted: dict[str, str] = {}
        for name in names:
            pattern = re.compile(
                rf"\b{re.escape(name)}\b(?:\*\*)?\s*"
                rf"(?:is\s+(?:a\s+|an\s+|the\s+)?|must\s+be\s+(?:a\s+|an\s+)?|"
                rf"(?:->|→|[:=\-–—])\s*(?:\*\*)?\s*(?:a\s+|an\s+)?)"
                rf"(?:\*\*)?\s*\b({role_alt})\b",
                flags=re.IGNORECASE,
            )
            matches = list(pattern.finditer(text))
            if matches:
                extracted[name] = matches[-1].group(1).lower()
        return extracted

    clean_str, region = _prepare_answer_regions(solution_str)
    boxed = extract_last_boxed(region)
    candidates: list[str] = []
    if region != clean_str:
        candidates.append(region)
    if boxed:
        candidates.append(boxed)

    final_ans_match = list(_FINAL_ANSWER_RE.finditer(region))
    if final_ans_match:
        candidates.append(region[final_ans_match[-1].start() :])
    candidates.append(region)

    parsed: dict[str, str] = {}
    for cand in candidates:
        cand_parsed = _parse_assignments(cand)
        if len(cand_parsed) == len(names):
            parsed = cand_parsed
            break
        if len(cand_parsed) > len(parsed):
            parsed = cand_parsed

    parse_ok = len(parsed) == len(names)
    is_correct = parse_ok and all(parsed[name] == gt_norm[name] for name in names)
    return VerifierResult(score=float(is_correct), parse_ok=parse_ok, extracted=parsed)


def verify_completion(data_source: str, solution_str: str, ground_truth: Any) -> VerifierResult:
    """Dispatch to the MATH or K&K verifier by `data_source` and return the typed result."""
    source = str(data_source).lower()
    if TaskName.MATH.value in source:
        return verify_math(solution_str, str(ground_truth))
    if TaskName.KK.value in source or KK_DATA_SOURCE_ALIAS in source:
        return verify_kk(solution_str, ground_truth)
    raise ValueError(
        f"Unsupported data_source '{data_source}'. Expected '{TaskName.MATH}' or '{TaskName.KK}'."
    )


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
) -> dict[str, float]:
    """verl-compatible custom_reward_function returning pure binary 0/1 score + parse_ok."""
    res = verify_completion(data_source, solution_str, ground_truth)
    return {"score": float(res.score), "parse_ok": 1.0 if res.parse_ok else 0.0}
