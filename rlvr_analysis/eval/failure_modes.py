"""Baseten-style 4-way rollout outcome & failure-mode tagger."""

from __future__ import annotations

import zlib
from collections import Counter

from rlvr_analysis.constants import TEXT_ENCODING, FailureMode, StopReason, is_pass


def is_doom_loop(
    text: str,
    ngram_size: int = 8,
    min_repeats: int = 4,
    tail_chars: int = 1200,
    max_compression_ratio: float = 0.22,
) -> bool:
    """Detect degenerate repetition loops via word n-gram repeats or extreme tail compressibility."""
    cleaned = text.strip()
    if len(cleaned) < 120:
        return False

    words = cleaned.split()
    if len(words) >= ngram_size * min_repeats:
        ngrams = [tuple(words[i : i + ngram_size]) for i in range(len(words) - ngram_size + 1)]
        if ngrams:
            _, top_count = Counter(ngrams).most_common(1)[0]
            if top_count >= min_repeats:
                return True

    tail = cleaned[-tail_chars:].encode(TEXT_ENCODING)
    if len(tail) >= 400:
        ratio = len(zlib.compress(tail, level=6)) / len(tail)
        if ratio < max_compression_ratio:
            return True

    return False


def tag_failure_mode(
    completion: str,
    reward: float,
    stop_reason: str = StopReason.STOP.value,
    completion_len: int | None = None,
    max_tokens: int = 2048,
) -> FailureMode:
    """Assign a mutually exclusive `FailureMode` enum (`correct` + 3 failure modes)."""
    if is_pass(reward):
        return FailureMode.CORRECT
    if is_doom_loop(completion):
        return FailureMode.DOOM_LOOP
    hit_limit = stop_reason.lower() == StopReason.LENGTH or (
        completion_len is not None and completion_len >= max_tokens - 2
    )
    if hit_limit:
        return FailureMode.MAX_TOKENS
    return FailureMode.CLEAN_WRONG
