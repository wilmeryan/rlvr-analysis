"""Baseten-style 3-way rollout failure-mode tagger.

Buckets every rollout into exactly one of:
- `correct`: reward == 1.0
- `doom_loop`: heavy n-gram repetition / degenerate tail cycling
- `max_tokens`: hit MAX_TOKENS truncation (`stop_reason == "length"`) without a doom loop
- `clean_wrong`: terminated cleanly (EOS/stop) with an incorrect answer
"""

from __future__ import annotations

import zlib
from collections import Counter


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

    tail = cleaned[-tail_chars:].encode("utf-8")
    if len(tail) >= 400:
        ratio = len(zlib.compress(tail, level=6)) / len(tail)
        if ratio < max_compression_ratio:
            return True

    return False


def tag_failure_mode(
    completion: str,
    reward: float,
    stop_reason: str = "stop",
    completion_len: int | None = None,
    max_tokens: int = 2048,
) -> str:
    """Assign a mutually exclusive 4-way tag (`correct` + 3 failure modes)."""
    if reward >= 0.5:
        return "correct"
    if is_doom_loop(completion):
        return "doom_loop"
    hit_limit = stop_reason.lower() == "length" or (
        completion_len is not None and completion_len >= max_tokens - 2
    )
    if hit_limit:
        return "max_tokens"
    return "clean_wrong"
