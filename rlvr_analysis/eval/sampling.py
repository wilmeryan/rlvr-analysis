"""Shared vLLM `SamplingParams` construction and stop-token canary for offline evals."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from rlvr_analysis.constants import PromptTemplate
from rlvr_analysis.data.templates import stop_policy_for_template
from rlvr_analysis.schemas import StopPolicy


def resolve_stop_token_ids(tokenizer: Any, policy: StopPolicy) -> list[int]:
    """Resolve `policy.stop_tokens` to exact single token IDs through `tokenizer`.

    Raises `ValueError` if any stop token is unknown, maps to `unk_token_id`, or splits into
    multiple token IDs instead of resolving to a single vocabulary entry.
    """
    unk_id = getattr(tokenizer, "unk_token_id", None)
    resolved: list[int] = []
    seen: set[int] = set()

    for token in policy.stop_tokens:
        encoded = list(tokenizer.encode(token, add_special_tokens=False))
        if len(encoded) != 1 or not isinstance(encoded[0], int) or encoded[0] < 0:
            raise ValueError(
                f"Stop token {token!r} did not resolve to a single token ID (got {encoded!r})."
            )
        tid = int(encoded[0])
        if unk_id is not None and tid == unk_id:
            raise ValueError(
                f"Stop token {token!r} resolved to unk_token_id ({unk_id}); refusing to continue."
            )
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            converted = tokenizer.convert_tokens_to_ids(token)
            if not isinstance(converted, int) or converted != tid:
                raise ValueError(
                    f"Stop token {token!r} mismatched between encode ({tid}) and "
                    f"convert_tokens_to_ids ({converted!r})."
                )
        if tid in seen:
            raise ValueError(
                f"Duplicate stop token ID {tid} resolved from policy {policy.stop_tokens}."
            )
        seen.add(tid)
        resolved.append(tid)

    return resolved


def sampling_params_kwargs(
    tokenizer: Any,
    template: PromptTemplate | str,
    *,
    n: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int | None = None,
    stop_token_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Build vLLM `SamplingParams` kwargs from the template's `StopPolicy` (CPU-testable)."""
    policy = stop_policy_for_template(template)
    resolved_ids = (
        list(stop_token_ids)
        if stop_token_ids is not None
        else resolve_stop_token_ids(tokenizer, policy)
    )
    if not resolved_ids:
        raise ValueError(f"Template {template!r} resolved to empty stop_token_ids.")

    kwargs: dict[str, Any] = {
        "n": n,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stop": list(policy.text_stops) if policy.text_stops else None,
        "include_stop_str_in_output": policy.include_text_stop_in_output,
        "stop_token_ids": resolved_ids,
    }
    if seed is not None:
        kwargs["seed"] = seed
    return kwargs


def build_sampling_params(
    tokenizer: Any,
    template: PromptTemplate | str,
    *,
    n: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int | None = None,
    stop_token_ids: Sequence[int] | None = None,
) -> Any:
    """Instantiate `vllm.SamplingParams` with explicit `stop_token_ids` and text-only `stop`."""
    from vllm import SamplingParams

    return SamplingParams(
        **sampling_params_kwargs(
            tokenizer,
            template,
            n=n,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed,
            stop_token_ids=stop_token_ids,
        )
    )


def assert_no_mid_sequence_stop_tokens(
    token_ids: Sequence[int],
    stop_token_ids: Sequence[int],
    *,
    context: str = "",
) -> None:
    """Canary: raise if any configured stop-token ID appears before the final generated token.

    A mid-sequence stop token means generation kept running past end-of-turn (e.g. a broken
    `stop_token_ids` wiring in vLLM), which silently corrupts rewards, lengths, and failure modes.
    """
    if len(token_ids) <= 1 or not stop_token_ids:
        return
    stop_set = set(stop_token_ids)
    for idx, tid in enumerate(token_ids[:-1]):
        if tid in stop_set:
            where = f" ({context})" if context else ""
            raise RuntimeError(
                f"Stop-token canary tripped{where}: stop token ID {tid} appeared at position "
                f"{idx} of {len(token_ids)} (generation failed to halt at end-of-turn)."
            )
