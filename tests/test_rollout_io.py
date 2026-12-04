"""Rollout dump IO and MLE-replay token construction.

Ordering bugs here silently replay or aggregate the wrong RL steps; label-masking bugs would
train the SFT baseline on the prompt, breaking the RL-vs-MLE comparison.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from rlvr_analysis.constants import HF_SYNC_IGNORE_PATTERNS, SFT_IGNORE_LABEL_ID, ReplayMode
from rlvr_analysis.io_utils import (
    iter_jsonl,
    list_rollout_files,
    read_json,
    read_json_or_empty,
    read_jsonl,
    rollout_file_step,
    write_json,
    write_jsonl,
)
from rlvr_analysis.schemas import (
    LoraMaskSummary,
    ReplayRecord,
    rollout_completion,
    rollout_completion_len,
    rollout_failure_mode,
    rollout_prompt,
    rollout_score,
    rollout_step,
)
from rlvr_analysis.train.launch_verl import compress_train_rollouts
from rlvr_analysis.train.run_sft_replay import (
    _resolve_completion_eos_id,
    _resolve_record_eos_id,
    build_sft_token_example,
    is_truncated_rollout,
    load_rollout_steps,
    restore_prompt_special_tokens,
)
from rlvr_analysis.train.telemetry import build_rollout_metrics_jsonl

VERL_RECORD = {"input": "P", "output": "C", "score": 1.0, "step": 7}
EVAL_RECORD = {"prompt": "P", "completion": "C", "reward": 1.0}


def _write_step(rollout_dir: Path, name: str, records: list[dict]) -> None:
    rollout_dir.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r) + "\n" for r in records)
    if name.endswith(".gz"):
        with gzip.open(rollout_dir / name, "wt", encoding="utf-8") as fh:
            fh.write(text)
    else:
        (rollout_dir / name).write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# File discovery & ordering
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("name", "step"),
    [
        ("12.jsonl", 12),
        ("12.jsonl.gz", 12),
        ("step_0012.jsonl.gz", 12),
        ("0.jsonl", 0),
        ("latest.jsonl", None),
    ],
)
def test_rollout_file_step(name: str, step: int | None) -> None:
    assert rollout_file_step(Path("rollouts_train") / name) == step


def test_rollout_files_sort_numerically_across_plain_and_gzipped(tmp_path: Path) -> None:
    for name in ("10.jsonl", "2.jsonl.gz", "1.jsonl.gz", "step_0003.jsonl.gz", "notes.txt"):
        _write_step(tmp_path, name, [VERL_RECORD])
    assert [p.name for p in list_rollout_files(tmp_path)] == [
        "1.jsonl.gz",
        "2.jsonl.gz",
        "step_0003.jsonl.gz",
        "10.jsonl",
    ]
    assert [p.name for p in list_rollout_files(tmp_path, include_gzipped=False)] == ["10.jsonl"]
    assert list_rollout_files(tmp_path / "missing") == []


def test_list_rollout_files_deduplicates_plain_and_gzipped_copies(tmp_path: Path) -> None:
    """If both `10.jsonl` and `10.jsonl.gz` exist (e.g., after HF pull), read step 10 only once."""
    assert "**/rollouts_train/*.jsonl" in HF_SYNC_IGNORE_PATTERNS
    _write_step(tmp_path, "10.jsonl", [{"input": "P10", "output": "old", "score": 0.0}])
    _write_step(tmp_path, "10.jsonl.gz", [{"input": "P10", "output": "gz", "score": 1.0}])
    _write_step(tmp_path, "11.jsonl", [{"input": "P11", "output": "new", "score": 1.0}])

    files = list_rollout_files(tmp_path)
    assert [p.name for p in files] == ["10.jsonl.gz", "11.jsonl"]
    batches = load_rollout_steps(tmp_path, mode=ReplayMode.CHRONO)
    assert [step for step, _ in batches] == [10, 11]
    assert batches[0][1][0].completion == "gz"

    metrics_path = tmp_path / "metrics.jsonl"
    assert build_rollout_metrics_jsonl(tmp_path, metrics_path, group_size=1) == 2
    assert [r["step"] for r in read_jsonl(metrics_path)] == [10, 11]


def test_jsonl_roundtrip_plain_gzip_models_and_invalid_lines(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "rows.jsonl"
    write_jsonl(path, [{"a": 1}, LoraMaskSummary(kept_modules=2, zeroed_modules=1)])
    write_jsonl(path, [{"a": 2}], append=True)
    assert read_jsonl(path) == [{"a": 1}, {"kept_modules": 2, "zeroed_modules": 1}, {"a": 2}]
    assert path.read_text().endswith("\n")

    _write_step(tmp_path, "5.jsonl.gz", [VERL_RECORD, EVAL_RECORD])
    assert list(iter_jsonl(tmp_path / "5.jsonl.gz")) == [VERL_RECORD, EVAL_RECORD]

    torn = tmp_path / "torn.jsonl"
    torn.write_text('{"a": 1}\n\n{"a": 2\n{"a": 3}\n')  # blank line + a half-written record
    assert read_jsonl(torn, skip_invalid=True) == [{"a": 1}, {"a": 3}]
    with pytest.raises(json.JSONDecodeError):
        read_jsonl(torn)

    write_json(tmp_path / "s.json", {"k": [1, 2]})
    assert (tmp_path / "s.json").read_text() == '{\n  "k": [\n    1,\n    2\n  ]\n}\n'
    assert read_json(tmp_path / "s.json") == {"k": [1, 2]}
    assert read_json_or_empty(tmp_path / "absent.json") == {}


def test_compression_is_lossless_and_idempotent(tmp_path: Path) -> None:
    records = [VERL_RECORD, {"input": "ünïcode ✓", "output": "x" * 500, "score": 0.0}]
    for step in (1, 2, 10):
        _write_step(tmp_path, f"{step}.jsonl", records)
    assert compress_train_rollouts(tmp_path, keep_newest_uncompressed=True) == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["1.jsonl.gz", "10.jsonl", "2.jsonl.gz"]
    assert read_jsonl(tmp_path / "1.jsonl.gz") == records
    assert compress_train_rollouts(tmp_path, keep_newest_uncompressed=True) == 0
    assert compress_train_rollouts(tmp_path) == 1
    assert compress_train_rollouts(tmp_path) == 0
    assert compress_train_rollouts(tmp_path / "missing") == 0


# ---------------------------------------------------------------------------
# Tolerant record accessors (verl dumps vs. our eval dumps)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("record", [VERL_RECORD, EVAL_RECORD])
def test_accessors_read_both_record_spellings(record: dict) -> None:
    assert rollout_prompt(record) == "P"
    assert rollout_completion(record) == "C"
    assert rollout_score(record) == 1.0


def test_accessors_have_safe_defaults() -> None:
    assert rollout_prompt({}) == ""
    assert rollout_completion({"output": None}) == ""
    assert rollout_score({}) == 0.0
    assert rollout_score({"score": "1"}) == 1.0
    assert rollout_step(VERL_RECORD) == 7
    assert rollout_step({"step": "3"}) == 3
    assert rollout_step({}) is None
    assert rollout_step({"step": None}) is None
    assert rollout_step({"step": "final"}) is None
    assert rollout_completion_len({"completion_len": 12}, "ignored") == 12
    assert rollout_completion_len({}, "x" * 40) == 10
    assert rollout_completion_len({"completion_len": None}, "") == 1
    assert rollout_failure_mode({}) == "unknown"
    assert rollout_failure_mode({"failure_mode": "doom_loop"}) == "doom_loop"


# ---------------------------------------------------------------------------
# Replay selection (which RL steps the MLE baseline sees)
# ---------------------------------------------------------------------------
@pytest.fixture
def rollout_dir(tmp_path: Path) -> Path:
    for step in range(1, 13):
        records = [
            {"input": f"P{step}", "output": f"right{step}", "score": 1.0},
            {"input": f"P{step}", "output": f"wrong{step}", "score": 0.0},
        ]
        _write_step(tmp_path, f"{step}.jsonl.gz" if step < 12 else f"{step}.jsonl", records)
    return tmp_path


@pytest.mark.parametrize(
    ("kwargs", "steps"),
    [
        ({"mode": ReplayMode.LAST_BATCH}, [12]),
        ({"mode": ReplayMode.LAST_WINDOW, "window_steps": 3}, [10, 11, 12]),
        ({"mode": ReplayMode.LAST_WINDOW, "window_steps": 99}, list(range(1, 13))),
        ({"mode": ReplayMode.CHRONO}, list(range(1, 13))),
        ({"mode": ReplayMode.CHRONO, "start_step": 9}, [9, 10, 11, 12]),
        ({"mode": ReplayMode.LAST_BATCH, "start_step": 2, "end_step": 4}, [2, 3, 4]),
        ({"mode": ReplayMode.CHRONO, "end_step": 2}, [1, 2]),
    ],
)
def test_replay_modes_select_the_right_steps_in_order(
    rollout_dir: Path, kwargs: dict, steps: list[int]
) -> None:
    batches = load_rollout_steps(rollout_dir, **kwargs)
    assert [step for step, _ in batches] == steps
    # Unfiltered MLE replay keeps right AND wrong rollouts
    assert all([r.score for r in recs] == [1.0, 0.0] for _, recs in batches)
    assert batches[-1][1][0].completion == f"right{steps[-1]}"


def test_replay_filtering_and_record_cleaning(rollout_dir: Path) -> None:
    positive = load_rollout_steps(
        rollout_dir, mode="last_window", window_steps=2, filter_positive_only=True
    )
    assert [[r.completion for r in recs] for _, recs in positive] == [["right11"], ["right12"]]

    _write_step(
        rollout_dir,
        "13.jsonl",
        [
            {
                "input": "P",
                "output": "done<|im_end|><|endoftext|><|im_end|>",
                "score": 1.0,
                "step": 40,
            },
            {"input": "", "output": "no prompt", "score": 1.0},
            {"input": "P", "output": "", "score": 1.0},
        ],
    )
    ((step, recs),) = load_rollout_steps(rollout_dir, mode="last_batch")
    assert step == 40  # the record's own step wins over the filename
    assert [(r.prompt, r.completion) for r in recs] == [("P", "done")]

    with pytest.raises(FileNotFoundError, match="No rollout JSONL files"):
        load_rollout_steps(rollout_dir / "empty")
    with pytest.raises(ValueError, match="newest"):
        load_rollout_steps(rollout_dir, mode="newest")


def test_restore_prompt_special_tokens() -> None:
    full = "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU\nline2<|im_end|>\n<|im_start|>assistant\n"
    stripped = "system\nS\nuser\nU\nline2\nassistant\n"
    assert restore_prompt_special_tokens(stripped, template="qwen_math") == full
    assert restore_prompt_special_tokens(full, template="qwen_math") == full  # already intact
    # Raw-text templates carry no special tokens, so there is nothing to restore
    assert restore_prompt_special_tokens(stripped, template="no_template") == stripped
    # An exact Parquet lookup beats the regex fallback
    lookup: dict[str, str] = {stripped.strip(): "EXACT"}
    assert restore_prompt_special_tokens(stripped, template="no_template", lookup=lookup) == "EXACT"


# ---------------------------------------------------------------------------
# MLE token example: loss on completion (+EOS) only
# ---------------------------------------------------------------------------
def test_sft_example_masks_the_prompt_and_supervises_completion_plus_eos() -> None:
    input_ids, labels = build_sft_token_example(
        prompt_ids=[11, 12, 13], completion_ids=[21, 22], eos_id=99, max_len=64
    )
    assert input_ids == [11, 12, 13, 21, 22, 99]
    assert labels == [SFT_IGNORE_LABEL_ID] * 3 + [21, 22, 99]
    assert SFT_IGNORE_LABEL_ID == -100  # torch CrossEntropyLoss ignore_index


@pytest.mark.parametrize("max_len", [1, 3, 4, 5, 6, 7])
def test_sft_example_truncation_keeps_inputs_and_labels_aligned(max_len: int) -> None:
    input_ids, labels = build_sft_token_example(
        prompt_ids=[11, 12, 13], completion_ids=[21, 22], eos_id=99, max_len=max_len
    )
    assert len(input_ids) == len(labels) == min(max_len, 6)
    for token, label in zip(input_ids, labels, strict=True):
        assert label in (SFT_IGNORE_LABEL_ID, token)
    # Prompt positions are never supervised, however the sequence is truncated
    assert all(label == SFT_IGNORE_LABEL_ID for label in labels[:3])


def test_sft_example_with_empty_completion_still_teaches_eos() -> None:
    assert build_sft_token_example([1, 2], [], eos_id=9, max_len=8) == ([1, 2, 9], [-100, -100, 9])


def test_sft_truncated_rollouts_omit_eos_and_im_end_is_preserved(tmp_path: Path) -> None:
    class _BaseTok:
        eos_token_id = 151643
        unk_token_id = None

        @staticmethod
        def convert_tokens_to_ids(tok: str) -> int:
            return {"<|endoftext|>": 151643, "<|im_end|>": 151645}.get(tok, -1)

    # Truncated by explicit stop_reason="length", logged completion_len, or hitting max_response_tokens
    # (including a small margin for BPE re-tokenization drift on decoded verl text).
    trunc_len = ReplayRecord(prompt="P", completion="cut off", score=0.0)
    assert is_truncated_rollout(trunc_len, completion_len=2048, max_response_tokens=2048) is True
    assert is_truncated_rollout(trunc_len, completion_len=2045, max_response_tokens=2048) is True
    assert is_truncated_rollout(trunc_len, completion_len=2040, max_response_tokens=2048) is False

    logged_trunc = ReplayRecord(prompt="P", completion="cut off", score=0.0, completion_len=2048)
    assert is_truncated_rollout(logged_trunc, completion_len=2000, max_response_tokens=2048) is True

    trunc_flag = ReplayRecord(prompt="P", completion="short", score=0.0, stop_reason="length")
    assert is_truncated_rollout(trunc_flag, completion_len=10, max_response_tokens=2048) is True

    inp, lab = build_sft_token_example(
        prompt_ids=[1, 2], completion_ids=[3, 4, 5], eos_id=151643, max_len=64, append_eos=False
    )
    assert inp == [1, 2, 3, 4, 5]
    assert lab == [-100, -100, 3, 4, 5]

    # Explicit trailing <|im_end|> is preserved rather than relabeled to <|endoftext|>
    _write_step(
        tmp_path,
        "1.jsonl",
        [
            {"input": "P", "output": "Done!<|im_end|>", "score": 1.0},
            {"input": "P", "output": "Done!<|endoftext|>", "score": 1.0},
            {"input": "P", "output": "Stripped", "score": 1.0, "stop_reason": "length"},
        ],
    )
    ((_, recs),) = load_rollout_steps(tmp_path, mode=ReplayMode.LAST_BATCH)
    tok = _BaseTok()
    assert recs[0].trailing_eos == "<|im_end|>"
    assert _resolve_record_eos_id(recs[0], tok, default_eos_id=151643) == 151645
    assert is_truncated_rollout(recs[0], completion_len=2048, max_response_tokens=2048) is False

    assert recs[1].trailing_eos == "<|endoftext|>"
    assert _resolve_record_eos_id(recs[1], tok, default_eos_id=151643) == 151643

    assert recs[2].trailing_eos is None
    assert recs[2].stop_reason == "length"
    assert is_truncated_rollout(recs[2], completion_len=10, max_response_tokens=2048) is True


def test_resolve_completion_eos_uses_tokenizer_native_eos() -> None:
    class _BaseTok:
        eos_token_id = 151643

        @staticmethod
        def convert_tokens_to_ids(_tok: str) -> int:
            return 151645

    class _MissingEosTok:
        eos_token_id = None

    for template in ("qwen_math", "no_template", "r1_think"):
        assert _resolve_completion_eos_id(_BaseTok(), template) == 151643
    with pytest.raises(ValueError, match="eos_token_id"):
        _resolve_completion_eos_id(_MissingEosTok(), "qwen_math")


# ---------------------------------------------------------------------------
# metrics.jsonl aggregation
# ---------------------------------------------------------------------------
def test_metrics_group_fractions_and_step_resolution(tmp_path: Path) -> None:
    rdir = tmp_path / "rollouts_train"

    def group(prompt: str, scores: list[float]) -> list[dict]:
        return [{"input": prompt, "output": "o", "score": s, "completion_len": 10} for s in scores]

    # 4 groups of 2: all-fail, all-pass, mixed, mixed
    _write_step(
        rdir,
        "5.jsonl.gz",
        [*group("a", [0, 0]), *group("b", [1, 1]), *group("c", [1, 0]), *group("d", [0, 1])],
    )
    _write_step(rdir, "6.jsonl", [{**r, "step": 60} for r in group("a", [1, 1])])
    _write_step(rdir, "7.jsonl", [])  # an empty dump is skipped, not a crash

    out = tmp_path / "metrics.jsonl"
    assert build_rollout_metrics_jsonl(rdir, out, group_size=2) == 2
    first, second = read_jsonl(out)
    assert (first["step"], second["step"]) == (5, 60)
    assert first["n_rollouts"] == 8
    assert first["reward_mean"] == 0.5
    assert first["all_zero_group_frac"] == 0.25
    assert first["all_one_group_frac"] == 0.25
    assert first["zero_var_group_frac"] == 0.5
    assert first["len_correct"] == first["len_incorrect"] == 10.0
    assert first["parse_ok_rate"] is None  # verl dumps without parse_ok
    assert "kl_sampler_learner" not in first  # no train.log supplied
    assert second["zero_var_group_frac"] == 1.0
    assert second["len_incorrect"] is None

    # Per-token logprobs must never be aggregated into (or required by) metrics rows
    assert not any("logprob" in key for row in (first, second) for key in row)
    assert build_rollout_metrics_jsonl(tmp_path / "missing", out) == 0


def test_create_masked_lora_adapter_a0_only_and_da_only(tmp_path: Path) -> None:
    import numpy as np

    from rlvr_analysis.train.telemetry import (
        create_masked_lora_adapter,
        load_safetensors_as_fp32,
        save_safetensors_numpy,
    )

    ckpts = tmp_path / "runs" / "demo_run" / "checkpoints"
    step0 = ckpts / "step_0"
    step200 = ckpts / "step_200"
    cfg_json = {"r": 2, "lora_alpha": 32, "target_modules": ["q_proj", "down_proj"]}

    a0_q = np.array([[0.5, -0.25, 0.125, 0.75], [-0.5, 0.25, 0.5, -0.125]], dtype=np.float32)
    da_q = np.array([[0.125, 0.25, -0.25, 0.0], [0.25, -0.125, 0.125, 0.5]], dtype=np.float32)
    bt_q = np.array([[1.0, -0.5], [0.25, 0.75], [-0.5, 0.25], [0.5, 1.0]], dtype=np.float32)

    a0_d = np.array([[0.25, -0.5, 0.5, 0.125], [0.75, 0.125, -0.25, 0.25]], dtype=np.float32)
    da_d = np.array([[-0.125, 0.5, -0.25, 0.25], [0.125, -0.25, 0.5, -0.125]], dtype=np.float32)
    bt_d = np.array([[-0.5, 1.0], [0.75, -0.25], [0.25, 0.5], [1.0, -0.5]], dtype=np.float32)

    p_q = "base_model.model.model.layers.12.self_attn.q_proj"
    p_d = "base_model.model.model.layers.12.mlp.down_proj"

    for d, tensors in (
        (
            step0,
            {
                f"{p_q}.lora_A.weight": a0_q,
                f"{p_q}.lora_B.weight": np.zeros_like(bt_q),
                f"{p_d}.lora_A.weight": a0_d,
                f"{p_d}.lora_B.weight": np.zeros_like(bt_d),
            },
        ),
        (
            step200,
            {
                f"{p_q}.lora_A.weight": a0_q + da_q,
                f"{p_q}.lora_B.weight": bt_q,
                f"{p_d}.lora_A.weight": a0_d + da_d,
                f"{p_d}.lora_B.weight": bt_d,
            },
        ),
    ):
        d.mkdir(parents=True)
        write_json(d / "adapter_config.json", cfg_json)
        save_safetensors_numpy(tensors, d / "adapter_model.safetensors")

    out_a0 = tmp_path / "masked_a0"
    out_da = tmp_path / "masked_da"
    sum_a0 = create_masked_lora_adapter(step200, out_a0, "a0_only")
    sum_da = create_masked_lora_adapter(step200, out_da, "da_only")
    assert sum_a0 == LoraMaskSummary(kept_modules=2, zeroed_modules=0)
    assert sum_da == LoraMaskSummary(kept_modules=2, zeroed_modules=0)

    t_full = load_safetensors_as_fp32(step200 / "adapter_model.safetensors")
    t_a0 = load_safetensors_as_fp32(out_a0 / "adapter_model.safetensors")
    t_da = load_safetensors_as_fp32(out_da / "adapter_model.safetensors")

    for p, exp_a0, exp_da, exp_b in ((p_q, a0_q, da_q, bt_q), (p_d, a0_d, da_d, bt_d)):
        np.testing.assert_allclose(t_a0[f"{p}.lora_A.weight"], exp_a0, atol=1e-6)
        np.testing.assert_allclose(t_da[f"{p}.lora_A.weight"], exp_da, atol=1e-6)
        np.testing.assert_allclose(t_a0[f"{p}.lora_B.weight"], exp_b, atol=1e-6)
        np.testing.assert_allclose(t_da[f"{p}.lora_B.weight"], exp_b, atol=1e-6)
        dw_sum = (
            t_a0[f"{p}.lora_B.weight"] @ t_a0[f"{p}.lora_A.weight"]
            + t_da[f"{p}.lora_B.weight"] @ t_da[f"{p}.lora_A.weight"]
        )
        dw_full = t_full[f"{p}.lora_B.weight"] @ t_full[f"{p}.lora_A.weight"]
        np.testing.assert_allclose(dw_sum, dw_full, atol=1e-5)

    # Missing sibling step_0 fails loudly rather than silently returning unmasked weights.
    orphan = tmp_path / "orphan_ckpt"
    orphan.mkdir()
    write_json(orphan / "adapter_config.json", cfg_json)
    save_safetensors_numpy(t_full, orphan / "adapter_model.safetensors")
    with pytest.raises(FileNotFoundError, match="step_0"):
        create_masked_lora_adapter(orphan, tmp_path / "fail_out", "da_only")
