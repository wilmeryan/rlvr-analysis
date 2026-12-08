"""End-to-end CPU runs of the torch entrypoints (`init_lora`, `run_sft_replay`) on a tiny model.

Skipped automatically when the `gpu` extra (torch / transformers / peft) is not installed. Run on
any machine without a GPU via:

    make test-train-cpu

Everything is built offline: a randomly initialised 2-layer Qwen3-architecture model and a
word-level tokenizer carrying the real ChatML special tokens.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
tokenizers = pytest.importorskip("tokenizers")

from rlvr_analysis.config import AdapterPaths, RunPaths  # noqa: E402
from rlvr_analysis.constants import EnvVar  # noqa: E402
from rlvr_analysis.data.templates import render_prompt  # noqa: E402
from rlvr_analysis.io_utils import read_json, read_jsonl, write_jsonl  # noqa: E402
from rlvr_analysis.schemas import AdapterConfig  # noqa: E402
from rlvr_analysis.train import init_lora, run_sft_replay  # noqa: E402
from rlvr_analysis.train.run_sft_replay import strip_chatml_special_tokens  # noqa: E402
from rlvr_analysis.train.telemetry import load_safetensors_as_fp32  # noqa: E402

ComposeFn = Callable[..., DictConfig]

EXPECTED_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
N_LAYERS = 2
RANK = 4
QUESTIONS = [f"You meet 2 inhabitants: P{i}, and Q{i}. Who is a knight?" for i in range(4)]
COMPLETIONS = ["Final Answer: Alice is a knight. Bob is a knave.", "I am not sure about this one."]


def _safetensors_dtypes(path: Path) -> set[str]:
    with path.open("rb") as fh:
        header_len = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(header_len))
    return {meta["dtype"] for name, meta in header.items() if name != "__metadata__"}


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated cwd so relative `runs/`, `artifacts/` and `.env` never touch the repo."""
    for var in (EnvVar.HF_HOME, EnvVar.TORCH_HOME, EnvVar.WANDB_DIR, EnvVar.RAY_TMPDIR):
        monkeypatch.delenv(var.value, raising=False)
    monkeypatch.delenv("CACHE_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def tiny_model_dir(workdir: Path) -> Path:
    """A local, randomly initialised Qwen3-architecture checkpoint + ChatML-aware tokenizer."""
    whitespace = tokenizers.pre_tokenizers.Whitespace
    texts = [
        *(render_prompt(q, task="kk", template="qwen_math") for q in QUESTIONS),
        *COMPLETIONS,
    ]
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "[UNK]"]
    words = sorted({w for text in texts for w, _ in whitespace().pre_tokenize_str(text)})
    vocab = {
        tok: idx for idx, tok in enumerate([*special, *(w for w in words if w not in special)])
    }
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw,
        eos_token="<|endoftext|>",
        unk_token="[UNK]",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
    )

    torch.manual_seed(0)
    config = transformers.AutoConfig.for_model(
        "qwen3",
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
        eos_token_id=vocab["<|endoftext|>"],
    )
    model_dir = workdir / "tiny_qwen3"
    transformers.AutoModelForCausalLM.from_config(config).save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    return model_dir


@pytest.fixture
def run_entrypoint(compose_cfg: ComposeFn, tiny_model_dir: Path) -> Callable[..., DictConfig]:
    """Compose a Hydra config pointed at the tiny model and call an entrypoint's undecorated main."""

    def _run(module: object, *overrides: str) -> DictConfig:
        cfg = compose_cfg(
            f"model.hf_path={tiny_model_dir}",
            f"lora.rank={RANK}",
            "logging.use_wandb=false",
            *overrides,
        )
        module.main.__wrapped__(cfg)  # ty: ignore[missing-attribute]
        return cfg

    return _run


@pytest.fixture
def init_adapter_dir(run_entrypoint: Callable[..., DictConfig]) -> Path:
    cfg = run_entrypoint(init_lora)
    return Path(cfg.lora.init_adapter_dir)


def _write_source_rollouts(run_name: str, n_steps: int = 3) -> None:
    """Archive verl-style training rollouts (special tokens stripped, as verl dumps them)."""
    rollouts_dir = RunPaths(root=Path("runs") / run_name).rollouts_train_dir
    for step in range(1, n_steps + 1):
        rows = [
            {
                "input": strip_chatml_special_tokens(
                    render_prompt(question, task="kk", template="qwen_math")
                ),
                "output": completion + "<|im_end|>",
                "score": float(idx == 0),
            }
            for question in QUESTIONS
            for idx, completion in enumerate(COMPLETIONS)
        ]
        write_jsonl(rollouts_dir / f"{step}.jsonl", rows)


def _lora_tensors(adapter_dir: Path) -> dict[str, np.ndarray]:
    return load_safetensors_as_fp32(AdapterPaths(root=adapter_dir).weights_file)


# ---------------------------------------------------------------------------
# init_lora: the Step-0 A_0 contract
# ---------------------------------------------------------------------------
def test_init_lora_writes_a_valid_step0_adapter(init_adapter_dir: Path) -> None:
    adapter = AdapterPaths(root=init_adapter_dir)
    assert adapter.is_complete()

    saved = AdapterConfig.model_validate(read_json(adapter.config_file))
    assert saved.r == RANK
    assert saved.lora_alpha == 32
    assert sorted(saved.target_modules) == sorted(EXPECTED_TARGETS)
    assert read_json(adapter.init_meta_file) == {
        "model": str(Path("tiny_qwen3").resolve()),
        "rank": RANK,
        "alpha": 32,
        "init_seed": 42,
        "target_modules": EXPECTED_TARGETS,
    }

    tensors = _lora_tensors(init_adapter_dir)
    a_keys = [k for k in tensors if ".lora_A." in k]
    b_keys = [k for k in tensors if ".lora_B." in k]
    # One (A, B) pair per target module per layer, and nothing else (no lm_head / embeddings)
    assert len(a_keys) == len(b_keys) == len(EXPECTED_TARGETS) * N_LAYERS
    assert len(tensors) == len(a_keys) + len(b_keys)
    assert not any("lm_head" in k or "embed_tokens" in k for k in tensors)
    for key in a_keys:
        assert tensors[key].shape[0] == RANK
        assert np.abs(tensors[key]).sum() > 0  # A_0 is random...
    for key in b_keys:
        assert tensors[key].shape[1] == RANK
        assert not tensors[key].any()  # ...and B_0 = 0, so the adapter starts as a no-op
    assert _safetensors_dtypes(adapter.weights_file) == {"BF16"}


def test_init_lora_is_deterministic_and_never_overwrites(
    init_adapter_dir: Path, run_entrypoint: Callable[..., DictConfig]
) -> None:
    weights = AdapterPaths(root=init_adapter_dir).weights_file
    original = weights.read_bytes()

    # Same init_seed into a fresh directory -> bit-identical A_0 (what cross-seed runs rely on)
    again = run_entrypoint(init_lora, "lora.init_adapter_dir=artifacts/init_adapters/again")
    assert (
        AdapterPaths(root=Path(again.lora.init_adapter_dir)).weights_file.read_bytes() == original
    )
    # A different init_seed gives a different A_0
    other = run_entrypoint(init_lora, "lora.init_seed=7")
    assert Path(other.lora.init_adapter_dir) != init_adapter_dir
    assert (
        AdapterPaths(root=Path(other.lora.init_adapter_dir)).weights_file.read_bytes() != original
    )

    # Re-running against an existing adapter is a no-op, even with a different seed requested
    weights_mtime = weights.stat().st_mtime_ns
    run_entrypoint(init_lora, "lora.init_seed=7", f"lora.init_adapter_dir={init_adapter_dir}")
    assert weights.read_bytes() == original
    assert weights.stat().st_mtime_ns == weights_mtime


def test_init_lora_refuses_forbidden_targets(run_entrypoint: Callable[..., DictConfig]) -> None:
    with pytest.raises(ValueError, match="must exclude"):
        run_entrypoint(init_lora, "lora.target_modules=[q_proj,lm_head]")
    assert not Path("artifacts").exists()


def test_init_lora_a0_scale_and_pglora_svd_subspace(
    init_adapter_dir: Path, run_entrypoint: Callable[..., DictConfig]
) -> None:
    import math

    base_tensors = _lora_tensors(init_adapter_dir)

    # 1. Attenuated Kaiming (a0_scale=0.1): identical seed direction, 10x smaller amplitude, B_0 = 0
    atten_cfg = run_entrypoint(
        init_lora,
        "lora.a0_scale=0.1",
        "lora.init_adapter_dir=artifacts/init_adapters/r4_atten0p1_seed42",
    )
    atten_dir = Path(atten_cfg.lora.init_adapter_dir)
    atten_meta = read_json(AdapterPaths(root=atten_dir).init_meta_file)
    assert atten_meta["a0_scale"] == 0.1
    assert "init_mode" not in atten_meta

    atten_tensors = _lora_tensors(atten_dir)
    for k, arr in atten_tensors.items():
        if ".lora_B." in k:
            assert not arr.any()
        else:
            np.testing.assert_allclose(arr, 0.1 * base_tensors[k], rtol=2e-2, atol=5e-4)

    # 2. Step-0 PG-LoRA SVD (init_mode=pglora, a0_scale=0.1): r=1 is exact Row 0 of r=4
    pg_rollouts = Path("artifacts/init_adapters/step0_pg_rollouts.jsonl")
    pg_rows = [
        {
            "prompt": render_prompt(q, task="kk", template="qwen_math"),
            "completion": comp,
            "score": float(idx == 0),
            "stop_reason": "stop",
        }
        for q in QUESTIONS[:2]
        for idx, comp in enumerate(COMPLETIONS)
    ]
    write_jsonl(pg_rollouts, pg_rows)

    pg_r1_cfg = run_entrypoint(
        init_lora,
        "lora.rank=1",
        "lora.init_mode=pglora",
        "lora.a0_scale=0.1",
        f"lora.pg_rollouts_file={pg_rollouts}",
        "lora.init_adapter_dir=artifacts/init_adapters/r1_pglora0p1_seed42",
    )
    pg_r4_cfg = run_entrypoint(
        init_lora,
        f"lora.rank={RANK}",
        "lora.init_mode=pglora",
        "lora.a0_scale=0.1",
        f"lora.pg_rollouts_file={pg_rollouts}",
        "lora.init_adapter_dir=artifacts/init_adapters/r4_pglora0p1_seed42",
    )
    pg_r1_dir = Path(pg_r1_cfg.lora.init_adapter_dir)
    pg_r4_dir = Path(pg_r4_cfg.lora.init_adapter_dir)
    pg_meta = read_json(AdapterPaths(root=pg_r4_dir).init_meta_file)
    assert pg_meta["init_mode"] == "pglora"
    assert pg_meta["a0_scale"] == 0.1

    t_r1 = _lora_tensors(pg_r1_dir)
    t_r4 = _lora_tensors(pg_r4_dir)
    expected_row_norm = 0.1 * math.sqrt(1.0 / 3.0)
    for k, arr4 in t_r4.items():
        if ".lora_B." in k:
            assert not arr4.any()
            assert not t_r1[k].any()
        else:
            # Row 0 of r=4 PG-SVD adapter matches r=1 PG-SVD adapter identically in BF16
            np.testing.assert_array_equal(t_r1[k][0], arr4[0])
            row_norms = np.linalg.norm(arr4, axis=1)
            np.testing.assert_allclose(row_norms, expected_row_norm, rtol=2e-2, atol=5e-4)
            gram = (arr4 @ arr4.T) / (expected_row_norm**2)
            np.testing.assert_allclose(gram, np.eye(RANK), atol=3e-2)

    # 3. Zero-variance rollout batch fails loudly
    zero_var_file = Path("artifacts/init_adapters/zero_var.jsonl")
    write_jsonl(
        zero_var_file,
        [
            {
                "prompt": render_prompt(QUESTIONS[0], task="kk", template="qwen_math"),
                "completion": COMPLETIONS[0],
                "score": 0.0,
            },
            {
                "prompt": render_prompt(QUESTIONS[0], task="kk", template="qwen_math"),
                "completion": COMPLETIONS[1],
                "score": 0.0,
            },
        ],
    )
    with pytest.raises(ValueError, match="0 non-zero-advantage examples"):
        run_entrypoint(
            init_lora,
            "lora.init_mode=pglora",
            f"lora.pg_rollouts_file={zero_var_file}",
            "lora.init_adapter_dir=artifacts/init_adapters/should_fail",
        )


# ---------------------------------------------------------------------------
# run_sft_replay: MLE replay over archived rollouts
# ---------------------------------------------------------------------------
SFT_OVERRIDES = (
    "algo=sft_replay",
    "algo.source_run=src_run",
    "algo.lr=0.02",
    "algo.batch_size=4",
    "algo.micro_batch_size=2",
    "algo.max_seq_len=128",
)


def test_sft_replay_last_window_trains_and_writes_all_artifacts(
    init_adapter_dir: Path, run_entrypoint: Callable[..., DictConfig]
) -> None:
    _write_source_rollouts("src_run")
    cfg = run_entrypoint(
        run_sft_replay,
        *SFT_OVERRIDES,
        "algo.mode=last_window",
        "algo.window_steps=2",
        "algo.epochs=5",
        "exp_name=sft_window",
    )
    paths = RunPaths.from_config(cfg)

    assert paths.done_file.read_text() == "ok\n"
    assert paths.config_resolved_file.exists()
    # step_0 is a byte-for-byte copy of the offline A_0
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        assert (paths.step0_dir / name).read_bytes() == (init_adapter_dir / name).read_bytes()

    # 2 step files * 8 rollouts = 16 records -> 4 macro-batches of 4, for 5 epochs
    metrics = read_jsonl(paths.metrics_file)
    assert [m["step"] for m in metrics] == list(range(1, 21))
    assert [m["epoch"] for m in metrics] == [e for e in range(5) for _ in range(4)]
    assert all(list(m) == ["step", "n_rollouts", "sft_loss", "grad_norm", "epoch"] for m in metrics)
    assert all(m["n_rollouts"] == 4 for m in metrics)
    losses = [m["sft_loss"] for m in metrics]
    assert all(np.isfinite(losses))
    assert all(np.isfinite([m["grad_norm"] for m in metrics]))
    assert all(m["grad_norm"] > 0 for m in metrics)  # gradients reach the LoRA weights
    # The adapter actually learns the replayed completions: loss falls every epoch, starting
    # from ~ln(vocab) (a randomly initialised model is uniform over its vocabulary)
    epoch_losses = [float(np.mean(losses[i : i + 4])) for i in range(0, 20, 4)]
    assert epoch_losses == sorted(epoch_losses, reverse=True)
    assert epoch_losses[-1] < epoch_losses[0] - 0.05

    final = AdapterPaths(root=paths.final_ckpt_dir)
    assert final.is_complete()
    saved = AdapterConfig.model_validate(read_json(final.config_file))
    assert (saved.r, saved.lora_alpha) == (RANK, 32)
    assert sorted(saved.target_modules) == sorted(EXPECTED_TARGETS)
    trained, initial = _lora_tensors(paths.final_ckpt_dir), _lora_tensors(init_adapter_dir)
    assert trained.keys() == initial.keys()
    assert not any("lm_head" in k or "embed_tokens" in k for k in trained)
    b_keys = [k for k in trained if ".lora_B." in k]
    assert all(trained[k].any() for k in b_keys)  # every B moved away from zero
    assert any(not np.array_equal(trained[k], initial[k]) for k in trained if ".lora_A." in k)

    # LoRA geometry telemetry for the final checkpoint, one row per (layer, module)
    stats = read_jsonl(paths.lora_stats_file)
    assert len(stats) == len(EXPECTED_TARGETS) * N_LAYERS
    assert {s["step"] for s in stats} == {20}
    assert {s["module"] for s in stats} == set(EXPECTED_TARGETS)
    assert {s["layer"] for s in stats} == set(range(N_LAYERS))
    assert all(s["rank"] == RANK and s["alpha"] == 32.0 for s in stats)
    assert all(s["norm_B"] > 0 and s["norm_BA"] > 0 for s in stats)
    assert all(0.0 <= s["subspace_overlap_A0"] <= 1.0 for s in stats)


def test_sft_replay_chrono_does_one_update_per_rl_step_and_saves_milestones(
    init_adapter_dir: Path, run_entrypoint: Callable[..., DictConfig]
) -> None:
    _write_source_rollouts("src_run", n_steps=3)
    cfg = run_entrypoint(
        run_sft_replay,
        *SFT_OVERRIDES,
        "algo.mode=chrono",
        "task.milestone_steps=[0,2,3]",
        "exp_name=sft_chrono",
    )
    paths = RunPaths.from_config(cfg)

    metrics = read_jsonl(paths.metrics_file)
    assert [m["step"] for m in metrics] == [1, 2, 3]  # strictly one update per archived RL batch
    assert all(m["n_rollouts"] == 8 for m in metrics)
    assert all("epoch" not in m for m in metrics)

    assert AdapterPaths(root=paths.step_ckpt_dir(2)).is_complete()
    assert AdapterPaths(root=paths.step_ckpt_dir(3)).is_complete()
    assert not paths.step_ckpt_dir(1).exists()
    assert AdapterPaths(root=paths.final_ckpt_dir).is_complete()
    assert sorted({s["step"] for s in read_jsonl(paths.lora_stats_file)}) == [2, 3]
    # The final adapter is the step-3 milestone; step 2 is an earlier, different state
    step2, step3, final = (
        _lora_tensors(d)
        for d in (paths.step_ckpt_dir(2), paths.step_ckpt_dir(3), paths.final_ckpt_dir)
    )
    assert all(np.array_equal(step3[k], final[k]) for k in final)
    assert any(not np.array_equal(step2[k], step3[k]) for k in final)
    assert paths.done_file.exists()


def test_sft_replay_positive_only_filter_and_prompt_restoration(
    init_adapter_dir: Path, run_entrypoint: Callable[..., DictConfig]
) -> None:
    _write_source_rollouts("src_run", n_steps=1)
    train_file = Path("data/processed/train.parquet")
    train_file.parent.mkdir(parents=True)
    pd.DataFrame(
        [{"prompt_text": render_prompt(q, task="kk", template="qwen_math")} for q in QUESTIONS]
    ).to_parquet(train_file, index=False)

    cfg = run_entrypoint(
        run_sft_replay,
        *SFT_OVERRIDES,
        "algo.mode=last_batch",
        "algo.epochs=1",
        "algo.filter_positive_only=true",
        f"task.train_file={train_file}",
        "exp_name=sft_positive",
    )
    metrics = read_jsonl(RunPaths.from_config(cfg).metrics_file)
    # 8 archived rollouts, 4 of them correct -> a single macro-batch of 4
    assert [(m["step"], m["n_rollouts"]) for m in metrics] == [(1, 4)]


def test_sft_replay_fails_loudly_without_source_rollouts(
    init_adapter_dir: Path, run_entrypoint: Callable[..., DictConfig]
) -> None:
    with pytest.raises(FileNotFoundError, match="No rollout JSONL files"):
        run_entrypoint(run_sft_replay, *SFT_OVERRIDES, "exp_name=sft_missing")
    assert not RunPaths(root=Path("runs") / "sft_missing").done_file.exists()


def test_sft_replay_rerun_clears_stale_lora_stats_and_done(
    init_adapter_dir: Path, run_entrypoint: Callable[..., DictConfig]
) -> None:
    _write_source_rollouts("src_run", n_steps=1)
    paths = RunPaths(root=Path("runs") / "sft_rerun")
    paths.root.mkdir(parents=True, exist_ok=True)
    # Seed stale lora_stats.jsonl at step=2 (the exact step this 1-epoch rerun will finish at)
    write_jsonl(
        paths.lora_stats_file, [{"step": 2, "layer": 0, "module": "q_proj", "norm_B": 999.0}]
    )
    paths.done_file.write_text("stale\n")

    run_entrypoint(
        run_sft_replay,
        *SFT_OVERRIDES,
        "algo.mode=last_batch",
        "algo.epochs=1",
        "exp_name=sft_rerun",
    )
    stats = read_jsonl(paths.lora_stats_file)
    assert len(stats) == len(EXPECTED_TARGETS) * N_LAYERS
    assert all(s["norm_B"] < 999.0 for s in stats)
    assert paths.done_file.read_text() == "ok\n"


# ---------------------------------------------------------------------------
# White-box SVD tracks (PyTorch path + --with-readout) & PEFT reload
# ---------------------------------------------------------------------------
def test_svd_tracks_torch_readout_and_peft_reload(
    init_adapter_dir: Path,
    tiny_model_dir: Path,
    run_entrypoint: Callable[..., DictConfig],
) -> None:
    import peft

    from rlvr_analysis.autopsy.svd_tracks import analyze_svd_trajectory, compute_lora_qr_svd
    from rlvr_analysis.config import WorkspacePaths
    from rlvr_analysis.constants import SvdBridgeVariant
    from rlvr_analysis.eval.eval_svd_bridge import build_modified_lora_adapter
    from rlvr_analysis.schemas import (
        ChatMessage,
        DatasetRow,
        KKExtraInfo,
        RewardModelSpec,
        dataset_frame,
    )

    # 1. Exact PyTorch thin-QR SVD check against dense torch.linalg.svd
    torch.manual_seed(123)
    b_t = torch.randn(32, RANK, dtype=torch.float32)
    a_t = torch.randn(RANK, 24, dtype=torch.float32)
    scale = 32.0 / RANK
    u_t, s_t, v_t = compute_lora_qr_svd(b_t, a_t, scale)
    u_ref, s_ref, vh_ref = torch.linalg.svd(scale * (b_t @ a_t), full_matrices=False)
    assert float(torch.linalg.norm(s_t - s_ref[:RANK]) / torch.linalg.norm(s_ref[:RANK])) < 1e-5
    outer_qr = s_t[0] * torch.outer(u_t[:, 0], v_t[:, 0])
    outer_ref = s_ref[0] * torch.outer(u_ref[:, 0], vh_ref[0, :])
    assert float(torch.linalg.norm(outer_qr - outer_ref) / torch.linalg.norm(outer_ref)) < 1e-5

    # 2. Train a 2-milestone SFT run on the tiny Qwen3 model to get real PEFT checkpoints
    _write_source_rollouts("src_run", n_steps=3)
    cfg = run_entrypoint(
        run_sft_replay,
        *SFT_OVERRIDES,
        "algo.mode=chrono",
        "task.milestone_steps=[0,2,3]",
        "exp_name=svd_readout_run",
    )
    paths = RunPaths.from_config(cfg)
    ws = WorkspacePaths.from_config(cfg)

    # 3. Build a tiny val.parquet + matching n=8 eval rollouts for firing-by-stratum join
    val_rows = [
        DatasetRow(
            data_source="kk",
            prompt=[ChatMessage(role="user", content=q)],
            prompt_text=render_prompt(q, task="kk", template="qwen_math"),
            ability="logic",
            reward_model=RewardModelSpec(ground_truth='{"Alice": "knight", "Bob": "knave"}'),
            extra_info=KKExtraInfo(
                prompt_id=f"kk_val_{idx:04d}",
                split="val",
                difficulty="n=2",
                n_people=2,
                signature=f"sig_{idx}",
                question=q,
            ),
        )
        for idx, q in enumerate(QUESTIONS)
    ]
    val_file = Path("data/processed/tiny_val.parquet")
    val_file.parent.mkdir(parents=True, exist_ok=True)
    dataset_frame(val_rows).to_parquet(val_file, index=False)

    eval_dir = ws.evals_dir / "kk_svd_readout_run_step_3_n8"
    eval_rollouts = []
    for idx, row in enumerate(val_rows):
        n_correct = 6 if idx < 2 else 0  # 2 routine_solved, 2 zero_hit_0of8
        for s_idx in range(8):
            eval_rollouts.append(
                {
                    "prompt_id": row.extra_info.prompt_id,
                    "sample_idx": s_idx,
                    "reward": 1.0 if s_idx < n_correct else 0.0,
                }
            )
    write_jsonl(eval_dir / "rollouts.jsonl", eval_rollouts)

    # 4. Run analyze_svd_trajectory with real frozen-lm_head logit-lens & forward pre-hooks
    svd_rows, summary = analyze_svd_trajectory(
        paths.root,
        with_readout=True,
        hf_model_path=str(tiny_model_dir),
        val_file=val_file,
        ws=ws,
        max_readout_prompts=4,
    )
    assert len(svd_rows) == 2 * len(EXPECTED_TARGETS) * N_LAYERS
    assert summary["steps"] == [2, 3]
    assert summary["readout"]["enabled"] is True
    assert summary["readout"]["hidden_state_source"] == "base_model"
    assert summary["readout"]["final_norm_gain_folded"] is True
    assert summary["readout"]["eval_rollouts_file"] == str(eval_dir / "rollouts.jsonl")
    assert summary["readout"]["n_prompts"] == 4
    assert summary["readout"]["n_matched_pass8_prompts"] == 4
    firing = summary["readout"]["firing_by_stratum"]
    assert set(firing.keys()) == {"routine_solved", "zero_hit_0of8"}
    for stats_map in firing.values():
        assert stats_map["track1_abs_vh"] > 0.0
        assert stats_map["track2_abs_vh"] > 0.0

    md_text = paths.logit_lens_tracks_file.read_text(encoding="utf-8")
    assert "Promoted:" in md_text
    assert "Suppressed:" in md_text
    assert "`o_proj`" in md_text
    assert "`down_proj`" in md_text
    assert "unadapted base model" in md_text
    assert "Prompt Firing Magnitude" in md_text

    # 4b. Mismatched hidden dimension in --with-readout fails loudly instead of silent skip
    from rlvr_analysis.autopsy.svd_tracks import run_logit_lens_and_prompt_readout

    bad_svd = {
        "base_model.model.model.layers.0.mlp.down_proj": (
            np.ones((999, 2), dtype=np.float32),
            np.ones((2,), dtype=np.float32),
            np.ones((64, 2), dtype=np.float32),
        )
    }
    with pytest.raises(ValueError, match="Hidden-size mismatch"):
        run_logit_lens_and_prompt_readout(
            final_svd=bad_svd,
            hf_model_path=str(tiny_model_dir),
            val_file=val_file,
            run_name="svd_readout_run",
            ws=ws,
            max_prompts=2,
        )

    # 4c. Over-length prompts fail loudly instead of right-truncating away the assistant turn
    good_svd = {
        "base_model.model.model.layers.0.mlp.down_proj": (
            np.ones((32, 2), dtype=np.float32),
            np.ones((2,), dtype=np.float32),
            np.ones((64, 2), dtype=np.float32),
        )
    }
    with pytest.raises(ValueError, match="over the readout limit of 3"):
        run_logit_lens_and_prompt_readout(
            final_svd=good_svd,
            hf_model_path=str(tiny_model_dir),
            val_file=val_file,
            run_name="svd_readout_run",
            ws=ws,
            max_prompts=2,
            max_prompt_tokens=3,
        )

    # 5. Materialize surgical mute_track1_mid BF16 adapter & reload into real PeftModel
    mod_dir = Path("runs/mod_mute_mid")
    build_modified_lora_adapter(
        paths.final_ckpt_dir,
        mod_dir,
        variant=SvdBridgeVariant.MUTE_TRACK1_MID,
        mid_band=(1, 1),
    )
    base_model = transformers.AutoModelForCausalLM.from_pretrained(tiny_model_dir)
    peft_model = peft.PeftModel.from_pretrained(base_model, mod_dir)
    peft_model.eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(tiny_model_dir)
    enc = tokenizer(val_rows[0].prompt_text, return_tensors="pt")
    with torch.no_grad():
        out = peft_model(**enc)
    assert out.logits.shape[:2] == enc["input_ids"].shape
    assert torch.isfinite(out.logits).all()


def test_adamw_path_decay_lora_a_invariants() -> None:
    """Verify zero-grad invariance, A_0 dissolution, bounded equilibrium norm, and untouched B."""
    from rlvr_analysis.train.optimizers import AdamWPathDecayLoraA

    torch.manual_seed(0)
    lora_a = torch.nn.Parameter(torch.randn(4, 512) * 0.02)
    lora_b = torch.nn.Parameter(torch.zeros(512, 4))
    a0 = lora_a.detach().clone()
    a0_norms = a0.norm(dim=1)

    opt = AdamWPathDecayLoraA([lora_a, lora_b], lr=1e-2, lora_a_target_rel_norm=1.0)
    assert opt.num_lora_a_params == 1

    b_ref = torch.nn.Parameter(torch.zeros(512, 4))
    opt_b_ref = torch.optim.AdamW([b_ref], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0)

    # 1. Zero-grad / quiet steps cause ZERO decay on lora_A
    lora_a.grad = torch.zeros_like(lora_a)
    lora_b.grad = torch.zeros_like(lora_b)
    b_ref.grad = torch.zeros_like(b_ref)
    for _ in range(10):
        opt.step()
        opt_b_ref.step()
    torch.testing.assert_close(lora_a.detach(), a0)

    # 2. Orthogonal constant-direction updates dissolve A_0 and saturate row norm at c_target = ||a0||
    # Construct unit direction strictly orthogonal to all rows of a0
    q_a0, _ = torch.linalg.qr(a0.T, mode="reduced")
    raw_dir = torch.randn(512)
    raw_dir = raw_dir - q_a0 @ (q_a0.T @ raw_dir)
    unit_dir = raw_dir / raw_dir.norm()

    for _ in range(60):
        lora_a.grad = -unit_dir.unsqueeze(0).expand_as(lora_a).clone()
        b_grad = torch.ones_like(lora_b) * 0.1
        lora_b.grad = b_grad.clone()
        b_ref.grad = b_grad.clone()
        opt.step()
        opt_b_ref.step()

    # lora_B must be bitwise identical to plain AdamW (zero decay on B)
    torch.testing.assert_close(lora_b.detach(), b_ref.detach())

    # Projection onto A_0 must have dissolved dramatically while row norms stay bounded by ||a0||
    a_final = lora_a.detach()
    proj_a0 = (a_final * a0).sum(dim=1) / (a0_norms**2)
    assert float(proj_a0.abs().max()) < 0.05
    assert float((a_final.norm(dim=1) / a0_norms).max()) <= 1.05

    # 3. Flattened 1D params (e.g. misconfigured FSDP1) must fail loudly instead of silent no-op
    flat = torch.nn.Parameter(torch.randn(4 * 512))
    with pytest.raises(RuntimeError, match="matched 0 2D lora_A"):
        AdamWPathDecayLoraA([flat], lr=1e-4)


def test_adamw_scaffold_decay_a0_only_invariants() -> None:
    """Verify A_0-only scaffolding decay melts A_0 while leaving Delta_A and B 100% un-decayed."""
    from rlvr_analysis.constants import LoraADecayMode
    from rlvr_analysis.train.optimizers import AdamWPathDecayLoraA

    torch.manual_seed(1)
    lora_a = torch.nn.Parameter(torch.randn(4, 512) * 0.02)
    lora_b = torch.nn.Parameter(torch.zeros(512, 4))
    a0 = lora_a.detach().clone()
    a0_norms = a0.norm(dim=1, keepdim=True)

    # Twin plain AdamW reference receiving the exact same gradients on A and B
    a_ref = torch.nn.Parameter(a0.clone())
    b_ref = torch.nn.Parameter(torch.zeros(512, 4))

    opt = AdamWPathDecayLoraA(
        [lora_a, lora_b],
        lr=1e-3,
        lora_a_target_rel_norm=0.2,
        lora_a_decay_mode=LoraADecayMode.A0_ONLY,
    )
    assert opt.decay_mode is LoraADecayMode.A0_ONLY
    opt_ref = torch.optim.AdamW([a_ref, b_ref], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0)

    # 1. Zero-grad steps cause ZERO decay on A_0
    lora_a.grad = torch.zeros_like(lora_a)
    lora_b.grad = torch.zeros_like(lora_b)
    a_ref.grad = torch.zeros_like(a_ref)
    b_ref.grad = torch.zeros_like(b_ref)
    for _ in range(5):
        opt.step()
        opt_ref.step()
    torch.testing.assert_close(lora_a.detach(), a0)
    torch.testing.assert_close(opt.state[lora_a]["lora_a_alpha"], torch.ones_like(a0_norms))

    # 2. Orthogonal gradients: A_0 melts away while Delta_A matches plain AdamW identically
    q_a0, _ = torch.linalg.qr(a0.T, mode="reduced")
    raw_dir = torch.randn(512)
    raw_dir = raw_dir - q_a0 @ (q_a0.T @ raw_dir)
    unit_dir = raw_dir / raw_dir.norm()

    for step_idx in range(40):
        g_a = -(1.0 + 0.05 * step_idx) * unit_dir.unsqueeze(0).expand_as(lora_a)
        g_b = torch.ones_like(lora_b) * 0.1
        lora_a.grad = g_a.clone()
        a_ref.grad = g_a.clone()
        lora_b.grad = g_b.clone()
        b_ref.grad = g_b.clone()
        opt.step()
        opt_ref.step()

    # Exact telescoping identity: a_T == alpha_T * a_0 + (a_ref_T - a_0) (zero forgetting of Delta_A!)
    alpha_final = opt.state[lora_a]["lora_a_alpha"]
    delta_a_plain = a_ref.detach() - a0
    expected_a = alpha_final * a0 + delta_a_plain
    torch.testing.assert_close(lora_a.detach(), expected_a, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lora_b.detach(), b_ref.detach())

    # Scaffolding alpha must have melted substantially (< 5% remaining) and match exact closed form
    assert float(alpha_final.max()) < 0.05
    scaffolding_proj = ((lora_a.detach() - delta_a_plain) * a0).sum(dim=1, keepdim=True) / (
        a0_norms**2
    )
    torch.testing.assert_close(scaffolding_proj, alpha_final, atol=1e-5, rtol=1e-5)


def test_adamw_spectral_cap_lora_b_invariants(tmp_path: Path) -> None:
    """Verify exact QR-SVD norm, below-cap no-op, B-only direction-preserving cap, and W_0 JSON checks."""
    from rlvr_analysis.train.optimizers import (
        AdamWSpectralCapLoraB,
        compute_lora_spectral_norm,
    )

    torch.manual_seed(7)
    # 1. Exact QR-SVD matches dense matrix_norm(scale * B @ A, ord=2) for both r=1 and r=8
    for rank in (1, 8):
        a = torch.randn(rank, 512)
        b = torch.randn(384, rank)
        scale = 32.0 / rank
        dense_s1 = float(torch.linalg.matrix_norm(scale * (b @ a), ord=2).item())
        fast_s1 = compute_lora_spectral_norm(a, b, scale)
        assert fast_s1 == pytest.approx(dense_s1, rel=1e-5, abs=1e-5)

    # 2. Below-cap no-op + above-cap B-only scaling preserving exact Delta_W direction & untouched A
    a_init = torch.randn(8, 512) * 0.02
    a_cap = torch.nn.Parameter(a_init.clone())
    b_cap = torch.nn.Parameter(torch.zeros(384, 8))
    a_ref = torch.nn.Parameter(a_init.clone())
    b_ref = torch.nn.Parameter(torch.zeros(384, 8))

    w0_json = tmp_path / "w0_sigma1.json"
    w0_json.write_text(
        json.dumps(
            {
                "model": "tiny",
                "per_layer": {
                    "down_proj": {
                        "0": {"sigma1": 10.0, "fro": 50.0, "shape": [384, 512]},
                    }
                },
            }
        )
    )
    # cap = 0.02 * 10.0 = 0.20, scale = 32 / 8 = 4.0
    opt = AdamWSpectralCapLoraB(
        [a_cap, b_cap],
        lr=1e-3,
        lora_alpha=32.0,
        rel_sigma1_cap=0.02,
        w0_sigma1_path=str(w0_json),
        damp_exp_avg=True,
    )
    opt_ref = torch.optim.AdamW([a_ref, b_ref], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0)
    assert opt.num_lora_pairs == 1
    assert opt.spectral_caps == pytest.approx([0.20])

    # Small first step stays strictly below cap -> bitwise identical to plain AdamW (pure no-op)
    g_a = torch.randn_like(a_cap) * 0.1
    g_b = torch.randn_like(b_cap) * 0.1
    a_cap.grad, b_cap.grad = g_a.clone(), g_b.clone()
    a_ref.grad, b_ref.grad = g_a.clone(), g_b.clone()
    opt.step()
    opt_ref.step()
    assert opt.last_cap_stats["capped_count"] == 0
    torch.testing.assert_close(a_cap.detach(), a_ref.detach())
    torch.testing.assert_close(b_cap.detach(), b_ref.detach())

    # Push strongly with coherent gradients so unconstrained sigma_1 far exceeds 0.20
    u_dir = torch.randn(384, 1)
    v_dir = torch.randn(1, 512)
    for _ in range(40):
        g_a_big = -torch.ones(8, 1) @ v_dir
        g_b_big = -u_dir @ torch.ones(1, 8)
        a_cap.grad, b_cap.grad = g_a_big.clone(), g_b_big.clone()
        a_ref.grad, b_ref.grad = g_a_big.clone(), g_b_big.clone()
        opt.step()
        opt_ref.step()

    # Unconstrained reference blew way past 0.20; capped run stayed strictly <= 0.20
    s1_ref = compute_lora_spectral_norm(a_ref, b_ref, scale=4.0)
    s1_cap = compute_lora_spectral_norm(a_cap, b_cap, scale=4.0)
    assert s1_ref > 1.0
    assert s1_cap == pytest.approx(0.20, rel=1e-5, abs=1e-5)
    assert opt.last_cap_stats["capped_count"] == 1
    assert float(opt.last_cap_stats["min_gamma"]) < 1.0

    # A is completely untouched by the B-only cap (identical to plain AdamW!)
    torch.testing.assert_close(a_cap.detach(), a_ref.detach())

    # Direction of B @ A is preserved (scalar B scaling keeps >0.999 alignment over 40 steps,
    # even with Step-1 random noise damped relative to the coherent Steps 2..41 signal)
    dw_cap = (4.0 * (b_cap.detach() @ a_cap.detach())).reshape(-1)
    dw_ref = (4.0 * (b_ref.detach() @ a_ref.detach())).reshape(-1)
    cos_dir = float(torch.nn.functional.cosine_similarity(dw_cap, dw_ref, dim=0).item())
    assert cos_dir > 0.999

    # 3. Shape mismatch or flattened 1D FSDP tensors must fail loudly
    bad_json = tmp_path / "bad_w0.json"
    bad_json.write_text(
        json.dumps({"per_layer": {"down_proj": {"0": {"sigma1": 10.0, "shape": [512, 384]}}}})
    )
    with pytest.raises(RuntimeError, match="shape mismatch"):
        AdamWSpectralCapLoraB(
            [torch.nn.Parameter(torch.randn(8, 512)), torch.nn.Parameter(torch.zeros(384, 8))],
            rel_sigma1_cap=0.02,
            w0_sigma1_path=str(bad_json),
        )
    with pytest.raises(RuntimeError, match="even nonzero list"):
        AdamWSpectralCapLoraB([torch.nn.Parameter(torch.randn(8 * 512))], abs_sigma1_cap=0.2)


def test_adamw_spectral_cap_matches_real_peft_qwen3_order(
    tiny_model_dir: Path, tmp_path: Path
) -> None:
    """Verify PEFT Qwen3 parameter iteration order matches CANONICAL_LORA_MODULE_ORDER 1-to-1."""
    from peft import LoraConfig, get_peft_model

    from rlvr_analysis.train.optimizers import AdamWSpectralCapLoraB

    base = transformers.AutoModelForCausalLM.from_pretrained(tiny_model_dir)
    per_layer: dict[str, dict[str, dict[str, object]]] = {}
    for layer_idx, layer in enumerate(base.model.layers):
        for mod_name, linear in [
            ("q_proj", layer.self_attn.q_proj),
            ("k_proj", layer.self_attn.k_proj),
            ("v_proj", layer.self_attn.v_proj),
            ("o_proj", layer.self_attn.o_proj),
            ("gate_proj", layer.mlp.gate_proj),
            ("up_proj", layer.mlp.up_proj),
            ("down_proj", layer.mlp.down_proj),
        ]:
            s1 = float(torch.linalg.matrix_norm(linear.weight.detach().float(), ord=2).item())
            per_layer.setdefault(mod_name, {})[str(layer_idx)] = {
                "sigma1": s1,
                "shape": list(linear.weight.shape),
            }

    w0_json = tmp_path / "tiny_qwen3_sigma1.json"
    w0_json.write_text(json.dumps({"model": "tiny_qwen3", "per_layer": per_layer}))

    peft_model = get_peft_model(
        base,
        LoraConfig(r=RANK, lora_alpha=32, target_modules=EXPECTED_TARGETS, bias="none"),
    )
    opt = AdamWSpectralCapLoraB(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=1e-4,
        lora_alpha=32.0,
        rel_sigma1_cap=0.02,
        w0_sigma1_path=str(w0_json),
        min_lora_dim=16,
    )
    assert opt.num_lora_pairs == N_LAYERS * len(EXPECTED_TARGETS)


def test_init_lora_geora_preserves_function_and_matches_eqs(
    run_entrypoint: Callable[..., DictConfig],
    tiny_model_dir: Path,
    tmp_path: Path,
) -> None:
    """Verify GeoRA Eqs. 1-8: nonzero (A_Geo, B_Geo), exact W_res + (alpha/r) B A == W, frozen lm_head."""
    from peft import PeftModel

    res_dir = tmp_path / "geora_base"
    adapter_dir = tmp_path / "geora_adapter"
    cfg = run_entrypoint(
        init_lora,
        "lora.init_mode=geora",
        "+lora.geora_rho=0.2",
        f"+lora.geora_base_model_dir={res_dir}",
        f"lora.init_adapter_dir={adapter_dir}",
    )
    assert AdapterPaths(root=adapter_dir).is_complete()
    assert (res_dir / "config.json").is_file()

    orig_model = transformers.AutoModelForCausalLM.from_pretrained(tiny_model_dir)
    res_model = transformers.AutoModelForCausalLM.from_pretrained(res_dir)
    peft_model = PeftModel.from_pretrained(res_model, adapter_dir)

    # 1. lm_head and embed_tokens remain bitwise untouched
    torch.testing.assert_close(orig_model.lm_head.weight, res_model.lm_head.weight)
    torch.testing.assert_close(
        orig_model.model.embed_tokens.weight, res_model.model.embed_tokens.weight
    )

    # 2. Function-preserving initialization: logits(W_res + (alpha/r) B_Geo A_Geo) == logits(W)
    inp = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    orig_model.eval()
    peft_model.eval()
    with torch.no_grad():
        logits_orig = orig_model(input_ids=inp).logits
        logits_geora = peft_model(input_ids=inp).logits
    torch.testing.assert_close(logits_geora, logits_orig, atol=1e-4, rtol=1e-4)

    # 3. Both A_Geo and B_Geo are nonzero and W_res actually differs from W_0
    tensors = _lora_tensors(adapter_dir)
    a_norms = [float(np.linalg.norm(v)) for k, v in tensors.items() if "lora_A" in k]
    b_norms = [float(np.linalg.norm(v)) for k, v in tensors.items() if "lora_B" in k]
    assert len(a_norms) == N_LAYERS * len(EXPECTED_TARGETS)
    assert min(a_norms) > 1e-4
    assert min(b_norms) > 1e-4
    assert not torch.allclose(
        orig_model.model.layers[0].mlp.down_proj.weight,
        res_model.model.layers[0].mlp.down_proj.weight,
    )
    assert read_json(AdapterPaths(root=adapter_dir).init_meta_file)["init_mode"] == "geora"
    assert float(cfg.lora.geora_rho) == pytest.approx(0.2)
