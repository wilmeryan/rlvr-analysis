"""Lightweight CPU-friendly telemetry for LoRA weight geometry, live checkpoint pruning, and rollout metrics.

Designed with zero heavy GPU dependencies (reads BF16/F16/F32 `.safetensors` directly via `struct` + `numpy`)
so all telemetry and pruning paths are fast and 100% unit-testable on CPU before renting GPUs.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from rlvr_analysis.config import (
    AdapterPaths,
    RunPaths,
    list_verl_step_dirs,
    verl_adapter_dir,
    verl_hf_model_dir,
)
from rlvr_analysis.constants import (
    ATTN_LORA_MODULES,
    LOG_STEP_PATTERN,
    MLP_LORA_MODULES,
    MODEL_CONFIG_FILENAME,
    TEXT_ENCODING,
    UNKNOWN_LABEL,
    UNTAGGED_WRONG_LABEL,
    VERL_GLOBAL_STEP_PREFIX,
    VERL_LATEST_CKPT_FILENAME,
    WANDB_EVAL_TABLE_KEY,
    WANDB_RESUME_ALLOW,
    FailureMode,
    LogScalar,
    LoraMaskKind,
    LoraMatrix,
    SafetensorsDtype,
    is_pass,
    kk_difficulty_label,
)
from rlvr_analysis.io_utils import (
    JsonRow,
    iter_jsonl,
    list_rollout_files,
    read_json,
    read_jsonl,
    rollout_file_step,
    write_jsonl,
)
from rlvr_analysis.schemas import (
    EVAL_TABLE_COLUMNS,
    AdapterConfig,
    EvalTableRow,
    LoraDiffRow,
    LoraMaskSummary,
    LoraModuleStats,
    RolloutKey,
    StepMetrics,
    estimate_token_len,
    rollout_completion,
    rollout_completion_len,
    rollout_prompt,
    rollout_score,
    rollout_step,
)

_LORA_KEY_RE = re.compile(r"^(?P<prefix>.+?)\.lora_(?P<ab>[AB])(?:\.[^.]+)?\.weight$")
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(?P<layer>\d+)(?:\.|$)")
_KK_N_RE = re.compile(r"You meet (\d+) inhabitants:", flags=re.IGNORECASE)
_LOG_STEP_RE = re.compile(LOG_STEP_PATTERN, flags=re.IGNORECASE)
_LOG_KV_RE = re.compile(
    r"([A-Za-z0-9_./-]+)\s*[:=]\s*"
    r"(?:(?:np\.(?:float(?:16|32|64)|int(?:32|64))|torch\.tensor|tensor)\(\s*)?"
    r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
)

_SAFETENSORS_HEADER_LEN_FORMAT = "<Q"
_SAFETENSORS_HEADER_LEN_BYTES = 8
_SAFETENSORS_METADATA_KEY = "__metadata__"
_NO_LAYER = -1
_NORM_EPS = 1e-12
_LAYER_RANGE_SEP = ":"

# `verl` console metric names (matched exactly or as a `/`-suffix) -> canonical `metrics.jsonl` scalar.
# Note: `actor/ppo_kl` is learner update KL (pi_old || pi_theta), NOT sampler-vs-learner KL.
_LOG_KEY_ALIASES: dict[str, LogScalar] = {
    "rollout_corr/kl": LogScalar.KL_SAMPLER_LEARNER,
    "rollout_is/kl": LogScalar.KL_SAMPLER_LEARNER,
    "rollout/kl": LogScalar.KL_SAMPLER_LEARNER,
    LogScalar.KL_SAMPLER_LEARNER.value: LogScalar.KL_SAMPLER_LEARNER,
    "training/rollout_probs_diff_mean": LogScalar.ROLLOUT_PROBS_DIFF_MEAN,
    LogScalar.ROLLOUT_PROBS_DIFF_MEAN.value: LogScalar.ROLLOUT_PROBS_DIFF_MEAN,
    "actor/ppo_kl": LogScalar.PPO_KL,
    LogScalar.PPO_KL.value: LogScalar.PPO_KL,
    "actor/entropy": LogScalar.ENTROPY,
    "actor/entropy_loss": LogScalar.ENTROPY,
    LogScalar.ENTROPY.value: LogScalar.ENTROPY,
    "actor/grad_norm": LogScalar.GRAD_NORM,
    LogScalar.GRAD_NORM.value: LogScalar.GRAD_NORM,
}

LoraPairs = dict[str, dict[str, np.ndarray]]


class SafetensorsTensorMeta(BaseModel):
    """One tensor entry of a `.safetensors` JSON header."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]


def load_safetensors_as_fp32(path: Path) -> dict[str, np.ndarray]:
    """Read a `.safetensors` file (BF16, F16, F32, or F64) into FP32 NumPy arrays without PyTorch."""
    with path.open("rb") as fh:
        header_size_bytes = fh.read(_SAFETENSORS_HEADER_LEN_BYTES)
        if len(header_size_bytes) != _SAFETENSORS_HEADER_LEN_BYTES:
            raise ValueError(f"Invalid safetensors header in {path}")
        (header_len,) = struct.unpack(_SAFETENSORS_HEADER_LEN_FORMAT, header_size_bytes)
        header = json.loads(fh.read(header_len).decode(TEXT_ENCODING))
        body_start = _SAFETENSORS_HEADER_LEN_BYTES + header_len

        tensors: dict[str, np.ndarray] = {}
        for name, meta in header.items():
            if name == _SAFETENSORS_METADATA_KEY:
                continue
            entry = SafetensorsTensorMeta.model_validate(meta)
            dtype = entry.dtype
            begin, end = entry.data_offsets
            fh.seek(body_start + begin)
            raw = fh.read(end - begin)

            if dtype == SafetensorsDtype.F32:
                arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
            elif dtype == SafetensorsDtype.F16:
                arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
            elif dtype == SafetensorsDtype.BF16:
                u32 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
                arr = u32.view("<f4").copy()
            elif dtype == SafetensorsDtype.F64:
                arr = np.frombuffer(raw, dtype="<f8").astype(np.float32)
            else:
                raise ValueError(f"Unsupported safetensors dtype '{dtype}' for tensor '{name}'")

            tensors[name] = arr.reshape(entry.shape)
    return tensors


def save_safetensors_numpy(
    tensors: dict[str, np.ndarray],
    path: Path,
    dtype: SafetensorsDtype | str = SafetensorsDtype.BF16,
) -> None:
    """Serialize NumPy arrays into `.safetensors` format (used by CPU tests and lightweight tools)."""
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0

    for name in sorted(tensors.keys()):
        arr_f32 = np.asarray(tensors[name], dtype=np.float32)
        if dtype == SafetensorsDtype.BF16:
            u32 = arr_f32.view("<u4")
            rounding = 0x7FFF + ((u32 >> 16) & 1)
            raw = ((u32 + rounding) >> 16).astype("<u2").tobytes()
        elif dtype == SafetensorsDtype.F16:
            raw = arr_f32.astype("<f2").tobytes()
        elif dtype == SafetensorsDtype.F32:
            raw = arr_f32.astype("<f4").tobytes()
        else:
            raise ValueError(f"Unsupported output dtype '{dtype}'")

        end = offset + len(raw)
        header[name] = SafetensorsTensorMeta(
            dtype=str(dtype), shape=arr_f32.shape, data_offsets=(offset, end)
        ).model_dump(mode="json")
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode(TEXT_ENCODING)
    pad_len = (
        _SAFETENSORS_HEADER_LEN_BYTES - (len(header_bytes) % _SAFETENSORS_HEADER_LEN_BYTES)
    ) % _SAFETENSORS_HEADER_LEN_BYTES
    header_bytes += b" " * pad_len

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack(_SAFETENSORS_HEADER_LEN_FORMAT, len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)


def _group_lora_pairs(tensors: dict[str, np.ndarray]) -> LoraPairs:
    pairs: LoraPairs = defaultdict(dict)
    for key, arr in tensors.items():
        m = _LORA_KEY_RE.match(key)
        if m:
            pairs[m.group("prefix")][m.group("ab")] = arr
    return pairs


def _load_lora_pairs(adapter_dir: Path) -> LoraPairs:
    return _group_lora_pairs(load_safetensors_as_fp32(AdapterPaths(root=adapter_dir).weights_file))


def _load_adapter_config(adapter_dir: Path) -> AdapterConfig:
    return AdapterConfig.model_validate(read_json(AdapterPaths(root=adapter_dir).config_file))


def _has_both_matrices(pair: dict[str, np.ndarray]) -> bool:
    return LoraMatrix.A in pair and LoraMatrix.B in pair


def _layer_and_module(prefix: str) -> tuple[int, str]:
    """Split a PEFT tensor-key prefix into `(layer_index, module_name)` (layer `-1` if absent)."""
    layer_m = _LAYER_RE.search(prefix)
    layer = int(layer_m.group("layer")) if layer_m else _NO_LAYER
    return layer, prefix.rsplit(".", 1)[-1]


def compute_lora_step_stats(
    step0_dir: Path,
    stepk_dir: Path,
    step: int,
) -> list[LoraModuleStats]:
    """Compute per-(layer, module) LoRA rotation, norm, and exact low-rank SVD telemetry."""
    cfg_dir = stepk_dir if AdapterPaths(root=stepk_dir).config_file.exists() else step0_dir
    cfg = _load_adapter_config(cfg_dir)

    t0 = _load_lora_pairs(step0_dir)
    tk = _load_lora_pairs(stepk_dir)

    rows: list[LoraModuleStats] = []
    for prefix in sorted(tk.keys()):
        if not _has_both_matrices(tk[prefix]) or prefix not in t0 or LoraMatrix.A not in t0[prefix]:
            continue
        a0 = t0[prefix][LoraMatrix.A]
        ak = tk[prefix][LoraMatrix.A]
        bk = tk[prefix][LoraMatrix.B]
        layer, module = _layer_and_module(prefix)

        norm_a0 = float(np.linalg.norm(a0))
        norm_a = float(np.linalg.norm(ak))
        norm_b = float(np.linalg.norm(bk))
        norm_a_delta = float(np.linalg.norm(ak - a0))
        cos_a_a0 = float(np.sum(ak * a0) / max(norm_a * norm_a0, _NORM_EPS))

        if norm_a0 > 0.0 and norm_a > 0.0:
            q0, _ = np.linalg.qr(a0.T, mode="reduced")
            proj_energy = float(np.sum((q0.T @ ak.T) ** 2))
            subspace_overlap_a0 = min(1.0, max(0.0, proj_energy / max(norm_a * norm_a, _NORM_EPS)))
        else:
            subspace_overlap_a0 = 0.0

        if norm_b > 0.0 and norm_a > 0.0:
            _, r_b = np.linalg.qr(bk, mode="reduced")
            _, r_a = np.linalg.qr(ak.T, mode="reduced")
            s = cfg.scaling * np.linalg.svd(r_b @ r_a.T, compute_uv=False)
            sq_sum = float(np.sum(s * s))
            norm_ba = float(np.sqrt(sq_sum))
            sigma_1 = float(s[0]) if s.size > 0 else 0.0
            stable_rank = float(sq_sum / max(sigma_1 * sigma_1, 1e-24)) if sigma_1 > 0.0 else 0.0
        else:
            norm_ba = 0.0
            sigma_1 = 0.0
            stable_rank = 0.0

        rows.append(
            LoraModuleStats(
                step=int(step),
                layer=layer,
                module=module,
                rank=cfg.r,
                alpha=cfg.lora_alpha,
                norm_B=norm_b,
                norm_A=norm_a,
                norm_A_delta=norm_a_delta,
                cos_A_A0=cos_a_a0,
                subspace_overlap_A0=subspace_overlap_a0,
                norm_BA=norm_ba,
                sigma_1=sigma_1,
                stable_rank=stable_rank,
            )
        )

    rows.sort(key=lambda r: (r.layer, r.module))
    return rows


def _logged_lora_steps(lora_stats_path: Path) -> set[int]:
    logged: set[int] = set()
    if lora_stats_path.exists():
        for row in iter_jsonl(lora_stats_path, skip_invalid=True):
            step = rollout_step(row)
            if step is not None:
                logged.add(step)
    return logged


def append_lora_stats_if_missing(
    lora_stats_path: Path,
    step0_dir: Path,
    stepk_dir: Path,
    step: int,
) -> bool:
    """Append per-module LoRA stats for `step` to `lora_stats.jsonl` if not already logged."""
    if not AdapterPaths(root=step0_dir).has_weights():
        return False
    if not AdapterPaths(root=stepk_dir).has_weights():
        return False
    if int(step) in _logged_lora_steps(lora_stats_path):
        return False

    stats = compute_lora_step_stats(step0_dir=step0_dir, stepk_dir=stepk_dir, step=int(step))
    if not stats:
        return False
    write_jsonl(lora_stats_path, stats, append=True)
    return True


def _is_valid_safetensors_file(path: Path) -> bool:
    """Verify `.safetensors` header JSON and exact body byte length (catches half-written files)."""
    try:
        file_size = path.stat().st_size
        if file_size <= _SAFETENSORS_HEADER_LEN_BYTES:
            return False
        with path.open("rb") as fh:
            raw_len = fh.read(_SAFETENSORS_HEADER_LEN_BYTES)
            if len(raw_len) != _SAFETENSORS_HEADER_LEN_BYTES:
                return False
            (header_len,) = struct.unpack(_SAFETENSORS_HEADER_LEN_FORMAT, raw_len)
            if header_len <= 0 or _SAFETENSORS_HEADER_LEN_BYTES + header_len > file_size:
                return False
            header = json.loads(fh.read(header_len).decode(TEXT_ENCODING))
    except (OSError, UnicodeDecodeError, ValueError, struct.error):
        return False
    if not isinstance(header, dict):
        return False
    max_end = 0
    for key, meta in header.items():
        if key == _SAFETENSORS_METADATA_KEY:
            continue
        if not isinstance(meta, dict):
            return False
        offsets = meta.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            return False
        try:
            begin, end = int(offsets[0]), int(offsets[1])
        except (TypeError, ValueError):
            return False
        if begin < 0 or end < begin:
            return False
        max_end = max(max_end, end)
    return max_end > 0 and file_size == _SAFETENSORS_HEADER_LEN_BYTES + header_len + max_end


def _is_complete_adapter_dir(adapter_dir: Path) -> bool:
    """True when `adapter_config.json` is valid JSON and `adapter_model.safetensors` is byte-complete."""
    adapter = AdapterPaths(root=adapter_dir)
    if not adapter.is_complete():
        return False
    try:
        cfg_obj = read_json(adapter.config_file)
    except (OSError, ValueError):
        return False
    if not isinstance(cfg_obj, dict):
        return False
    return _is_valid_safetensors_file(adapter.weights_file)


_HF_INDEX_FILENAME = "model.safetensors.index.json"


def _is_complete_hf_model_dir(hf_dir: Path) -> bool:
    """True when `config.json` and all expected `.safetensors` shards are byte-complete."""
    cfg_file = hf_dir / MODEL_CONFIG_FILENAME
    if not cfg_file.exists():
        return False
    try:
        cfg_obj = read_json(cfg_file)
    except (OSError, ValueError):
        return False
    if not isinstance(cfg_obj, dict):
        return False

    index_file = hf_dir / _HF_INDEX_FILENAME
    if index_file.exists():
        try:
            index_obj = read_json(index_file)
        except (OSError, ValueError):
            return False
        weight_map = index_obj.get("weight_map") if isinstance(index_obj, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            return False
        shard_paths = [hf_dir / name for name in sorted({str(v) for v in weight_map.values()})]
    else:
        shard_paths = sorted(hf_dir.glob("*.safetensors"))

    return bool(shard_paths) and all(
        p.exists() and _is_valid_safetensors_file(p) for p in shard_paths
    )


def _link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _atomic_copy_dir(src: Path, dst: Path, *, hardlink: bool = False) -> None:
    """Copy (or hardlink) `src` into `dst` via a sibling temp directory."""
    tmp_dst = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    if tmp_dst.exists():
        shutil.rmtree(tmp_dst, ignore_errors=True)
    try:
        copy_fn = _link_or_copy if hardlink else shutil.copy2
        shutil.copytree(src, tmp_dst, copy_function=copy_fn)
        os.replace(tmp_dst, dst)
    except Exception:
        shutil.rmtree(tmp_dst, ignore_errors=True)
        raise


def _read_committed_verl_step(ckpt_dir: Path) -> int | None:
    """Read `verl`'s atomic `latest_checkpointed_iteration.txt` marker if valid and present."""
    marker = ckpt_dir / VERL_LATEST_CKPT_FILENAME
    if not marker.exists():
        return None
    try:
        step = int(marker.read_text(encoding=TEXT_ENCODING).strip())
    except (OSError, ValueError):
        return None
    return step if (ckpt_dir / f"{VERL_GLOBAL_STEP_PREFIX}{step}").is_dir() else None


def archive_and_prune_checkpoints(
    ckpt_dir: Path,
    milestone_steps: set[int],
    lora_stats_path: Path | None = None,
    is_final: bool = False,
    require_verl_marker: bool = False,
) -> list[int]:
    """Archive milestone PEFT adapters, log LoRA stats, and bound FSDP/optimizer disk usage.

    Never deletes an older `global_step_<k>` while a newer `global_step_<m>` is still being
    written: when `verl`'s `latest_checkpointed_iteration.txt` is present, only steps strictly
    below that committed step are pruned. When `require_verl_marker=True` (used by live `verl`
    polling), nothing is archived or pruned until the marker exists; otherwise, only steps
    strictly below the highest checkpoint with a byte-complete PEFT adapter are pruned.
    """
    if not ckpt_dir.exists():
        return []

    run_paths = RunPaths(root=ckpt_dir.parent)
    step_pairs = list_verl_step_dirs(ckpt_dir)
    if not step_pairs:
        return []

    marker_exists = (ckpt_dir / VERL_LATEST_CKPT_FILENAME).exists()
    if marker_exists:
        safe_step = _read_committed_verl_step(ckpt_dir)
    elif require_verl_marker:
        return []
    else:
        complete_steps = [
            step
            for step, step_dir in step_pairs
            if _is_complete_adapter_dir(verl_adapter_dir(step_dir))
            or _is_complete_hf_model_dir(verl_hf_model_dir(step_dir))
        ]
        safe_step = complete_steps[-1] if complete_steps else None

    if safe_step is None:
        return []

    step0_dir = run_paths.step0_dir
    processed: list[int] = []
    safe_dir: Path | None = None

    for step, step_dir in step_pairs:
        if step > safe_step:
            continue
        if step == safe_step:
            safe_dir = step_dir

        adapter_src = verl_adapter_dir(step_dir)
        hf_src = verl_hf_model_dir(step_dir)
        if _is_complete_adapter_dir(adapter_src):
            if lora_stats_path is not None:
                append_lora_stats_if_missing(lora_stats_path, step0_dir, adapter_src, step)
            if step in milestone_steps:
                dst = run_paths.step_ckpt_dir(step)
                if not dst.exists():
                    _atomic_copy_dir(adapter_src, dst)
        elif _is_complete_hf_model_dir(hf_src) and step in milestone_steps:
            dst = run_paths.step_ckpt_dir(step)
            if not dst.exists():
                _atomic_copy_dir(hf_src, dst, hardlink=True)

        if step < safe_step:
            processed.append(step)
            shutil.rmtree(step_dir, ignore_errors=True)
        elif is_final:
            processed.append(step)

    latest_dir = run_paths.latest_ckpt_dir
    if is_final and safe_dir is not None and safe_dir.exists():
        if latest_dir.is_symlink() or latest_dir.is_file():
            latest_dir.unlink()
        elif latest_dir.exists():
            shutil.rmtree(latest_dir, ignore_errors=True)
        shutil.move(str(safe_dir), str(latest_dir))

    return processed


def parse_verl_train_log(train_log_path: Path) -> dict[int, dict[str, float]]:
    """Extract per-step scalar telemetry (KL, entropy, grad_norm) from `verl` console output."""
    if not train_log_path.exists():
        return {}

    by_step: dict[int, dict[str, float]] = defaultdict(dict)
    with train_log_path.open("r", encoding=TEXT_ENCODING, errors="replace") as fh:
        for line in fh:
            sm = _LOG_STEP_RE.search(line)
            if not sm:
                continue
            step = int(sm.group(1))
            for km in _LOG_KV_RE.finditer(line):
                raw_k, raw_v = km.group(1), km.group(2)
                for suffix, canonical in _LOG_KEY_ALIASES.items():
                    if raw_k == suffix or raw_k.endswith("/" + suffix):
                        try:
                            by_step[step][canonical.value] = round(float(raw_v), 6)
                        except ValueError:
                            continue
    return by_step


def _infer_difficulty(rec: JsonRow, prompt: str) -> str:
    if rec.get(RolloutKey.DIFFICULTY):
        return str(rec[RolloutKey.DIFFICULTY])
    extra = rec.get(RolloutKey.EXTRA_INFO)
    if isinstance(extra, dict) and extra.get(RolloutKey.DIFFICULTY):
        return str(extra[RolloutKey.DIFFICULTY])
    matches = _KK_N_RE.findall(prompt)
    if matches:
        return kk_difficulty_label(int(matches[-1]))
    return UNKNOWN_LABEL


def _mean(values: list[float] | list[int]) -> float | None:
    return sum(values) / len(values) if values else None


def _zero_variance_group_fracs(
    by_prompt_scores: dict[str, list[float]],
    scores: list[float],
    group_size: int,
) -> tuple[float, float]:
    """Fractions of rollout groups that are all-fail / all-pass (i.e. yield zero GRPO advantage)."""
    groups = [g for g in by_prompt_scores.values() if len(g) >= 2]
    if not groups and group_size >= 2 and len(scores) >= group_size:
        groups = [
            scores[i : i + group_size] for i in range(0, len(scores) - group_size + 1, group_size)
        ]
    if not groups:
        return 0.0, 0.0
    all_zero = sum(1 for g in groups if not any(is_pass(s) for s in g)) / len(groups)
    all_one = sum(1 for g in groups if all(is_pass(s) for s in g)) / len(groups)
    return all_zero, all_one


def _aggregate_rollout_batch(
    records: list[JsonRow],
    step: int,
    group_size: int,
    log_scalars: dict[str, float],
) -> StepMetrics:
    scores: list[float] = []
    parse_oks: list[float] = []
    len_correct: list[int] = []
    len_incorrect: list[int] = []
    by_prompt_scores: dict[str, list[float]] = defaultdict(list)
    by_diff_scores: dict[str, list[float]] = defaultdict(list)

    for rec in records:
        prompt = rollout_prompt(rec)
        score = rollout_score(rec)
        scores.append(score)
        if RolloutKey.PARSE_OK in rec:
            parse_oks.append(1.0 if bool(rec[RolloutKey.PARSE_OK]) else 0.0)

        tok_len = rollout_completion_len(rec, rollout_completion(rec))
        (len_correct if is_pass(score) else len_incorrect).append(tok_len)

        by_prompt_scores[prompt].append(score)
        diff = _infer_difficulty(rec, prompt)
        if diff != UNKNOWN_LABEL:
            by_diff_scores[diff].append(score)

    all_zero, all_one = _zero_variance_group_fracs(by_prompt_scores, scores, group_size)
    optional: dict[str, Any] = dict(log_scalars)
    if by_diff_scores:
        optional["reward_by_difficulty"] = {
            k: sum(v) / len(v) for k, v in sorted(by_diff_scores.items())
        }
    return StepMetrics(
        step=step,
        n_rollouts=len(scores),
        reward_mean=sum(scores) / len(scores),
        parse_ok_rate=_mean(parse_oks),
        all_zero_group_frac=all_zero,
        all_one_group_frac=all_one,
        zero_var_group_frac=all_zero + all_one,
        len_correct=_mean(len_correct),
        len_incorrect=_mean(len_incorrect),
        **optional,
    )


def build_rollout_metrics_jsonl(
    rollout_train_dir: Path,
    out_metrics_path: Path,
    train_log_path: Path | None = None,
    group_size: int = 8,
) -> int:
    """Aggregate archived training rollouts (+ optional `train.log` scalars) into `metrics.jsonl`."""
    if not rollout_train_dir.exists():
        return 0
    files = list_rollout_files(rollout_train_dir)
    if not files:
        return 0

    log_scalars = parse_verl_train_log(train_log_path) if train_log_path is not None else {}
    metrics_rows: list[StepMetrics] = []

    for idx, path in enumerate(files, 1):
        records = read_jsonl(path)
        if not records:
            continue
        # Step precedence: the record's own `step` field, then the filename, then file order.
        rec_step = rollout_step(records[0])
        step = rec_step if rec_step is not None else (rollout_file_step(path) or idx)
        metrics_rows.append(
            _aggregate_rollout_batch(records, step, group_size, log_scalars.get(step, {}))
        )

    metrics_rows.sort(key=lambda r: r.step)
    write_jsonl(out_metrics_path, metrics_rows)
    return len(metrics_rows)


def compare_lora_checkpoints(ckpt_a: Path, ckpt_b: Path) -> list[LoraDiffRow]:
    """Compute exact per-(layer, module) cos(ΔW_a, ΔW_b) and read-subspace overlap in O(r_a r_b d)."""
    sa = _load_adapter_config(ckpt_a).scaling
    sb = _load_adapter_config(ckpt_b).scaling

    ta = _load_lora_pairs(ckpt_a)
    tb = _load_lora_pairs(ckpt_b)

    rows: list[LoraDiffRow] = []
    for prefix in sorted(set(ta.keys()) & set(tb.keys())):
        if not _has_both_matrices(ta[prefix]) or not _has_both_matrices(tb[prefix]):
            continue

        aa, ba = ta[prefix][LoraMatrix.A], ta[prefix][LoraMatrix.B]
        ab, bb = tb[prefix][LoraMatrix.A], tb[prefix][LoraMatrix.B]
        layer, module = _layer_and_module(prefix)

        norm_wa = float(np.sqrt(max(0.0, (sa * sa) * float(np.sum((ba.T @ ba) * (aa @ aa.T))))))
        norm_wb = float(np.sqrt(max(0.0, (sb * sb) * float(np.sum((bb.T @ bb) * (ab @ ab.T))))))
        inner = (sa * sb) * float(np.sum((ba.T @ bb) * (aa @ ab.T)))
        cos_dw = (
            float(inner / max(norm_wa * norm_wb, _NORM_EPS))
            if (norm_wa > 0 and norm_wb > 0)
            else 0.0
        )

        if np.linalg.norm(aa) > 0 and np.linalg.norm(ab) > 0:
            qa, _ = np.linalg.qr(aa.T, mode="reduced")
            qb, _ = np.linalg.qr(ab.T, mode="reduced")
            denom = max(min(qa.shape[1], qb.shape[1]), 1)
            read_overlap = min(1.0, max(0.0, float(np.sum((qa.T @ qb) ** 2)) / denom))
        else:
            read_overlap = 0.0

        rows.append(
            LoraDiffRow(
                layer=layer,
                module=module,
                norm_BA_a=norm_wa,
                norm_BA_b=norm_wb,
                cos_delta_W=cos_dw,
                read_subspace_overlap=read_overlap,
            )
        )

    rows.sort(key=lambda r: (r.layer, r.module))
    return rows


def _parse_layer_range(spec: str) -> tuple[int, int]:
    try:
        lo_s, hi_s = spec.split(_LAYER_RANGE_SEP, 1)[1].split("-", 1)
        lo, hi = int(lo_s), int(hi_s)
    except ValueError as exc:
        raise ValueError(
            f"Invalid layer range in lora_mask '{spec}'. Expected 'drop_layers:L1-L2' or 'keep_layers:L1-L2'."
        ) from exc
    if lo < 0 or lo > hi:
        raise ValueError(
            f"Invalid layer range {lo}-{hi} in lora_mask '{spec}': expected 0 <= L1 <= L2."
        )
    return lo, hi


def _resolve_sibling_step0_dir(src_adapter_dir: Path) -> Path:
    """Locate the sibling `step_0` PEFT adapter directory for `a0_only` / `da_only` surgery."""
    candidates = [
        src_adapter_dir.parent / "step_0",
        *(parent / "step_0" for parent in list(src_adapter_dir.parents)[:3]),
    ]
    for cand in candidates:
        if AdapterPaths(root=cand).has_weights():
            return cand
    raise FileNotFoundError(
        f"Could not find sibling step_0 adapter for '{src_adapter_dir}' (searched {candidates})."
    )


def create_masked_lora_adapter(
    src_adapter_dir: Path,
    dst_adapter_dir: Path,
    mask_spec: str,
) -> LoraMaskSummary:
    """Write a surgical knockout or A_0/ΔA decomposition copy of a PEFT adapter."""
    spec = mask_spec.strip().lower()
    is_keep_layers = spec.startswith(LoraMaskKind.KEEP_LAYERS + _LAYER_RANGE_SEP)
    is_a_decomp = spec in (LoraMaskKind.A0_ONLY, LoraMaskKind.DA_ONLY)
    layer_range: tuple[int, int] | None = None
    if spec.startswith(LoraMaskKind.DROP_LAYERS + _LAYER_RANGE_SEP) or is_keep_layers:
        layer_range = _parse_layer_range(spec)
    elif not is_a_decomp and spec not in (LoraMaskKind.DROP_ATTN, LoraMaskKind.DROP_MLP):
        raise ValueError(
            f"Unsupported lora_mask '{mask_spec}'. Expected '{LoraMaskKind.DROP_ATTN}', "
            f"'{LoraMaskKind.DROP_MLP}', '{LoraMaskKind.A0_ONLY}', '{LoraMaskKind.DA_ONLY}', "
            f"'{LoraMaskKind.DROP_LAYERS}:L1-L2', or '{LoraMaskKind.KEEP_LAYERS}:L1-L2'."
        )

    src, dst = AdapterPaths(root=src_adapter_dir), AdapterPaths(root=dst_adapter_dir)
    tensors = load_safetensors_as_fp32(src.weights_file)

    if is_a_decomp:
        step0_dir = _resolve_sibling_step0_dir(src_adapter_dir)
        step0_tensors = load_safetensors_as_fp32(AdapterPaths(root=step0_dir).weights_file)
        out_decomp: dict[str, np.ndarray] = {}
        kept_a = 0
        for key, arr in tensors.items():
            m = _LORA_KEY_RE.match(key)
            if m and m.group("ab") == LoraMatrix.A:
                if key not in step0_tensors:
                    raise KeyError(f"Missing step_0 tensor '{key}' in {step0_dir}")
                a0 = step0_tensors[key]
                out_decomp[key] = (
                    a0.astype(np.float32, copy=True)
                    if spec == LoraMaskKind.A0_ONLY
                    else (arr - a0).astype(np.float32)
                )
                kept_a += 1
            else:
                out_decomp[key] = arr
        dst.root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src.config_file, dst.config_file)
        save_safetensors_numpy(out_decomp, dst.weights_file, dtype=SafetensorsDtype.BF16)
        return LoraMaskSummary(kept_modules=kept_a, zeroed_modules=0)

    def _should_zero(layer: int, module: str) -> bool:
        if spec == LoraMaskKind.DROP_ATTN:
            return module in ATTN_LORA_MODULES
        if spec == LoraMaskKind.DROP_MLP:
            return module in MLP_LORA_MODULES
        assert layer_range is not None
        lo, hi = layer_range
        in_range = lo <= layer <= hi
        return (not in_range) if is_keep_layers else in_range

    out_tensors: dict[str, np.ndarray] = {}
    kept, zeroed = 0, 0

    for key, arr in tensors.items():
        m = _LORA_KEY_RE.match(key)
        if m and m.group("ab") == LoraMatrix.B:
            layer, module = _layer_and_module(m.group("prefix"))
            if _should_zero(layer, module):
                out_tensors[key] = np.zeros_like(arr, dtype=np.float32)
                zeroed += 1
            else:
                out_tensors[key] = arr
                kept += 1
        else:
            out_tensors[key] = arr

    if zeroed == 0:
        raise ValueError(
            f"lora_mask '{mask_spec}' zeroed 0 modules (kept={kept}); "
            "refusing to write an unmasked adapter as a knockout."
        )
    if is_keep_layers and kept == 0:
        raise ValueError(
            f"lora_mask '{mask_spec}' kept 0 modules (zeroed={zeroed}); "
            "layer range did not match any adapter layers."
        )

    dst.root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src.config_file, dst.config_file)
    save_safetensors_numpy(out_tensors, dst.weights_file, dtype=SafetensorsDtype.BF16)
    return LoraMaskSummary(kept_modules=kept, zeroed_modules=zeroed)


def sample_eval_rollout_table_rows(
    records: list[JsonRow],
    max_rows: int = 24,
    step: int | None = None,
    preview_chars: int = 1600,
) -> list[EvalTableRow]:
    """Build stratified W&B Table rows balancing `(difficulty, pass/fail)` across distinct prompts."""
    if max_rows <= 0 or not records:
        return []

    # Bucket first-sample records as (fallback_id, difficulty, score, record) by (difficulty, passed).
    buckets: dict[tuple[str, int], list[tuple[str, str, float, JsonRow]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        if int(rec.get(RolloutKey.SAMPLE_IDX, 0)) != 0:
            continue
        diff = _infer_difficulty(rec, rollout_prompt(rec))
        score = rollout_score(rec)
        buckets[(diff, int(is_pass(score)))].append((f"item_{idx:04d}", diff, score, rec))

    selected: list[tuple[str, str, float, JsonRow]] = []
    bucket_keys = sorted(buckets.keys())
    round_idx = 0
    while len(selected) < max_rows and bucket_keys:
        progressed = False
        for bkey in bucket_keys:
            items = buckets[bkey]
            if round_idx < len(items):
                selected.append(items[round_idx])
                progressed = True
                if len(selected) >= max_rows:
                    break
        if not progressed:
            break
        round_idx += 1

    rows: list[EvalTableRow] = []
    for fallback_id, diff, score, rec in selected:
        completion = rollout_completion(rec)
        default_mode = FailureMode.CORRECT.value if is_pass(score) else UNTAGGED_WRONG_LABEL
        rows.append(
            EvalTableRow(
                step=step if step is not None else int(rec.get(RolloutKey.STEP, 0)),
                prompt_id=str(rec.get(RolloutKey.PROMPT_ID, fallback_id)),
                difficulty=diff,
                score=score,
                parse_ok=bool(rec.get(RolloutKey.PARSE_OK, True)),
                failure_mode=str(rec.get(RolloutKey.FAILURE_MODE, default_mode)),
                completion_len=int(
                    rec.get(RolloutKey.COMPLETION_LEN) or estimate_token_len(completion)
                ),
                completion_preview=completion[:preview_chars],
            )
        )
    return rows


def collect_verl_eval_table_rows(
    rollouts_eval_dir: Path,
    milestone_steps: set[int] | None = None,
    per_step_rows: int = 8,
) -> list[EvalTableRow]:
    """Sample stratified eval rollouts across `verl`'s `rollouts_eval/*.jsonl` milestone dumps."""
    if not rollouts_eval_dir.exists():
        return []
    files = list_rollout_files(rollouts_eval_dir, include_gzipped=False)
    if not files:
        return []

    out_rows: list[EvalTableRow] = []
    for idx, path in enumerate(files):
        f_step = rollout_file_step(path)
        is_endpoint = idx in (0, len(files) - 1)
        off_milestone = (
            bool(milestone_steps) and f_step is not None and f_step not in milestone_steps
        )
        if off_milestone and not is_endpoint:
            continue
        out_rows.extend(
            sample_eval_rollout_table_rows(
                read_jsonl(path, skip_invalid=True),
                max_rows=per_step_rows,
                step=f_step if f_step is not None else idx,
            )
        )
    return out_rows


def log_eval_table_to_wandb(
    rows: list[EvalTableRow],
    *,
    project: str,
    entity: str | None,
    name: str,
    group: str,
    tags: list[str],
    table_key: str = WANDB_EVAL_TABLE_KEY,
    run_id: str | None = None,
    summary_metrics: dict[str, Any] | None = None,
) -> bool:
    """Attach a sampled rollout `wandb.Table` (+ optional summary scalars) to a W&B run."""
    if not rows:
        return False
    import pandas as pd
    import wandb

    init_kwargs: dict[str, Any] = {
        "project": project,
        "entity": entity,
        "group": group,
        "name": name,
        "tags": tags,
    }
    if run_id:
        init_kwargs["id"] = run_id
        init_kwargs["resume"] = WANDB_RESUME_ALLOW

    wb_run = wandb.init(**init_kwargs)
    try:
        df_table = pd.DataFrame([row.to_row() for row in rows], columns=list(EVAL_TABLE_COLUMNS))
        table = wandb.Table(dataframe=df_table)
        payload: dict[str, Any] = {table_key: table}
        if summary_metrics:
            payload.update(summary_metrics)
        wb_run.log(payload)
    finally:
        wb_run.finish()
    return True
