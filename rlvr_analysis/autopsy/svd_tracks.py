"""Exact thin-QR SVD trajectory tracker for LoRA checkpoints (offline, zero-extra-RL).

Scans all `checkpoints/step_*/` (and `final/`) PEFT adapters of a run, computes exact
thin-QR SVD in float32 without ever materializing dense `[d_out, d_in]` `B @ A` matrices,
tracks directional lock-in, layer-band spectral collapse, and Step-0 `A_0` subspace escape,
and optionally performs frozen-`lm_head` logit-lens / prompt-firing readouts and
GRPO-vs-MLE-SFT comparisons.
"""

from __future__ import annotations

import importlib.util
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, overload

import hydra
import numpy as np
import pandas as pd
import yaml
from omegaconf import DictConfig

from rlvr_analysis.config import (
    AdapterPaths,
    EnvSettings,
    RunPaths,
    WorkspacePaths,
    get_logger,
    is_null_like,
    optional_path,
    verl_adapter_dir,
)
from rlvr_analysis.constants import (
    CONFIGS_DIR,
    DEFAULT_EARLY_BAND_END,
    DEFAULT_MID_BAND_END,
    DEFAULT_MID_BAND_START,
    DEFAULT_SOURCE_RUN,
    HYDRA_CONFIG_NAME,
    QWEN3_8B_NUM_LAYERS,
    RESIDUAL_WRITING_MODULES,
    SVD_CUM_ENERGY_KS,
    SVD_TRACK_INDICES,
    TEXT_ENCODING,
    VERL_GLOBAL_STEP_PREFIX,
    LayerBand,
    LoraMatrix,
    is_pass,
)
from rlvr_analysis.io_utils import JsonRow, iter_jsonl, read_json, write_json
from rlvr_analysis.schemas import (
    AdapterConfig,
    RolloutKey,
    SvdCompareRow,
    SvdModuleStepRow,
    load_dataset_rows,
    rollout_score,
)
from rlvr_analysis.train.telemetry import (
    LoraPairs,
    _group_lora_pairs,
    _has_both_matrices,
    _layer_and_module,
    load_safetensors_as_fp32,
)

logger = get_logger(__name__)

_STEP_DIR_RE = re.compile(r"^step_(\d+)$")
_ENERGY_EPS = 1e-24
_NORM_EPS = 1e-12
_LOG_EPS = 1e-12
_TOP_TOKENS = 15
_READOUT_TRACKS = (1, 2, 3)
_READOUT_MAX_PROMPT_TOKENS = 1024


def _has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


def _is_torch_tensor(obj: Any) -> bool:
    return type(obj).__module__.startswith("torch")


def resolve_adapter_dir(ckpt_dir: Path) -> Path | None:
    """Auto-locate a complete PEFT adapter directly in `ckpt_dir` or under `actor/lora_adapter/`."""
    direct = AdapterPaths(root=ckpt_dir)
    if direct.is_complete():
        return ckpt_dir
    nested = verl_adapter_dir(ckpt_dir)
    if AdapterPaths(root=nested).is_complete():
        return nested
    return None


def _infer_final_step(run_paths: RunPaths, existing_steps: list[int]) -> int:
    """Infer a step number for `checkpoints/final/` from `metrics.jsonl` / `lora_stats.jsonl`."""
    candidates: list[int] = []
    for path in (run_paths.metrics_file, run_paths.lora_stats_file):
        if path.exists():
            for row in iter_jsonl(path, skip_invalid=True):
                raw_step = row.get(RolloutKey.STEP)
                if raw_step is not None:
                    try:
                        candidates.append(int(raw_step))
                    except (TypeError, ValueError):
                        continue
    if candidates:
        return max(candidates)
    return (max(existing_steps) + 1) if existing_steps else 1


def discover_run_checkpoints(run_dir: Path) -> tuple[Path | None, list[tuple[int, Path]]]:
    """Discover `step_0` (A_0) and all sorted positive milestone checkpoints under `run_dir`.

    Supports both flat PEFT directories (`step_10/adapter_model.safetensors`) and nested
    `verl` layouts (`step_10/actor/lora_adapter/adapter_model.safetensors` or `global_step_10/`),
    plus `checkpoints/final/` for SFT replay runs.
    """
    run_paths = RunPaths.coerce(run_dir)
    ckpt_root = run_paths.checkpoints_dir
    if not ckpt_root.exists():
        return None, []

    step_map: dict[int, Path] = {}
    for child in sorted(ckpt_root.iterdir()):
        if not child.is_dir():
            continue
        m = _STEP_DIR_RE.match(child.name)
        if m:
            step = int(m.group(1))
            resolved = resolve_adapter_dir(child)
            if resolved is not None:
                step_map[step] = resolved
            continue
        if child.name.startswith(VERL_GLOBAL_STEP_PREFIX):
            try:
                step = int(child.name.removeprefix(VERL_GLOBAL_STEP_PREFIX))
            except ValueError:
                continue
            if step not in step_map:
                resolved = resolve_adapter_dir(child)
                if resolved is not None:
                    step_map[step] = resolved

    step0_dir = step_map.pop(0, None)

    final_dir = resolve_adapter_dir(run_paths.final_ckpt_dir)
    if final_dir is not None:
        inferred = _infer_final_step(run_paths, list(step_map.keys()))
        if inferred > 0 and inferred not in step_map:
            step_map[inferred] = final_dir

    ordered = sorted(step_map.items(), key=lambda pair: pair[0])
    return step0_dir, ordered


def layer_band_bounds(num_layers: int) -> dict[LayerBand, tuple[int, int]]:
    """Compute inclusive `[start, end]` layer bounds for Early/Mid/Late depth bands.

    Matches `early: L0–9`, `mid: L10–26`, `late: L27–35` exactly for 36-layer Qwen3-8B,
    and scales proportionally for smaller models (e.g. Qwen3-0.6B or synthetic CPU tests).
    """
    n = max(int(num_layers), 1)
    if n == QWEN3_8B_NUM_LAYERS:
        return {
            LayerBand.EARLY: (0, DEFAULT_EARLY_BAND_END),
            LayerBand.MID: (DEFAULT_MID_BAND_START, DEFAULT_MID_BAND_END),
            LayerBand.LATE: (DEFAULT_MID_BAND_END + 1, n - 1),
        }
    if n == 1:
        return {
            LayerBand.EARLY: (0, 0),
            LayerBand.MID: (0, 0),
            LayerBand.LATE: (0, 0),
        }
    if n == 2:
        return {
            LayerBand.EARLY: (0, 0),
            LayerBand.MID: (0, 0),
            LayerBand.LATE: (1, 1),
        }
    mid_start = max(1, min(n - 2, round((DEFAULT_MID_BAND_START / QWEN3_8B_NUM_LAYERS) * n)))
    late_start = max(
        mid_start + 1,
        min(n - 1, round(((DEFAULT_MID_BAND_END + 1) / QWEN3_8B_NUM_LAYERS) * n)),
    )
    return {
        LayerBand.EARLY: (0, mid_start - 1),
        LayerBand.MID: (mid_start, late_start - 1),
        LayerBand.LATE: (late_start, n - 1),
    }


def layer_to_band(layer: int, num_layers: int) -> LayerBand:
    """Map a 0-indexed transformer layer to its Early/Mid/Late `LayerBand`."""
    bounds = layer_band_bounds(num_layers)
    mid_lo, mid_hi = bounds[LayerBand.MID]
    if layer < mid_lo:
        return LayerBand.EARLY
    if layer <= mid_hi:
        return LayerBand.MID
    return LayerBand.LATE


def _np_qr_reduced(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reduced QR supporting both 2D `[m, k]` and batched 3D `[b, m, k]` arrays."""
    if x.ndim == 2:
        q, r = np.linalg.qr(x, mode="reduced")
        return q.astype(np.float32, copy=False), r.astype(np.float32, copy=False)
    try:
        q, r = np.linalg.qr(x, mode="reduced")
        return q.astype(np.float32, copy=False), r.astype(np.float32, copy=False)
    except np.linalg.LinAlgError:
        qs, rs = zip(*(np.linalg.qr(mat, mode="reduced") for mat in x), strict=True)
        return np.stack(qs, axis=0).astype(np.float32), np.stack(rs, axis=0).astype(np.float32)


@overload
def compute_lora_qr_svd(
    B: np.ndarray,
    A: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


@overload
def compute_lora_qr_svd(
    B: Any,
    A: Any,
    scale: float,
) -> tuple[Any, Any, Any]: ...


def compute_lora_qr_svd(
    B: Any,
    A: Any,
    scale: float,
) -> tuple[Any, Any, Any]:
    """Exact thin-QR SVD of `scale * (B @ A)` in float32 without forming dense `[d_out, d_in]`.

    Supports both 2D (`[d_out, r]`, `[r, d_in]`) and batched 3D (`[batch, d_out, r]`,
    `[batch, r, d_in]`) inputs as either `torch.Tensor` or `numpy.ndarray`.

    Returns `(U, S, V)` where:
    - `U`: `[..., d_out, k]` orthonormal left singular vectors
    - `S`: `[..., k]` singular values sorted descending
    - `V`: `[..., d_in, k]` orthonormal right singular vectors
    such that `scale * (B @ A) == U @ diag(S) @ V^T`.
    """
    if _is_torch_tensor(B):
        import torch

        b_f32 = B.float()
        a_f32 = A.float()
        qb, rb = torch.linalg.qr(b_f32, mode="reduced")
        qa, ra = torch.linalg.qr(a_f32.transpose(-2, -1), mode="reduced")
        core = float(scale) * (rb @ ra.transpose(-2, -1))
        u_core, s_raw, vh_core = torch.linalg.svd(core, full_matrices=False)
        u = qb @ u_core
        v = qa @ vh_core.transpose(-2, -1)
        return u, s_raw, v

    b_np = np.asarray(B, dtype=np.float32)
    a_np = np.asarray(A, dtype=np.float32)
    qb, rb = _np_qr_reduced(b_np)
    qa, ra = _np_qr_reduced(np.swapaxes(a_np, -2, -1))
    core = np.float32(scale) * (rb @ np.swapaxes(ra, -2, -1))
    u_core, s_raw, vh_core = np.linalg.svd(core, full_matrices=False)
    u = (qb @ u_core).astype(np.float32, copy=False)
    v = (qa @ np.swapaxes(vh_core, -2, -1)).astype(np.float32, copy=False)
    return u, s_raw.astype(np.float32, copy=False), v


def orient_singular_pair(
    u: np.ndarray,
    v: np.ndarray,
    *,
    reference_u: np.ndarray | None = None,
    projections: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically orient `(u_k, v_k) -> ±(u_k, v_k)` to resolve SVD ±1 sign ambiguity.

    Priority:
    1. If `projections` (`v_k^T h(x)` across prompts) are given, orient so `mean(projections) >= 0`.
    2. Else if `reference_u` (e.g. `u_k(T)`) is given, orient so `u^T reference_u >= 0`.
    3. Else orient so the largest-magnitude entry of `u` is non-negative.
    """
    u_arr = np.asarray(u, dtype=np.float32)
    v_arr = np.asarray(v, dtype=np.float32)
    flip = False
    if projections is not None and projections.size > 0:
        flip = float(np.mean(projections)) < 0.0
    elif reference_u is not None:
        flip = float(np.dot(u_arr, np.asarray(reference_u, dtype=np.float32))) < 0.0
    elif u_arr.size > 0:
        idx = int(np.argmax(np.abs(u_arr)))
        flip = float(u_arr[idx]) < 0.0
    return (-u_arr, -v_arr) if flip else (u_arr, v_arr)


def compute_a0_subspace_energy_frac(
    s: np.ndarray,
    v: np.ndarray,
    q_a0: np.ndarray,
) -> float:
    """Exact fraction of `||ΔW_t||_F^2` whose input read-directions lie in `span(A_0)`.

    Uses `||diag(S) @ (V^T @ Q_A0)||_F^2 / sum(S^2)` where `Q_A0, _ = qr(A_0^T)`.
    """
    s_f32 = np.asarray(s, dtype=np.float32)
    sq_sum = float(np.sum(s_f32 * s_f32))
    if sq_sum <= _ENERGY_EPS:
        return 0.0
    proj = s_f32[:, None] * (v.T @ q_a0)
    energy_in_a0 = float(np.sum(proj * proj))
    return float(min(1.0, max(0.0, energy_in_a0 / sq_sum)))


def compute_checkpoint_svd_batched(
    pairs: LoraPairs,
    scale: float,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Run exact thin-QR SVD for all LoRA modules in a checkpoint, batched by matrix shape."""
    by_shape: dict[tuple[tuple[int, ...], tuple[int, ...]], list[str]] = defaultdict(list)
    for prefix in sorted(pairs.keys()):
        if not _has_both_matrices(pairs[prefix]):
            continue
        b_arr = pairs[prefix][LoraMatrix.B]
        a_arr = pairs[prefix][LoraMatrix.A]
        by_shape[(b_arr.shape, a_arr.shape)].append(prefix)

    results: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    use_torch = _has_torch()
    torch_mod: Any = None
    device: Any = None
    if use_torch:
        import torch

        torch_mod = torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for _shape_key, prefixes in by_shape.items():
        b_batch = np.stack([pairs[p][LoraMatrix.B] for p in prefixes], axis=0).astype(
            np.float32, copy=False
        )
        a_batch = np.stack([pairs[p][LoraMatrix.A] for p in prefixes], axis=0).astype(
            np.float32, copy=False
        )
        if use_torch and torch_mod is not None:
            with torch_mod.no_grad():
                u_t, s_t, v_t = compute_lora_qr_svd(
                    torch_mod.from_numpy(b_batch).to(device),
                    torch_mod.from_numpy(a_batch).to(device),
                    scale,
                )
                u_batch = u_t.cpu().numpy()
                s_batch = s_t.cpu().numpy()
                v_batch = v_t.cpu().numpy()
        else:
            u_batch, s_batch, v_batch = compute_lora_qr_svd(b_batch, a_batch, scale)

        for idx, prefix in enumerate(prefixes):
            results[prefix] = (u_batch[idx], s_batch[idx], v_batch[idx])

    return results


def _track_indices_for_rank(rank: int) -> list[int]:
    """1-indexed track positions `{1, 2, 3, 4, 8, 16, r}` clipped to `rank` and deduplicated."""
    ks = {min(k, rank) for k in (*SVD_TRACK_INDICES, rank) if k >= 1}
    return sorted(k for k in ks if 1 <= k <= rank)


def _effective_rank(s: np.ndarray) -> float:
    sq = s.astype(np.float64) ** 2
    total = float(np.sum(sq))
    if total <= _ENERGY_EPS:
        return 0.0
    p = sq / total
    entropy = -float(np.sum(p * np.log(p + _LOG_EPS)))
    return float(np.exp(entropy))


def _cum_energy_frac(s: np.ndarray, k: int) -> float:
    sq = s.astype(np.float64) ** 2
    total = float(np.sum(sq))
    if total <= _ENERGY_EPS:
        return 0.0
    top_k = min(k, len(sq))
    return float(min(1.0, max(0.0, float(np.sum(sq[:top_k])) / total)))


def _abs_cos_vec(
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    sigma_a: float,
    sigma_b: float,
) -> float:
    if sigma_a <= _NORM_EPS or sigma_b <= _NORM_EPS:
        return 0.0
    return float(min(1.0, max(0.0, abs(float(np.dot(vec_a, vec_b))))))


def _subspace_overlap_topk(
    u_a: np.ndarray,
    u_b: np.ndarray,
    k: int,
    frob_a: float,
    frob_b: float,
) -> float:
    if frob_a <= _NORM_EPS or frob_b <= _NORM_EPS or k <= 0:
        return 0.0
    k_eff = min(k, u_a.shape[1], u_b.shape[1])
    if k_eff <= 0:
        return 0.0
    gram = u_a[:, :k_eff].T @ u_b[:, :k_eff]
    return float(min(1.0, max(0.0, float(np.sum(gram * gram)) / k_eff)))


def _load_adapter_pairs_and_config(adapter_dir: Path) -> tuple[AdapterConfig, LoraPairs]:
    cfg = AdapterConfig.model_validate(read_json(AdapterPaths(root=adapter_dir).config_file))
    tensors = load_safetensors_as_fp32(AdapterPaths(root=adapter_dir).weights_file)
    return cfg, _group_lora_pairs(tensors)


def _aggregate_rows(rows: list[SvdModuleStepRow]) -> JsonRow:
    """Compute mean summary statistics over a list of `SvdModuleStepRow` records."""
    if not rows:
        return {}
    n = len(rows)
    out: JsonRow = {
        "n_modules": n,
        "frobenius_norm": round(sum(r.frobenius_norm for r in rows) / n, 6),
        "track1_energy_frac": round(sum(r.track1_energy_frac for r in rows) / n, 6),
        "cum_energy_top1": round(sum(r.cum_energy_top1 for r in rows) / n, 6),
        "cum_energy_top2": round(sum(r.cum_energy_top2 for r in rows) / n, 6),
        "cum_energy_top4": round(sum(r.cum_energy_top4 for r in rows) / n, 6),
        "cum_energy_top8": round(sum(r.cum_energy_top8 for r in rows) / n, 6),
        "r_eff": round(sum(r.r_eff for r in rows) / n, 6),
    }

    for dict_field in (
        "abs_cos_u_to_final",
        "abs_cos_v_to_final",
        "abs_cos_u_step",
        "subspace_overlap_u_to_final",
    ):
        all_keys = sorted(
            {k for r in rows for k in getattr(r, dict_field)},
            key=int,
        )
        out[dict_field] = {
            k: round(
                sum(vals) / len(vals),
                6,
            )
            for k in all_keys
            if (
                vals := [
                    getattr(r, dict_field)[k]
                    for r in rows
                    if k in getattr(r, dict_field) and getattr(r, dict_field)[k] is not None
                ]
            )
        }

    a0_cos = [r.raw_a_cos_to_a0 for r in rows if r.raw_a_cos_to_a0 is not None]
    a0_sub = [r.a0_subspace_energy_frac for r in rows if r.a0_subspace_energy_frac is not None]
    if a0_cos:
        out["raw_a_cos_to_a0"] = round(sum(a0_cos) / len(a0_cos), 6)
    if a0_sub:
        out["a0_subspace_energy_frac"] = round(sum(a0_sub) / len(a0_sub), 6)
    return out


def compare_svd_runs(
    run_a_dir: Path,
    run_b_dir: Path,
) -> tuple[list[SvdCompareRow], JsonRow]:
    """Compare final checkpoints of two runs (e.g. Dr. GRPO vs. MLE SFT replay)."""
    _, ckpts_a = discover_run_checkpoints(run_a_dir)
    _, ckpts_b = discover_run_checkpoints(run_b_dir)
    if not ckpts_a:
        raise FileNotFoundError(f"No positive checkpoints found under {run_a_dir}")
    if not ckpts_b:
        raise FileNotFoundError(f"No positive checkpoints found under {run_b_dir}")

    step_a, dir_a = ckpts_a[-1]
    step_b, dir_b = ckpts_b[-1]
    cfg_a, pairs_a = _load_adapter_pairs_and_config(dir_a)
    cfg_b, pairs_b = _load_adapter_pairs_and_config(dir_b)
    svd_a = compute_checkpoint_svd_batched(pairs_a, cfg_a.scaling)
    svd_b = compute_checkpoint_svd_batched(pairs_b, cfg_b.scaling)

    shared = sorted(set(svd_a.keys()) & set(svd_b.keys()))
    if not shared:
        raise ValueError(f"No shared LoRA modules between {dir_a} and {dir_b}")

    num_layers = max(_layer_and_module(p)[0] for p in shared) + 1
    rows: list[SvdCompareRow] = []
    for prefix in shared:
        layer, module = _layer_and_module(prefix)
        band = layer_to_band(layer, num_layers)
        u_a, s_a, v_a = svd_a[prefix]
        u_b, s_b, v_b = svd_b[prefix]
        frob_a = float(np.sqrt(np.sum(s_a * s_a)))
        frob_b = float(np.sqrt(np.sum(s_b * s_b)))

        min_r = min(u_a.shape[1], u_b.shape[1])
        ks = sorted({min(k, min_r) for k in (*SVD_CUM_ENERGY_KS, min_r) if k >= 1})
        sub_ov = {str(k): _subspace_overlap_topk(u_a, u_b, k, frob_a, frob_b) for k in ks}
        rows.append(
            SvdCompareRow(
                layer=layer,
                band=band,
                module=module,
                abs_cos_u1=_abs_cos_vec(u_a[:, 0], u_b[:, 0], float(s_a[0]), float(s_b[0])),
                abs_cos_v1=_abs_cos_vec(v_a[:, 0], v_b[:, 0], float(s_a[0]), float(s_b[0])),
                subspace_overlap_u=sub_ov,
                r_eff_a=_effective_rank(s_a),
                r_eff_b=_effective_rank(s_b),
                track1_energy_a=_cum_energy_frac(s_a, 1),
                track1_energy_b=_cum_energy_frac(s_b, 1),
            )
        )

    rows.sort(key=lambda r: (r.layer, r.module))

    def _agg_cmp(subset: list[SvdCompareRow]) -> JsonRow:
        if not subset:
            return {}
        n = len(subset)
        ov_keys = sorted(subset[0].subspace_overlap_u.keys(), key=int)
        return {
            "n_modules": n,
            "abs_cos_u1": round(sum(r.abs_cos_u1 for r in subset) / n, 6),
            "abs_cos_v1": round(sum(r.abs_cos_v1 for r in subset) / n, 6),
            "subspace_overlap_u": {
                k: round(sum(r.subspace_overlap_u[k] for r in subset) / n, 6) for k in ov_keys
            },
            "r_eff_a": round(sum(r.r_eff_a for r in subset) / n, 6),
            "r_eff_b": round(sum(r.r_eff_b for r in subset) / n, 6),
            "track1_energy_a": round(sum(r.track1_energy_a for r in subset) / n, 6),
            "track1_energy_b": round(sum(r.track1_energy_b for r in subset) / n, 6),
        }

    summary: JsonRow = {
        "run_a": run_a_dir.name,
        "step_a": step_a,
        "run_b": run_b_dir.name,
        "step_b": step_b,
        "overall": _agg_cmp(rows),
        "by_band": {
            band.value: _agg_cmp([r for r in rows if r.band is band]) for band in LayerBand
        },
    }
    return rows, summary


def _load_run_resolved_config(run_dir: Path) -> dict[str, Any]:
    """Read `runs/<run>/config_resolved.yaml` when present so readout defaults match the run."""
    cfg_file = RunPaths.coerce(run_dir).config_resolved_file
    if not cfg_file.exists():
        return {}
    try:
        loaded = yaml.safe_load(cfg_file.read_text(encoding=TEXT_ENCODING))
    except (OSError, yaml.YAMLError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _find_eval_pass8_by_prompt(
    run_name: str,
    ws: WorkspacePaths,
    *,
    final_step: int | None = None,
    eval_rollouts_path: Path | None = None,
    min_samples: int = 8,
) -> tuple[dict[str, tuple[int, int]], Path | None]:
    """Locate the unmasked `n>=8` eval rollouts for `(run_name, final_step)` and return `(counts, path)`.

    Matches exact run-name boundaries (never matching `s10` for `s1`), excludes masked
    knockouts (`_drop_*` / `_keep_*`), sorts steps numerically (`step_200` > `step_50`),
    and never falls back to `n=1` training `rollouts_eval/` dumps.
    """
    chosen_file: Path | None = None
    if eval_rollouts_path is not None:
        if not eval_rollouts_path.exists():
            raise FileNotFoundError(f"Explicit eval rollouts file not found: {eval_rollouts_path}")
        chosen_file = eval_rollouts_path
    elif ws.evals_dir.exists():
        eval_re = re.compile(
            rf"^(?P<task>[^_]+)_{re.escape(run_name)}_"
            rf"(?:step_(?P<step>\d+)|(?P<final>final))_n(?P<n>\d+)$"
        )
        ranked: list[tuple[int, int, int, str, Path]] = []
        for d in sorted(ws.evals_dir.iterdir()):
            if not d.is_dir():
                continue
            m = eval_re.match(d.name)
            if not m:
                continue
            n_val = int(m.group("n"))
            if n_val < min_samples:
                continue
            rf = d / "rollouts.jsonl"
            if not rf.exists():
                continue
            if m.group("final") is not None:
                step_num = final_step if final_step is not None else 10**9
                is_exact_final = 1
            else:
                step_num = int(m.group("step"))
                is_exact_final = 1 if (final_step is not None and step_num == final_step) else 0
            ranked.append((is_exact_final, step_num, n_val, d.name, rf))

        if ranked:
            ranked.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
            chosen_file = ranked[-1][4]

    if chosen_file is None:
        return {}, None

    counts: dict[str, list[float]] = defaultdict(list)
    for rec in iter_jsonl(chosen_file, skip_invalid=True):
        pid = rec.get(RolloutKey.PROMPT_ID)
        if pid is not None:
            counts[str(pid)].append(rollout_score(rec))

    valid_counts = {
        pid: (len(scores), sum(1 for s in scores if is_pass(s)))
        for pid, scores in counts.items()
        if len(scores) >= min_samples
    }
    if not valid_counts:
        logger.warning(
            "Eval rollouts file %s has no prompts with >= %d samples; skipping pass@8 firing join.",
            chosen_file,
            min_samples,
        )
        return {}, None
    logger.info(
        "Joined readout firing magnitudes against %s (%d prompts with >= %d samples).",
        chosen_file,
        len(valid_counts),
        min_samples,
    )
    return valid_counts, chosen_file


def logit_lens_logits(
    w_u: np.ndarray,
    u_k: np.ndarray,
    final_norm_gain: np.ndarray | None = None,
) -> np.ndarray:
    """First-order vocab logits written by residual direction `u_k`: `W_U @ (gamma * u_k)`.

    `gamma` is the frozen final-RMSNorm channel gain sitting between the residual stream and
    `W_U`. Scaling `u_k` is identical to `(W_U * gamma[None, :]) @ u_k` without copying `W_U`.
    """
    direction = np.asarray(u_k, dtype=np.float32)
    if final_norm_gain is not None:
        gain = np.asarray(final_norm_gain, dtype=np.float32)
        if gain.shape != direction.shape:
            raise ValueError(
                f"Final-norm gain shape {gain.shape} does not match u_k shape {direction.shape}"
            )
        direction = gain * direction
    return w_u @ direction


def _final_norm_gain(model: Any) -> np.ndarray | None:
    """Frozen final-norm gain (`model.model.norm.weight`), or `None` if the model has none."""
    weight = getattr(getattr(getattr(model, "model", None), "norm", None), "weight", None)
    if weight is None:
        return None
    return weight.detach().float().cpu().numpy()


def run_logit_lens_and_prompt_readout(
    *,
    final_svd: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    hf_model_path: str,
    val_file: Path | None,
    run_name: str,
    ws: WorkspacePaths,
    final_step: int | None = None,
    eval_rollouts_path: Path | None = None,
    max_prompts: int = 32,
    max_prompt_tokens: int = _READOUT_MAX_PROMPT_TOKENS,
) -> tuple[str, JsonRow]:
    """Compute sign-aligned frozen-`lm_head` logit-lens tokens and base-model prompt firing magnitudes.

    Note: `h_last(x)` inputs to `o_proj` and `down_proj` are captured from the unadapted base
    model (first-order `ΔW h_base(x)` readout). Logits fold in the frozen final-norm gain.
    Prompts longer than `max_prompt_tokens` raise instead of being truncated, so `h_last(x)` is
    always the open assistant turn. Requires `torch` and `transformers`.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    logger.info("Loading base model %s on %s for logit-lens readout...", hf_model_path, device)
    tokenizer = AutoTokenizer.from_pretrained(hf_model_path)
    # `torch_dtype=` (not `dtype=`): transformers < 4.56 rejects `dtype=` with a TypeError.
    model = AutoModelForCausalLM.from_pretrained(
        hf_model_path,
        torch_dtype=dtype,
        device_map=device.type,
    )
    model.eval()

    w_u = model.lm_head.weight.detach().float().cpu().numpy()  # [vocab, d_model]
    final_norm_gain = _final_norm_gain(model)  # [d_model]
    if final_norm_gain is None:
        logger.warning(
            "Base model %s exposes no `model.norm.weight`; logit lens uses raw `W_U @ u_k`.",
            hf_model_path,
        )

    residual_prefixes = sorted(
        (p for p in final_svd if _layer_and_module(p)[1] in RESIDUAL_WRITING_MODULES),
        key=lambda p: _layer_and_module(p),
    )
    for prefix in residual_prefixes:
        u_dim = final_svd[prefix][0].shape[0]
        if u_dim != w_u.shape[1]:
            raise ValueError(
                f"Hidden-size mismatch in --with-readout for '{prefix}': adapter u_k has dim "
                f"{u_dim}, but base model '{hf_model_path}' lm_head.weight has dim {w_u.shape[1]}. "
                f"Pass the matching model via `-o model=...` or `+svd.hf_model_path=...`."
            )

    prompts_data: list[tuple[str, str]] = []
    if val_file is not None:
        if val_file.exists():
            rows = load_dataset_rows(val_file)
            prompts_data = [(r.extra_info.prompt_id, r.prompt_text) for r in rows[:max_prompts]]
        else:
            logger.warning(
                "Validation file %s not found for --with-readout; proceeding without prompt firing.",
                val_file,
            )

    # Capture last prompt token inputs h_last(x) to residual-writing modules (`o_proj`, `down_proj`).
    captured: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)
    hooks = []
    if prompts_data:
        for mod_name, mod in model.named_modules():
            layer, leaf = _layer_and_module(mod_name)
            if layer < 0 or leaf not in RESIDUAL_WRITING_MODULES:
                continue

            def _make_pre_hook(key: tuple[int, str]):
                def _hook(_module: Any, inputs: tuple[Any, ...]) -> None:
                    hidden = inputs[0]
                    last_vec = hidden[:, -1, :].detach().float().cpu().numpy()
                    captured[key].append(last_vec)

                return _hook

            hooks.append(mod.register_forward_pre_hook(_make_pre_hook((layer, leaf))))

        with torch.no_grad():
            for pid, prompt_text in prompts_data:
                enc = tokenizer(prompt_text, return_tensors="pt")
                n_prompt_tokens = int(enc["input_ids"].shape[1])
                if n_prompt_tokens > max_prompt_tokens:
                    raise ValueError(
                        f"Prompt '{pid}' has {n_prompt_tokens} tokens, over the readout limit of "
                        f"{max_prompt_tokens}. Truncating would drop the open assistant turn that "
                        f"`h_last(x)` reads; raise the limit via `+svd.max_prompt_tokens=...`."
                    )
                enc = {k: v.to(device) for k, v in enc.items()}
                model(**enc)

        for h in hooks:
            h.remove()

    h_by_key: dict[tuple[int, str], np.ndarray] = {
        key: np.concatenate(arrs, axis=0) for key, arrs in captured.items() if arrs
    }

    pass8_map, eval_rollouts_file = _find_eval_pass8_by_prompt(
        run_name,
        ws,
        final_step=final_step,
        eval_rollouts_path=eval_rollouts_path,
    )
    prompt_strata: dict[str, str] = {}
    for pid, _text in prompts_data:
        if pid in pass8_map:
            n_tot, n_corr = pass8_map[pid]
            if n_corr == 0:
                prompt_strata[pid] = "zero_hit_0of8"
            elif n_corr >= max(1, (n_tot + 1) // 2):
                prompt_strata[pid] = "routine_solved"
            else:
                prompt_strata[pid] = "frontier"

    if prompts_data and pass8_map and not prompt_strata:
        logger.warning(
            "0 of %d prompts in %s matched prompt_ids in %s (possible task mismatch).",
            len(prompts_data),
            val_file,
            eval_rollouts_file,
        )

    md_lines: list[str] = [
        f"# Logit-Lens SVD Track Readout — `{run_name}`",
        "",
        f"- **Base model (`W_U` frozen):** `{hf_model_path}`",
        f"- **Final-norm gain folded into logits (`W_U @ (γ ⊙ u_k)`):** `{final_norm_gain is not None}`",
        "- **Prompt hidden states `h(x)`:** captured from unadapted base model (first-order `ΔW h_base(x)` readout)",
        f"- **Validation file:** `{val_file}`",
        f"- **Prompts sampled for sign alignment & firing:** `{len(prompts_data)}`",
        f"- **Eval `pass@8` rollouts file:** `{eval_rollouts_file}`",
        f"- **Matched eval pass@8 prompts:** `{len(prompt_strata)}`",
        "",
    ]
    firing_summary: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for prefix in residual_prefixes:
        layer, module = _layer_and_module(prefix)
        u_mat, s_vec, v_mat = final_svd[prefix]
        h_mat = h_by_key.get((layer, module))
        max_k = min(max(_READOUT_TRACKS), u_mat.shape[1])

        md_lines.append(f"## Layer {layer} — `{module}` (σ₁={float(s_vec[0]):.4f})")
        for k_1based in _READOUT_TRACKS:
            if k_1based > max_k:
                continue
            idx = k_1based - 1
            projs = (h_mat @ v_mat[:, idx]) if h_mat is not None else None
            u_k, v_k = orient_singular_pair(u_mat[:, idx], v_mat[:, idx], projections=projs)
            logits = logit_lens_logits(w_u, u_k, final_norm_gain)
            top_pos = np.argsort(logits)[-_TOP_TOKENS:][::-1]
            top_neg = np.argsort(logits)[:_TOP_TOKENS]
            pos_str = ", ".join(
                f"{tokenizer.decode([int(t)])!r} ({float(logits[t]):+.2f})" for t in top_pos
            )
            neg_str = ", ".join(
                f"{tokenizer.decode([int(t)])!r} ({float(logits[t]):+.2f})" for t in top_neg
            )
            md_lines.append(f"- **Track {k_1based} (σ={float(s_vec[idx]):.4f}):**")
            md_lines.append(f"  - Promoted: {pos_str}")
            md_lines.append(f"  - Suppressed: {neg_str}")

            if h_mat is not None and k_1based in (1, 2) and prompt_strata:
                mags = np.abs(h_mat @ v_k)
                for p_idx, (pid, _txt) in enumerate(prompts_data):
                    stratum = prompt_strata.get(pid)
                    if stratum is not None:
                        firing_summary[stratum][f"track{k_1based}_abs_vh"].append(
                            float(mags[p_idx])
                        )
        md_lines.append("")

    readout_meta: JsonRow = {
        "enabled": True,
        "hf_model_path": hf_model_path,
        "hidden_state_source": "base_model",
        "final_norm_gain_folded": final_norm_gain is not None,
        "val_file": str(val_file) if val_file is not None else None,
        "eval_rollouts_file": str(eval_rollouts_file) if eval_rollouts_file is not None else None,
        "n_prompts": len(prompts_data),
        "n_matched_pass8_prompts": len(prompt_strata),
        "firing_by_stratum": {
            stratum: {
                metric: round(sum(vals) / len(vals), 6) for metric, vals in sorted(m_map.items())
            }
            for stratum, m_map in sorted(firing_summary.items())
        },
    }
    if readout_meta["firing_by_stratum"]:
        md_lines.append("## Prompt Firing Magnitude by Validation Stratum (`|v_k^T h(x)|`)")
        md_lines.append("")
        for stratum, stats in readout_meta["firing_by_stratum"].items():
            md_lines.append(f"- `{stratum}`: {stats}")
        md_lines.append("")

    return "\n".join(md_lines), readout_meta


def _render_offline_tracks_markdown(
    run_name: str,
    final_step: int,
    final_rows: list[SvdModuleStepRow],
    band_bounds: dict[LayerBand, tuple[int, int]],
) -> str:
    """Write a concise summary markdown when `--with-readout` is omitted."""
    lines = [
        f"# SVD Tracks Summary — `{run_name}` (Step {final_step})",
        "",
        "> Run with `--with-readout` when base model weights are available to append "
        "sign-aligned frozen-`lm_head` (`W_U @ u_k`) promoted/suppressed token readouts.",
        "",
        "## Band Summary at Final Checkpoint",
        "",
        "| Band | Layers | Mean Track-1 Energy | Mean `r_eff` | Mean `A_0` Subspace Energy |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for band in LayerBand:
        b_rows = [r for r in final_rows if r.band is band]
        if not b_rows:
            continue
        lo, hi = band_bounds[band]
        t1 = sum(r.track1_energy_frac for r in b_rows) / len(b_rows)
        reff = sum(r.r_eff for r in b_rows) / len(b_rows)
        a0_vals = [
            r.a0_subspace_energy_frac for r in b_rows if r.a0_subspace_energy_frac is not None
        ]
        a0_str = f"{sum(a0_vals) / len(a0_vals):.4f}" if a0_vals else "n/a"
        lines.append(f"| `{band.value}` | L{lo}–L{hi} | {t1:.4f} | {reff:.2f} | {a0_str} |")
    lines.append("")
    return "\n".join(lines)


def analyze_svd_trajectory(
    run_dir: Path,
    *,
    compare_run_dir: Path | None = None,
    with_readout: bool = False,
    hf_model_path: str | None = None,
    val_file: Path | None = None,
    eval_rollouts_path: Path | None = None,
    ws: WorkspacePaths | None = None,
    max_readout_prompts: int = 32,
    max_readout_prompt_tokens: int = _READOUT_MAX_PROMPT_TOKENS,
) -> tuple[list[SvdModuleStepRow], JsonRow]:
    """Compute exact thin-QR SVD trajectories for all checkpoints of `run_dir` and write artifacts."""
    run_paths = RunPaths.coerce(run_dir)
    step0_dir, checkpoints = discover_run_checkpoints(run_paths.root)
    if not checkpoints:
        raise FileNotFoundError(
            f"No positive PEFT milestone checkpoints found under {run_paths.checkpoints_dir}"
        )

    # Cache Step-0 A_0 tensors and their thin-QR orthonormal bases Q_A0 (one per module).
    a0_pairs: LoraPairs = {}
    q_a0_map: dict[str, np.ndarray] = {}
    if step0_dir is not None:
        _, a0_pairs = _load_adapter_pairs_and_config(step0_dir)
        for prefix, pair in a0_pairs.items():
            if LoraMatrix.A in pair:
                a0 = pair[LoraMatrix.A].astype(np.float32, copy=False)
                if float(np.linalg.norm(a0)) > _NORM_EPS:
                    q_a0, _ = _np_qr_reduced(a0.T)
                    q_a0_map[prefix] = q_a0

    # Pass 1: Load final checkpoint T first so we can compute exact lock-in cosines vs. T in one pass.
    final_step, final_dir = checkpoints[-1]
    final_cfg, final_pairs = _load_adapter_pairs_and_config(final_dir)
    final_svd = compute_checkpoint_svd_batched(final_pairs, final_cfg.scaling)
    if not final_svd:
        raise ValueError(f"Final checkpoint {final_dir} contains no valid LoRA (A, B) pairs")

    all_layers = [_layer_and_module(p)[0] for p in final_svd]
    num_layers = max(all_layers) + 1 if all_layers else QWEN3_8B_NUM_LAYERS
    band_bounds = layer_band_bounds(num_layers)
    track_ks = _track_indices_for_rank(final_cfg.r)

    final_frob: dict[str, float] = {
        prefix: float(np.sqrt(np.sum(s_t * s_t))) for prefix, (_u, s_t, _v) in final_svd.items()
    }

    rows: list[SvdModuleStepRow] = []
    prev_svd: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None

    for step, ckpt_dir in checkpoints:
        if step == final_step and ckpt_dir == final_dir:
            ckpt_cfg, ckpt_pairs, ckpt_svd = final_cfg, final_pairs, final_svd
        else:
            ckpt_cfg, ckpt_pairs = _load_adapter_pairs_and_config(ckpt_dir)
            ckpt_svd = compute_checkpoint_svd_batched(ckpt_pairs, ckpt_cfg.scaling)

        for prefix in sorted(ckpt_svd.keys()):
            layer, module = _layer_and_module(prefix)
            band = layer_to_band(layer, num_layers)
            u_t, s_t, v_t = ckpt_svd[prefix]
            frob_t = float(np.sqrt(np.sum(s_t * s_t)))

            # Directional lock-in vs. final checkpoint T
            u_final, s_final, v_final = final_svd.get(prefix, (u_t, s_t, v_t))
            frob_T = final_frob.get(prefix, frob_t)
            abs_cos_u_final: dict[str, float] = {}
            abs_cos_v_final: dict[str, float] = {}
            # First checkpoint has no previous step: keep the track keys with `None` (not a fake
            # 0.0, and not `{}` — an empty struct column cannot be written to Parquet).
            abs_cos_u_prev: dict[str, float | None] = {}
            sub_ov_final: dict[str, float] = {}

            prev_entry = prev_svd.get(prefix) if prev_svd is not None else None
            for k in track_ks:
                idx = k - 1
                k_key = str(k)
                if idx < u_t.shape[1] and idx < u_final.shape[1]:
                    abs_cos_u_final[k_key] = _abs_cos_vec(
                        u_t[:, idx], u_final[:, idx], float(s_t[idx]), float(s_final[idx])
                    )
                    abs_cos_v_final[k_key] = _abs_cos_vec(
                        v_t[:, idx], v_final[:, idx], float(s_t[idx]), float(s_final[idx])
                    )
                else:
                    abs_cos_u_final[k_key] = 0.0
                    abs_cos_v_final[k_key] = 0.0

                if prev_entry is None:
                    abs_cos_u_prev[k_key] = None
                elif idx < u_t.shape[1] and idx < prev_entry[0].shape[1]:
                    abs_cos_u_prev[k_key] = _abs_cos_vec(
                        u_t[:, idx],
                        prev_entry[0][:, idx],
                        float(s_t[idx]),
                        float(prev_entry[1][idx]),
                    )
                else:
                    abs_cos_u_prev[k_key] = 0.0

                sub_ov_final[k_key] = _subspace_overlap_topk(u_t, u_final, k, frob_t, frob_T)

            # Step-0 A_0 escape diagnostics
            raw_a_cos: float | None = None
            a0_sub_frac: float | None = None
            if prefix in a0_pairs and LoraMatrix.A in a0_pairs[prefix]:
                a0 = a0_pairs[prefix][LoraMatrix.A].astype(np.float32, copy=False)
                at = ckpt_pairs[prefix][LoraMatrix.A].astype(np.float32, copy=False)
                denom = float(np.linalg.norm(at)) * float(np.linalg.norm(a0))
                raw_a_cos = (
                    float(min(1.0, max(0.0, abs(float(np.sum(at * a0))) / denom)))
                    if denom > _NORM_EPS
                    else 0.0
                )
                if prefix in q_a0_map:
                    a0_sub_frac = compute_a0_subspace_energy_frac(s_t, v_t, q_a0_map[prefix])
                else:
                    a0_sub_frac = 0.0

            rows.append(
                SvdModuleStepRow(
                    step=step,
                    layer=layer,
                    band=band,
                    module=module,
                    rank=ckpt_cfg.r,
                    alpha=ckpt_cfg.lora_alpha,
                    frobenius_norm=frob_t,
                    singular_values=[round(float(x), 6) for x in s_t],
                    track1_energy_frac=_cum_energy_frac(s_t, 1),
                    cum_energy_top1=_cum_energy_frac(s_t, 1),
                    cum_energy_top2=_cum_energy_frac(s_t, 2),
                    cum_energy_top4=_cum_energy_frac(s_t, 4),
                    cum_energy_top8=_cum_energy_frac(s_t, 8),
                    r_eff=_effective_rank(s_t),
                    abs_cos_u_to_final=abs_cos_u_final,
                    abs_cos_v_to_final=abs_cos_v_final,
                    abs_cos_u_step=abs_cos_u_prev,
                    subspace_overlap_u_to_final=sub_ov_final,
                    raw_a_cos_to_a0=raw_a_cos,
                    a0_subspace_energy_frac=a0_sub_frac,
                )
            )

        prev_svd = ckpt_svd

    rows.sort(key=lambda r: (r.step, r.layer, r.module))

    # Build structured summary.json
    by_step: dict[str, JsonRow] = {}
    by_step_band: dict[str, dict[str, JsonRow]] = {}
    by_step_band_module: dict[str, dict[str, dict[str, JsonRow]]] = {}
    steps_present = [step for step, _ in checkpoints]

    for step in steps_present:
        s_key = str(step)
        step_rows = [r for r in rows if r.step == step]
        by_step[s_key] = _aggregate_rows(step_rows)
        by_step_band[s_key] = {
            band.value: _aggregate_rows([r for r in step_rows if r.band is band])
            for band in LayerBand
        }
        by_step_band_module[s_key] = {}
        for band in LayerBand:
            band_rows = [r for r in step_rows if r.band is band]
            mods = sorted({r.module for r in band_rows})
            by_step_band_module[s_key][band.value] = {
                m: _aggregate_rows([r for r in band_rows if r.module == m]) for m in mods
            }

    summary: JsonRow = {
        "run_name": run_paths.root.name,
        "steps": steps_present,
        "final_step": final_step,
        "has_step0_a0": step0_dir is not None,
        "num_layers": num_layers,
        "rank": final_cfg.r,
        "alpha": final_cfg.lora_alpha,
        "track_indices": track_ks,
        "band_bounds": {b.value: list(bounds) for b, bounds in band_bounds.items()},
        "by_step": by_step,
        "by_step_band": by_step_band,
        "by_step_band_module": by_step_band_module,
    }

    run_paths.autopsy_svd_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([r.to_row() for r in rows])
    df.to_parquet(run_paths.svd_trajectory_file, index=False)

    if compare_run_dir is not None:
        cmp_rows, cmp_summary = compare_svd_runs(run_paths.root, compare_run_dir)
        summary["compare"] = cmp_summary
        cmp_path = run_paths.autopsy_svd_dir / f"compare_{compare_run_dir.name}.parquet"
        pd.DataFrame([r.to_row() for r in cmp_rows]).to_parquet(cmp_path, index=False)

    if with_readout:
        if not hf_model_path:
            raise ValueError("hf_model_path is required when with_readout=True")
        md_text, readout_meta = run_logit_lens_and_prompt_readout(
            final_svd=final_svd,
            hf_model_path=hf_model_path,
            val_file=val_file,
            run_name=run_paths.root.name,
            ws=ws or WorkspacePaths(),
            final_step=final_step,
            eval_rollouts_path=eval_rollouts_path,
            max_prompts=max_readout_prompts,
            max_prompt_tokens=max_readout_prompt_tokens,
        )
        summary["readout"] = readout_meta
    else:
        final_rows = [r for r in rows if r.step == final_step]
        md_text = _render_offline_tracks_markdown(
            run_paths.root.name, final_step, final_rows, band_bounds
        )
        summary["readout"] = {"enabled": False}

    run_paths.logit_lens_tracks_file.write_text(md_text, encoding=TEXT_ENCODING)
    write_json(run_paths.svd_summary_file, summary)
    logger.info(
        "Wrote SVD trajectory (%d rows across %d checkpoints) -> %s",
        len(rows),
        len(steps_present),
        run_paths.autopsy_svd_dir,
    )
    return rows, summary


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name=HYDRA_CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    EnvSettings().apply_runtime_env(create_cache_dirs=True)
    ws = WorkspacePaths.from_config(cfg)
    svd_cfg = cfg.get("svd", {}) or {}
    raw_run = svd_cfg.get("run")
    run_name = DEFAULT_SOURCE_RUN if is_null_like(raw_run, blank_is_null=True) else str(raw_run)
    run_dir = ws.run(run_name).root
    raw_compare = svd_cfg.get("compare_run")
    compare_dir = (
        None if is_null_like(raw_compare, blank_is_null=True) else ws.run(str(raw_compare)).root
    )
    with_readout = bool(svd_cfg.get("with_readout", False))
    max_readout_prompts = int(svd_cfg.get("max_readout_prompts", 32))
    max_readout_prompt_tokens = int(
        svd_cfg.get(
            "max_prompt_tokens", cfg.model.get("max_prompt_tokens", _READOUT_MAX_PROMPT_TOKENS)
        )
    )
    eval_rollouts_path = optional_path(svd_cfg.get("eval_rollouts"))

    # Prefer the run's own `config_resolved.yaml` for model/val_file unless explicitly overridden.
    resolved = _load_run_resolved_config(run_dir)
    resolved_model = (resolved.get("model") or {}).get("hf_path")
    resolved_val = (resolved.get("task") or {}).get("val_file")

    explicit_model = svd_cfg.get("hf_model_path")
    if not is_null_like(explicit_model, blank_is_null=True):
        hf_model_path = str(explicit_model)
    elif resolved_model:
        hf_model_path = str(resolved_model)
    else:
        hf_model_path = str(cfg.model.hf_path)

    explicit_val = optional_path(svd_cfg.get("val_file"))
    if explicit_val is not None:
        val_file: Path | None = explicit_val
    elif resolved_val:
        val_file = Path(str(resolved_val))
    elif cfg.task.get("val_file"):
        val_file = Path(str(cfg.task.val_file))
    else:
        val_file = None

    analyze_svd_trajectory(
        run_dir,
        compare_run_dir=compare_dir,
        with_readout=with_readout,
        hf_model_path=hf_model_path,
        val_file=val_file,
        eval_rollouts_path=eval_rollouts_path,
        ws=ws,
        max_readout_prompts=max_readout_prompts,
        max_readout_prompt_tokens=max_readout_prompt_tokens,
    )


if __name__ == "__main__":
    main()
