"""Zero-RL Adapter Surgery & Inference Bridge Gate (`eval_svd_bridge`).

Materializes clean, vLLM-loadable PEFT LoRA variants (`full`, `chord_0p4`,
`mute_track1_all`, `mute_track1_mid`) via exact thin-QR SVD without ever forming
dense `[d_out, d_in]` matrices, evaluates all 4 variants in a single multi-LoRA
`vLLM` load, stratifies prompts by `full`'s empirical pass rate, and reports
the Track-1 muting unlocked fraction plus the oracle per-prompt routed ceiling.
"""

from __future__ import annotations

import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig

from rlvr_analysis.autopsy.svd_tracks import (
    compute_lora_qr_svd,
    layer_band_bounds,
    resolve_adapter_dir,
)
from rlvr_analysis.config import (
    AdapterPaths,
    EnvSettings,
    WorkspacePaths,
    get_logger,
    is_null_like,
    optional_path,
)
from rlvr_analysis.constants import (
    CONFIGS_DIR,
    HYDRA_CONFIG_NAME,
    SUMMARY_FILENAME,
    SVD_BRIDGE_CHORD_SCALE,
    SVD_BRIDGE_MIN_SAMPLES,
    SVD_BRIDGE_NULL_SEED_OFFSET,
    SVD_BRIDGE_NULL_VARIANT,
    SVD_BRIDGE_VARIANT_SEED_STRIDE,
    TEXT_ENCODING,
    UNLOCKED_EXAMPLES_FILENAME,
    VERL_ADAPTER_SUBDIR,
    BridgeStratum,
    FailureMode,
    LayerBand,
    LoraMatrix,
    PromptTemplate,
    SafetensorsDtype,
    SvdBridgeVariant,
    TaskName,
    is_pass,
)
from rlvr_analysis.data.templates import stop_policy_for_template
from rlvr_analysis.data.verifiers import verify_completion
from rlvr_analysis.eval.eval_checkpoint import eval_adapter_tag
from rlvr_analysis.eval.failure_modes import tag_failure_mode
from rlvr_analysis.eval.sampling import (
    assert_no_mid_sequence_stop_tokens,
    build_sampling_params,
    resolve_stop_token_ids,
)
from rlvr_analysis.eval.step0_audit import pass_at_k
from rlvr_analysis.io_utils import dumps_pretty, read_json, write_json, write_jsonl
from rlvr_analysis.schemas import (
    AdapterConfig,
    DatasetRow,
    EvalRolloutRecord,
    SvdBridgeStratumStats,
    SvdBridgeSummary,
    SvdBridgeVariantSummary,
    load_dataset_rows,
)
from rlvr_analysis.train.telemetry import (
    _LORA_KEY_RE,
    _layer_and_module,
    load_safetensors_as_fp32,
    save_safetensors_numpy,
)

logger = get_logger(__name__)

_VLLM_GPU_MEMORY_UTILIZATION = 0.85
_MAX_LORA_RANK = 32
_MAX_LORAS = 4
_BRIDGE_TMP_PREFIX = "rlvr_svd_bridge_"
_TRANSCRIPT_PREVIEW_CHARS = 1800
_ALL_VARIANTS: tuple[SvdBridgeVariant, ...] = (
    SvdBridgeVariant.FULL,
    SvdBridgeVariant.CHORD_0P4,
    SvdBridgeVariant.MUTE_TRACK1_ALL,
    SvdBridgeVariant.MUTE_TRACK1_MID,
)


def bridge_variant_seeds(sampling_seed: int) -> dict[str, int]:
    """Per-variant vLLM sampling seeds: every variant (and the null) is an independent draw.

    vLLM per-request seeds replay the same random numbers per sample, so variants sharing one
    seed would largely repeat `full`'s draws while the null control is fresh, biasing
    `net_unlocked_frac` downward. `full` keeps `sampling_seed`; the variant with LoRA id `i`
    (1-based order in `_ALL_VARIANTS`) uses `sampling_seed + STRIDE * (i - 1)`; the null control
    uses `sampling_seed + SVD_BRIDGE_NULL_SEED_OFFSET`.
    """
    seeds = {
        var.value: sampling_seed + SVD_BRIDGE_VARIANT_SEED_STRIDE * idx
        for idx, var in enumerate(_ALL_VARIANTS)
    }
    seeds[SVD_BRIDGE_NULL_VARIANT] = sampling_seed + SVD_BRIDGE_NULL_SEED_OFFSET
    if len(set(seeds.values())) != len(seeds):
        raise ValueError(f"SVD bridge variant seeds collide: {seeds}")
    return seeds


def modify_lora_pair_svd(
    B: np.ndarray,
    A: np.ndarray,
    scale: float,
    *,
    track1_scale: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale singular track 1 of `scale * (B @ A)` by `track1_scale` via exact thin-QR SVD.

    Returns `(B_mod, A_mod)` in float32 preserving exact `[d_out, r]` and `[r, d_in]` shapes
    such that `B_mod @ A_mod == B @ A - (1 - track1_scale) * (1 / scale) * sigma_1 * u_1 v_1^T`.
    """
    b_f32 = np.asarray(B, dtype=np.float32)
    a_f32 = np.asarray(A, dtype=np.float32)
    d_out, rank = b_f32.shape
    _, d_in = a_f32.shape
    if scale <= 0.0:
        raise ValueError(f"LoRA scale must be positive; got {scale}")

    u, s, v = compute_lora_qr_svd(b_f32, a_f32, scale)
    s_mod = s.copy()
    if s_mod.size > 0:
        s_mod[0] = np.float32(max(0.0, float(track1_scale)) * float(s_mod[0]))

    coeff = np.sqrt(np.maximum(s_mod, 0.0) / np.float32(scale)).astype(np.float32)
    b_core = (u * coeff[None, :]).astype(np.float32, copy=False)
    a_core = (coeff[:, None] * v.T).astype(np.float32, copy=False)

    k = b_core.shape[1]
    if k == rank:
        return b_core, a_core
    b_mod = np.zeros((d_out, rank), dtype=np.float32)
    a_mod = np.zeros((rank, d_in), dtype=np.float32)
    b_mod[:, :k] = b_core
    a_mod[:k, :] = a_core
    return b_mod, a_mod


def _resolve_mid_band(
    tensors: dict[str, np.ndarray],
    mid_band: tuple[int, int] | None,
) -> tuple[int, int]:
    if mid_band is not None:
        lo, hi = int(mid_band[0]), int(mid_band[1])
        if lo < 0 or lo > hi:
            raise ValueError(f"Invalid mid_band ({lo}, {hi}): expected 0 <= mid_start <= mid_end")
        return lo, hi
    layers = [
        _layer_and_module(m.group("prefix"))[0]
        for key in tensors
        if (m := _LORA_KEY_RE.match(key)) is not None
    ]
    valid_layers = [layer for layer in layers if layer >= 0]
    num_layers = (max(valid_layers) + 1) if valid_layers else 36
    return layer_band_bounds(num_layers)[LayerBand.MID]


def build_modified_lora_adapter(
    src_adapter_dir: Path,
    dst_adapter_dir: Path,
    *,
    variant: SvdBridgeVariant | str,
    mid_band: tuple[int, int] | None = None,
    track1_scale: float = 0.0,
    chord_scale: float = SVD_BRIDGE_CHORD_SCALE,
    output_dtype: SafetensorsDtype | str = SafetensorsDtype.BF16,
) -> dict[str, Any]:
    """Materialize a clean, vLLM-loadable PEFT adapter for one static SVD bridge intervention.

    Variants:
    - `full`: unmodified `1.0 * BA` (exact copy)
    - `chord_0p4`: global 1D chord dimmer `chord_scale * BA` (default `0.4`)
    - `mute_track1_all`: Track 1 scaled by `track1_scale` (default `0.0`) across all layers
    - `mute_track1_mid`: Track 1 scaled by `track1_scale` on `[mid_start, mid_end]` only,
      leaving early and late layers bit-identical to the source adapter
    """
    var = SvdBridgeVariant(variant)
    resolved_src = resolve_adapter_dir(src_adapter_dir)
    if resolved_src is None:
        raise FileNotFoundError(f"Complete PEFT adapter not found under {src_adapter_dir}")

    src = AdapterPaths(root=resolved_src)
    dst = AdapterPaths(root=dst_adapter_dir)
    cfg = AdapterConfig.model_validate(read_json(src.config_file))
    tensors = load_safetensors_as_fp32(src.weights_file)
    resolved_mid = _resolve_mid_band(tensors, mid_band)

    # Map each prefix to its original (A_key, B_key) so non-LoRA keys and exact naming survive.
    key_map: dict[str, dict[str, str]] = defaultdict(dict)
    for key in tensors:
        m = _LORA_KEY_RE.match(key)
        if m:
            key_map[m.group("prefix")][m.group("ab")] = key

    out_tensors: dict[str, np.ndarray] = dict(tensors)
    modified_modules = 0
    untouched_modules = 0

    for prefix, ab_keys in sorted(key_map.items()):
        if LoraMatrix.A not in ab_keys or LoraMatrix.B not in ab_keys:
            continue
        a_key, b_key = ab_keys[LoraMatrix.A], ab_keys[LoraMatrix.B]
        a_arr, b_arr = tensors[a_key], tensors[b_key]
        layer, _module = _layer_and_module(prefix)

        if var is SvdBridgeVariant.FULL:
            untouched_modules += 1
        elif var is SvdBridgeVariant.CHORD_0P4:
            out_tensors[b_key] = (np.float32(chord_scale) * b_arr).astype(np.float32, copy=False)
            out_tensors[a_key] = a_arr
            modified_modules += 1
        elif var is SvdBridgeVariant.MUTE_TRACK1_ALL:
            b_mod, a_mod = modify_lora_pair_svd(
                b_arr, a_arr, cfg.scaling, track1_scale=track1_scale
            )
            out_tensors[b_key] = b_mod
            out_tensors[a_key] = a_mod
            modified_modules += 1
        elif var is SvdBridgeVariant.MUTE_TRACK1_MID:
            lo, hi = resolved_mid
            if lo <= layer <= hi:
                b_mod, a_mod = modify_lora_pair_svd(
                    b_arr, a_arr, cfg.scaling, track1_scale=track1_scale
                )
                out_tensors[b_key] = b_mod
                out_tensors[a_key] = a_mod
                modified_modules += 1
            else:
                # Leave early/late layers untouched (bit-identical to source adapter).
                untouched_modules += 1

    dst.root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src.config_file, dst.config_file)
    save_safetensors_numpy(out_tensors, dst.weights_file, dtype=output_dtype)

    return {
        "variant": var.value,
        "mid_band": list(resolved_mid),
        "track1_scale": float(track1_scale),
        "chord_scale": float(chord_scale),
        "modified_modules": modified_modules,
        "untouched_modules": untouched_modules,
        "rank": cfg.r,
        "lora_alpha": cfg.lora_alpha,
        "dtype": str(output_dtype),
    }


def bridge_adapter_tag(adapter_path: str | Path) -> str:
    """Build a collision-free bridge output tag, unwrapping `.../actor/lora_adapter`."""
    path = Path(str(adapter_path))
    sub_parts = VERL_ADAPTER_SUBDIR.parts
    if len(path.parts) > len(sub_parts) and path.parts[-len(sub_parts) :] == sub_parts:
        path = path.parents[len(sub_parts) - 1]
    return eval_adapter_tag(path)


def stratify_prompts_by_full_counts(
    full_correct_counts: dict[str, int],
    n_samples: int,
) -> dict[str, BridgeStratum]:
    """Stratify prompts using `full`'s own empirical pass count out of `n_samples`.

    For `n_samples=8`:
    - `routine_solved`: `>= 4/8`
    - `frontier`: `1/8 .. 3/8`
    - `trap_0of8`: `0/8`
    """
    if int(n_samples) < SVD_BRIDGE_MIN_SAMPLES:
        raise ValueError(
            f"eval_svd_bridge requires n_samples >= {SVD_BRIDGE_MIN_SAMPLES} so pass@8 and "
            f"trap_0of8 strata are well-defined; got n_samples={n_samples}."
        )
    routine_min = max(1, (int(n_samples) + 1) // 2)
    strata: dict[str, BridgeStratum] = {}
    for pid, n_corr in full_correct_counts.items():
        if n_corr <= 0:
            strata[pid] = BridgeStratum.TRAP_0OF8
        elif n_corr >= routine_min:
            strata[pid] = BridgeStratum.ROUTINE_SOLVED
        else:
            strata[pid] = BridgeStratum.FRONTIER
    return strata


def _compute_stratum_stats(
    prompt_ids: list[str],
    records_by_prompt: dict[str, list[EvalRolloutRecord]],
) -> SvdBridgeStratumStats:
    if not prompt_ids:
        return SvdBridgeStratumStats(
            n_prompts=0,
            pass_at_1=0.0,
            pass_at_8=0.0,
            parse_ok_rate=0.0,
            failure_modes={m.value: 0 for m in FailureMode},
        )

    p1_vals: list[float] = []
    p8_vals: list[float] = []
    parse_oks = 0
    total_samples = 0
    mode_counts: Counter[str] = Counter()

    for pid in prompt_ids:
        recs = records_by_prompt.get(pid, [])
        n_gen = len(recs)
        if n_gen == 0:
            continue
        n_corr = sum(1 for r in recs if is_pass(r.reward))
        p1_vals.append(pass_at_k(n_gen, n_corr, 1))
        p8_vals.append(pass_at_k(n_gen, n_corr, min(8, n_gen)))
        for r in recs:
            total_samples += 1
            if r.parse_ok:
                parse_oks += 1
            mode_counts[r.failure_mode.value] += 1

    denom_prompts = max(len(p1_vals), 1)
    return SvdBridgeStratumStats(
        n_prompts=len(prompt_ids),
        pass_at_1=sum(p1_vals) / denom_prompts,
        pass_at_8=sum(p8_vals) / denom_prompts,
        parse_ok_rate=(parse_oks / total_samples) if total_samples > 0 else 0.0,
        failure_modes={m.value: int(mode_counts.get(m.value, 0)) for m in FailureMode},
    )


def evaluate_bridge_results(
    dataset_rows: list[DatasetRow],
    rollouts_by_variant: dict[str, list[EvalRolloutRecord]],
    *,
    task: TaskName | str,
    val_file: str,
    adapter: str,
    mid_band: tuple[int, int],
    track1_scale: float,
    chord_scale: float,
    n_samples: int,
    sampling_temperature: float = 1.0,
    sampling_top_p: float = 1.0,
    sampling_seed: int | None = None,
    null_sampling_seed: int | None = None,
    variant_seeds: dict[str, int] | None = None,
) -> tuple[SvdBridgeSummary, str]:
    """Compute stratified bridge metrics, null-controlled unlocked fraction, oracle ceiling, and MD."""
    if SvdBridgeVariant.FULL.value not in rollouts_by_variant:
        raise ValueError(f"Missing required '{SvdBridgeVariant.FULL.value}' variant rollouts")

    prompt_order = [row.extra_info.prompt_id for row in dataset_rows]
    prompt_meta = {row.extra_info.prompt_id: row for row in dataset_rows}

    by_variant_prompt: dict[str, dict[str, list[EvalRolloutRecord]]] = {}
    for var_name, recs in rollouts_by_variant.items():
        grouped: dict[str, list[EvalRolloutRecord]] = defaultdict(list)
        for rec in recs:
            grouped[rec.prompt_id].append(rec)
        by_variant_prompt[var_name] = grouped

    full_grouped = by_variant_prompt[SvdBridgeVariant.FULL.value]
    full_correct_counts = {
        pid: sum(1 for r in full_grouped.get(pid, []) if is_pass(r.reward)) for pid in prompt_order
    }
    strata_by_prompt = stratify_prompts_by_full_counts(full_correct_counts, n_samples=n_samples)

    prompts_by_stratum: dict[BridgeStratum, list[str]] = {
        stratum: [pid for pid in prompt_order if strata_by_prompt[pid] is stratum]
        for stratum in BridgeStratum
    }

    variant_keys = [*(v.value for v in _ALL_VARIANTS), SVD_BRIDGE_NULL_VARIANT]
    variant_summaries: dict[str, SvdBridgeVariantSummary] = {}
    for v_key in variant_keys:
        if v_key not in by_variant_prompt:
            continue
        v_grouped = by_variant_prompt[v_key]
        variant_summaries[v_key] = SvdBridgeVariantSummary(
            variant=v_key,
            overall=_compute_stratum_stats(prompt_order, v_grouped),
            by_stratum={
                stratum.value: _compute_stratum_stats(prompts_by_stratum[stratum], v_grouped)
                for stratum in BridgeStratum
            },
        )

    # Unlocked traps & oracle per-prompt routed upper bound: max(full, candidate) per prompt.
    mid_grouped = by_variant_prompt.get(SvdBridgeVariant.MUTE_TRACK1_MID.value, {})
    null_grouped = by_variant_prompt.get(SVD_BRIDGE_NULL_VARIANT)
    trap_ids = prompts_by_stratum[BridgeStratum.TRAP_0OF8]
    unlocked_ids = [
        pid for pid in trap_ids if any(is_pass(r.reward) for r in mid_grouped.get(pid, []))
    ]
    unlocked_count = len(unlocked_ids)
    unlocked_frac = (unlocked_count / len(trap_ids)) if trap_ids else 0.0

    def _oracle_pass_rates(
        pids: list[str],
        alt_grouped: dict[str, list[EvalRolloutRecord]],
    ) -> dict[str, float]:
        if not pids:
            return {"pass@1": 0.0, "pass@8": 0.0}
        p1_list: list[float] = []
        p8_list: list[float] = []
        for pid in pids:
            f_recs = full_grouped.get(pid, [])
            a_recs = alt_grouped.get(pid, [])
            n_f = len(f_recs)
            n_a = len(a_recs)
            c_f = sum(1 for r in f_recs if is_pass(r.reward))
            c_a = sum(1 for r in a_recs if is_pass(r.reward))
            p1_f = pass_at_k(n_f, c_f, 1) if n_f > 0 else 0.0
            p1_a = pass_at_k(n_a, c_a, 1) if n_a > 0 else 0.0
            p8_f = pass_at_k(n_f, c_f, min(8, n_f)) if n_f > 0 else 0.0
            p8_a = pass_at_k(n_a, c_a, min(8, n_a)) if n_a > 0 else 0.0
            p1_list.append(max(p1_f, p1_a))
            p8_list.append(max(p8_f, p8_a))
        return {
            "pass@1": sum(p1_list) / len(p1_list),
            "pass@8": sum(p8_list) / len(p8_list),
        }

    oracle_overall = _oracle_pass_rates(prompt_order, mid_grouped)
    oracle_by_stratum = {
        stratum.value: _oracle_pass_rates(prompts_by_stratum[stratum], mid_grouped)
        for stratum in BridgeStratum
    }

    null_unlocked_count: int | None = None
    null_unlocked_frac: float | None = None
    net_unlocked_frac: float | None = None
    null_oracle_p1: float | None = None
    null_oracle_p8: float | None = None
    net_oracle_p1: float | None = None
    net_oracle_p8: float | None = None
    null_oracle_by_stratum: dict[str, dict[str, float]] | None = None

    if null_grouped is not None:
        null_unlocked_ids = [
            pid for pid in trap_ids if any(is_pass(r.reward) for r in null_grouped.get(pid, []))
        ]
        null_unlocked_count = len(null_unlocked_ids)
        null_unlocked_frac = (null_unlocked_count / len(trap_ids)) if trap_ids else 0.0
        net_unlocked_frac = unlocked_frac - null_unlocked_frac
        null_overall = _oracle_pass_rates(prompt_order, null_grouped)
        null_oracle_p1 = null_overall["pass@1"]
        null_oracle_p8 = null_overall["pass@8"]
        net_oracle_p1 = oracle_overall["pass@1"] - null_oracle_p1
        net_oracle_p8 = oracle_overall["pass@8"] - null_oracle_p8
        null_oracle_by_stratum = {
            stratum.value: _oracle_pass_rates(prompts_by_stratum[stratum], null_grouped)
            for stratum in BridgeStratum
        }

    summary = SvdBridgeSummary(
        task=str(task),
        val_file=val_file,
        adapter=adapter,
        mid_band=mid_band,
        track1_scale=float(track1_scale),
        chord_scale=float(chord_scale),
        n_samples=int(n_samples),
        sampling_temperature=float(sampling_temperature),
        sampling_top_p=float(sampling_top_p),
        sampling_seed=sampling_seed,
        null_sampling_seed=null_sampling_seed,
        variant_seeds=dict(variant_seeds) if variant_seeds is not None else None,
        n_prompts=len(prompt_order),
        stratum_counts={s.value: len(prompts_by_stratum[s]) for s in BridgeStratum},
        variants=variant_summaries,
        unlocked_count=unlocked_count,
        unlocked_frac=unlocked_frac,
        null_unlocked_count=null_unlocked_count,
        null_unlocked_frac=null_unlocked_frac,
        net_unlocked_frac=net_unlocked_frac,
        oracle_routed_pass_at_1=oracle_overall["pass@1"],
        oracle_routed_pass_at_8=oracle_overall["pass@8"],
        null_oracle_routed_pass_at_1=null_oracle_p1,
        null_oracle_routed_pass_at_8=null_oracle_p8,
        net_oracle_gain_pass_at_1=net_oracle_p1,
        net_oracle_gain_pass_at_8=net_oracle_p8,
        oracle_routed_by_stratum=oracle_by_stratum,
        null_oracle_routed_by_stratum=null_oracle_by_stratum,
    )

    # Build unlocked_examples.md side-by-side transcripts
    md_lines: list[str] = [
        f"# Unlocked `trap_0of8` Examples — `{task}` (`mute_track1_mid` vs. `full`)",
        "",
        f"- **Source adapter:** `{adapter}`",
        f"- **Middle band muted:** `L{mid_band[0]}–L{mid_band[1]}` (`track1_scale={track1_scale}`)",
        f"- **Unlocked traps (`mute_track1_mid`):** `{unlocked_count} / {len(trap_ids)}` ({unlocked_frac:.1%})",
    ]
    if (
        null_unlocked_count is not None
        and null_unlocked_frac is not None
        and net_unlocked_frac is not None
    ):
        md_lines.append(
            f"- **Null control (`full` fresh repeat):** `{null_unlocked_count} / {len(trap_ids)}` "
            f"({null_unlocked_frac:.1%}) -> **net unlocked:** `{net_unlocked_frac:+.1%}`"
        )
    md_lines.append("")
    if not unlocked_ids:
        md_lines.append(
            "_No `trap_0of8` prompts were unlocked by `mute_track1_mid` on this run._\n"
        )
    else:
        for pid in unlocked_ids:
            row = prompt_meta[pid]
            f_recs = full_grouped.get(pid, [])
            m_recs = mid_grouped.get(pid, [])
            f_sample = f_recs[0] if f_recs else None
            m_pass = next((r for r in m_recs if is_pass(r.reward)), m_recs[0])
            m_hits = sum(1 for r in m_recs if is_pass(r.reward))
            md_lines.append(
                f"## `{pid}` ({row.extra_info.difficulty}) — `full: 0/{len(f_recs)}` -> "
                f"`mute_track1_mid: {m_hits}/{len(m_recs)}`"
            )
            md_lines.append(f"- **Ground truth:** `{row.reward_model.ground_truth}`")
            if f_sample is not None:
                md_lines.append(
                    f"### `full` (sample 0 | mode=`{f_sample.failure_mode.value}` | "
                    f"parse_ok=`{f_sample.parse_ok}` | len=`{f_sample.completion_len}`)"
                )
                md_lines.append(f"```text\n{f_sample.completion[:_TRANSCRIPT_PREVIEW_CHARS]}\n```")
            md_lines.append(
                f"### `mute_track1_mid` (sample {m_pass.sample_idx} | "
                f"mode=`{m_pass.failure_mode.value}` | parse_ok=`{m_pass.parse_ok}` | "
                f"len=`{m_pass.completion_len}`)"
            )
            md_lines.append(f"```text\n{m_pass.completion[:_TRANSCRIPT_PREVIEW_CHARS]}\n```\n")

    return summary, "\n".join(md_lines)


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name=HYDRA_CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    EnvSettings().apply_runtime_env(create_cache_dirs=True)
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    ws = WorkspacePaths.from_config(cfg)
    task = TaskName(cfg.task.name)
    tpl = PromptTemplate(cfg.task.template)

    bridge_cfg = cfg.get("bridge", {}) or {}
    adapter_raw = bridge_cfg.get("adapter_path") or cfg.eval.get("adapter_path")
    if is_null_like(adapter_raw, blank_is_null=True):
        raise ValueError("eval_svd_bridge requires an r=32 PEFT adapter path (--adapter).")
    adapter_path = Path(str(adapter_raw))
    resolved_adapter = resolve_adapter_dir(adapter_path)
    if resolved_adapter is None:
        raise FileNotFoundError(f"Complete PEFT adapter not found at {adapter_path}")
    adapter_cfg = AdapterConfig.model_validate(
        read_json(AdapterPaths(root=resolved_adapter).config_file)
    )

    custom_val = optional_path(bridge_cfg.get("val_file") or cfg.eval.get("val_file"))
    eval_path = custom_val if custom_val is not None else Path(str(cfg.task.val_file))
    dataset = load_dataset_rows(eval_path)
    prompts = [row.prompt_text for row in dataset]

    n_samples = int(bridge_cfg.get("n_samples", SVD_BRIDGE_MIN_SAMPLES))
    if n_samples < SVD_BRIDGE_MIN_SAMPLES:
        raise ValueError(
            f"eval_svd_bridge requires n_samples >= {SVD_BRIDGE_MIN_SAMPLES}; got {n_samples}."
        )
    track1_scale = float(bridge_cfg.get("track1_scale", 0.0))
    chord_scale = float(bridge_cfg.get("chord_scale", SVD_BRIDGE_CHORD_SCALE))
    raw_mid_start = bridge_cfg.get("mid_start")
    raw_mid_end = bridge_cfg.get("mid_end")
    mid_band: tuple[int, int] | None = None
    if (
        raw_mid_start is not None
        and raw_mid_end is not None
        and not is_null_like(raw_mid_start)
        and not is_null_like(raw_mid_end)
    ):
        mid_band = (int(raw_mid_start), int(raw_mid_end))

    max_tokens_override = bridge_cfg.get("max_tokens")
    if is_null_like(max_tokens_override):
        max_tokens_override = cfg.eval.get("max_tokens")
    max_resp_tokens = (
        int(max_tokens_override)
        if max_tokens_override is not None and not is_null_like(max_tokens_override)
        else int(cfg.model.max_response_tokens)
    )
    raw_temp = bridge_cfg.get("temperature")
    sampling_temp = (
        float(raw_temp)
        if raw_temp is not None and not is_null_like(raw_temp)
        else float(cfg.eval.get("pass_k_temperature", 1.0))
    )
    raw_top_p = bridge_cfg.get("top_p")
    sampling_top_p = (
        float(raw_top_p) if raw_top_p is not None and not is_null_like(raw_top_p) else 1.0
    )
    raw_seed = bridge_cfg.get("seed")
    sampling_seed = (
        int(raw_seed)
        if raw_seed is not None and not is_null_like(raw_seed)
        else int(cfg.get("seed", 1))
    )
    variant_seeds = bridge_variant_seeds(sampling_seed)
    null_sampling_seed = variant_seeds[SVD_BRIDGE_NULL_VARIANT]

    rollouts_by_variant: dict[str, list[EvalRolloutRecord]] = {}
    resolved_mid_band: tuple[int, int] = (10, 26)

    def _grade_outputs(
        outputs: list[Any], stop_token_ids: list[int], variant_name: str
    ) -> list[EvalRolloutRecord]:
        records: list[EvalRolloutRecord] = []
        for row, out in zip(dataset, outputs, strict=True):
            info = row.extra_info
            for s_idx, cand in enumerate(out.outputs):
                assert_no_mid_sequence_stop_tokens(
                    cand.token_ids,
                    stop_token_ids,
                    context=f"{task}/{variant_name}/{info.prompt_id}/sample={s_idx}",
                )
                res = verify_completion(task.value, cand.text, row.reward_model.ground_truth)
                tok_len = len(cand.token_ids)
                stop_reason = str(cand.finish_reason)
                mode = tag_failure_mode(
                    cand.text,
                    res.score,
                    stop_reason=stop_reason,
                    completion_len=tok_len,
                    max_tokens=max_resp_tokens,
                )
                records.append(
                    EvalRolloutRecord(
                        prompt_id=info.prompt_id,
                        difficulty=info.difficulty,
                        sample_idx=s_idx,
                        completion=cand.text,
                        reward=res.score,
                        parse_ok=res.parse_ok,
                        completion_len=tok_len,
                        stop_reason=stop_reason,
                        failure_mode=mode,
                    )
                )
        return records

    with tempfile.TemporaryDirectory(prefix=_BRIDGE_TMP_PREFIX) as tmp_root:
        variant_dirs: dict[SvdBridgeVariant, Path] = {}
        for var in _ALL_VARIANTS:
            dst_dir = Path(tmp_root) / var.value
            meta = build_modified_lora_adapter(
                resolved_adapter,
                dst_dir,
                variant=var,
                mid_band=mid_band,
                track1_scale=track1_scale,
                chord_scale=chord_scale,
            )
            variant_dirs[var] = dst_dir
            if var is SvdBridgeVariant.MUTE_TRACK1_MID:
                resolved_mid_band = (int(meta["mid_band"][0]), int(meta["mid_band"][1]))
            logger.info("Materialized bridge adapter '%s': %s", var.value, meta)

        llm = LLM(
            model=str(cfg.model.hf_path),
            dtype=str(cfg.model.dtype),
            enable_lora=True,
            max_loras=_MAX_LORAS,
            max_lora_rank=max(_MAX_LORA_RANK, adapter_cfg.r),
            gpu_memory_utilization=_VLLM_GPU_MEMORY_UTILIZATION,
            max_model_len=int(cfg.model.max_prompt_tokens) + max_resp_tokens,
        )
        tokenizer = llm.get_tokenizer()
        stop_token_ids = resolve_stop_token_ids(tokenizer, stop_policy_for_template(tpl))

        def _sampling_params(seed: int) -> Any:
            return build_sampling_params(
                tokenizer,
                tpl,
                n=n_samples,
                temperature=sampling_temp,
                top_p=sampling_top_p,
                max_tokens=max_resp_tokens,
                seed=seed,
                stop_token_ids=stop_token_ids,
            )

        full_lora_req: Any = None
        for lora_id, var in enumerate(_ALL_VARIANTS, start=1):
            lora_req = LoRARequest(var.value, lora_id, str(variant_dirs[var]))
            if var is SvdBridgeVariant.FULL:
                full_lora_req = lora_req
            logger.info(
                "Evaluating variant '%s' (%d prompts x n=%d, seed=%d)...",
                var.value,
                len(prompts),
                n_samples,
                variant_seeds[var.value],
            )
            outputs = llm.generate(
                prompts, _sampling_params(variant_seeds[var.value]), lora_request=lora_req
            )
            rollouts_by_variant[var.value] = _grade_outputs(outputs, stop_token_ids, var.value)

        # Null control: fresh independent draw of `full` (same loaded LoRA, distinct seed)
        # to measure regression-to-the-mean on `trap_0of8` and baseline `max(full, full_null)`.
        logger.info(
            "Evaluating null control '%s' (%d prompts x n=%d, seed=%d)...",
            SVD_BRIDGE_NULL_VARIANT,
            len(prompts),
            n_samples,
            null_sampling_seed,
        )
        null_outputs = llm.generate(
            prompts, _sampling_params(null_sampling_seed), lora_request=full_lora_req
        )
        rollouts_by_variant[SVD_BRIDGE_NULL_VARIANT] = _grade_outputs(
            null_outputs, stop_token_ids, SVD_BRIDGE_NULL_VARIANT
        )

    summary, unlocked_md = evaluate_bridge_results(
        dataset,
        rollouts_by_variant,
        task=task,
        val_file=str(eval_path),
        adapter=str(adapter_path),
        mid_band=resolved_mid_band,
        track1_scale=track1_scale,
        chord_scale=chord_scale,
        n_samples=n_samples,
        sampling_temperature=sampling_temp,
        sampling_top_p=sampling_top_p,
        sampling_seed=sampling_seed,
        null_sampling_seed=null_sampling_seed,
        variant_seeds=variant_seeds,
    )

    tag = bridge_adapter_tag(adapter_path)
    out_override = optional_path(bridge_cfg.get("out_dir"))
    out_dir = out_override if out_override is not None else ws.svd_bridge_dir(task=task, tag=tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    for var_name, recs in rollouts_by_variant.items():
        write_jsonl(out_dir / f"rollouts_{var_name}.jsonl", recs)
    write_json(out_dir / SUMMARY_FILENAME, summary.to_row())
    (out_dir / UNLOCKED_EXAMPLES_FILENAME).write_text(unlocked_md, encoding=TEXT_ENCODING)
    logger.info("SVD bridge summary -> %s:\n%s", out_dir, dumps_pretty(summary.to_row()))


if __name__ == "__main__":
    main()
