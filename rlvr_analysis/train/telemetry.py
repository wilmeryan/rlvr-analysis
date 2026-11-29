"""Lightweight CPU-friendly telemetry for LoRA weight geometry, live checkpoint pruning, and rollout metrics.

Designed with zero heavy GPU dependencies (reads BF16/F16/F32 `.safetensors` directly via `struct` + `numpy`)
so all telemetry and pruning paths are fast and 100% unit-testable on CPU before renting GPUs.
"""

from __future__ import annotations

import contextlib
import gzip
import json
import re
import shutil
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from rlvr_analysis.config import ATTN_LORA_MODULES, MLP_LORA_MODULES, LoraMaskKind, RunPaths

_LORA_KEY_RE = re.compile(r"^(?P<prefix>.+?)\.lora_(?P<ab>[AB])(?:\.[^.]+)?\.weight$")
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(?P<layer>\d+)(?:\.|$)")
_KK_N_RE = re.compile(r"You meet (\d+) inhabitants:", flags=re.IGNORECASE)
_LOG_STEP_RE = re.compile(r"(?:global_step|step)\s*[:=]\s*(\d+)", flags=re.IGNORECASE)
_LOG_KV_RE = re.compile(r"([A-Za-z0-9_./-]+)\s*[:=]\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")


def load_safetensors_as_fp32(path: Path) -> dict[str, np.ndarray]:
    """Read a `.safetensors` file (BF16, F16, F32, or F64) into FP32 NumPy arrays without PyTorch."""
    with path.open("rb") as fh:
        header_size_bytes = fh.read(8)
        if len(header_size_bytes) != 8:
            raise ValueError(f"Invalid safetensors header in {path}")
        (header_len,) = struct.unpack("<Q", header_size_bytes)
        header = json.loads(fh.read(header_len).decode("utf-8"))
        body_start = 8 + header_len

        tensors: dict[str, np.ndarray] = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype = str(meta["dtype"])
            shape = tuple(int(d) for d in meta["shape"])
            begin, end = (int(x) for x in meta["data_offsets"])
            fh.seek(body_start + begin)
            raw = fh.read(end - begin)

            if dtype == "F32":
                arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
            elif dtype == "BF16":
                u32 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
                arr = u32.view("<f4").copy()
            elif dtype == "F64":
                arr = np.frombuffer(raw, dtype="<f8").astype(np.float32)
            else:
                raise ValueError(f"Unsupported safetensors dtype '{dtype}' for tensor '{name}'")

            tensors[name] = arr.reshape(shape)
    return tensors


def save_safetensors_numpy(
    tensors: dict[str, np.ndarray],
    path: Path,
    dtype: str = "BF16",
) -> None:
    """Serialize NumPy arrays into `.safetensors` format (used by CPU tests and lightweight tools)."""
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0

    for name in sorted(tensors.keys()):
        arr_f32 = np.asarray(tensors[name], dtype=np.float32)
        if dtype == "BF16":
            u32 = arr_f32.view("<u4")
            rounding = 0x7FFF + ((u32 >> 16) & 1)
            raw = ((u32 + rounding) >> 16).astype("<u2").tobytes()
        elif dtype == "F16":
            raw = arr_f32.astype("<f2").tobytes()
        elif dtype == "F32":
            raw = arr_f32.astype("<f4").tobytes()
        else:
            raise ValueError(f"Unsupported output dtype '{dtype}'")

        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": list(arr_f32.shape), "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad_len = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad_len

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)


def _group_lora_pairs(tensors: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    pairs: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    for key, arr in tensors.items():
        m = _LORA_KEY_RE.match(key)
        if m:
            pairs[m.group("prefix")][m.group("ab")] = arr
    return pairs


def compute_lora_step_stats(
    step0_dir: Path,
    stepk_dir: Path,
    step: int,
) -> list[dict[str, Any]]:
    """Compute per-(layer, module) LoRA rotation, norm, and exact low-rank SVD telemetry."""
    cfg_path = stepk_dir / "adapter_config.json"
    if not cfg_path.exists():
        cfg_path = step0_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    rank = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scaling = alpha / max(rank, 1)

    t0 = _group_lora_pairs(load_safetensors_as_fp32(step0_dir / "adapter_model.safetensors"))
    tk = _group_lora_pairs(load_safetensors_as_fp32(stepk_dir / "adapter_model.safetensors"))

    rows: list[dict[str, Any]] = []
    for prefix in sorted(tk.keys()):
        if (
            "A" not in tk[prefix]
            or "B" not in tk[prefix]
            or prefix not in t0
            or "A" not in t0[prefix]
        ):
            continue
        a0 = t0[prefix]["A"]
        ak = tk[prefix]["A"]
        bk = tk[prefix]["B"]

        layer_m = _LAYER_RE.search(prefix)
        layer = int(layer_m.group("layer")) if layer_m else -1
        module = prefix.rsplit(".", 1)[-1]

        norm_a0 = float(np.linalg.norm(a0))
        norm_a = float(np.linalg.norm(ak))
        norm_b = float(np.linalg.norm(bk))
        norm_a_delta = float(np.linalg.norm(ak - a0))
        cos_a_a0 = float(np.sum(ak * a0) / max(norm_a * norm_a0, 1e-12))

        if norm_a0 > 0.0 and norm_a > 0.0:
            q0, _ = np.linalg.qr(a0.T, mode="reduced")
            proj_energy = float(np.sum((q0.T @ ak.T) ** 2))
            subspace_overlap_a0 = min(1.0, max(0.0, proj_energy / max(norm_a * norm_a, 1e-12)))
        else:
            subspace_overlap_a0 = 0.0

        if norm_b > 0.0 and norm_a > 0.0:
            _, r_b = np.linalg.qr(bk, mode="reduced")
            _, r_a = np.linalg.qr(ak.T, mode="reduced")
            s = scaling * np.linalg.svd(r_b @ r_a.T, compute_uv=False)
            sq_sum = float(np.sum(s * s))
            norm_ba = float(np.sqrt(sq_sum))
            sigma_1 = float(s[0]) if s.size > 0 else 0.0
            stable_rank = float(sq_sum / max(sigma_1 * sigma_1, 1e-24)) if sigma_1 > 0.0 else 0.0
        else:
            norm_ba = 0.0
            sigma_1 = 0.0
            stable_rank = 0.0

        rows.append(
            {
                "step": int(step),
                "layer": layer,
                "module": module,
                "rank": rank,
                "alpha": alpha,
                "norm_B": round(norm_b, 6),
                "norm_A": round(norm_a, 6),
                "norm_A_delta": round(norm_a_delta, 6),
                "cos_A_A0": round(cos_a_a0, 6),
                "subspace_overlap_A0": round(subspace_overlap_a0, 6),
                "norm_BA": round(norm_ba, 6),
                "sigma_1": round(sigma_1, 6),
                "stable_rank": round(stable_rank, 6),
            }
        )

    rows.sort(key=lambda r: (r["layer"], r["module"]))
    return rows


def append_lora_stats_if_missing(
    lora_stats_path: Path,
    step0_dir: Path,
    stepk_dir: Path,
    step: int,
) -> bool:
    """Append per-module LoRA stats for `step` to `lora_stats.jsonl` if not already logged."""
    if not (step0_dir / "adapter_model.safetensors").exists():
        return False
    if not (stepk_dir / "adapter_model.safetensors").exists():
        return False

    logged_steps: set[int] = set()
    if lora_stats_path.exists():
        with lora_stats_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    with contextlib.suppress(Exception):
                        logged_steps.add(int(json.loads(line)["step"]))
    if int(step) in logged_steps:
        return False

    stats = compute_lora_step_stats(step0_dir=step0_dir, stepk_dir=stepk_dir, step=int(step))
    if not stats:
        return False
    lora_stats_path.parent.mkdir(parents=True, exist_ok=True)
    with lora_stats_path.open("a", encoding="utf-8") as fh:
        for row in stats:
            fh.write(json.dumps(row) + "\n")
    return True


def archive_and_prune_checkpoints(
    ckpt_dir: Path,
    milestone_steps: set[int],
    lora_stats_path: Path | None = None,
    is_final: bool = False,
) -> list[int]:
    """Archive milestone PEFT adapters, log LoRA stats, and bound FSDP/optimizer disk usage."""
    if not ckpt_dir.exists():
        return []

    step_pairs: list[tuple[int, Path]] = []
    for d in ckpt_dir.glob("global_step_*"):
        if d.is_dir():
            with contextlib.suppress(ValueError):
                step_pairs.append((int(d.name.replace("global_step_", "")), d))

    if not step_pairs:
        return []

    step_pairs.sort(key=lambda x: x[0])
    max_step, max_dir = step_pairs[-1]
    run_paths = RunPaths(ckpt_dir.parent)
    step0_dir = run_paths.step0_dir
    processed: list[int] = []

    to_process = step_pairs if is_final else step_pairs[:-1]
    for step, step_dir in to_process:
        adapter_src = step_dir / "actor" / "lora_adapter"
        if adapter_src.exists():
            if lora_stats_path is not None:
                append_lora_stats_if_missing(lora_stats_path, step0_dir, adapter_src, step)
            if step in milestone_steps:
                dst = run_paths.step_ckpt_dir(step)
                if not dst.exists():
                    shutil.copytree(adapter_src, dst)
        processed.append(step)
        if step < max_step:
            shutil.rmtree(step_dir, ignore_errors=True)

    latest_dir = run_paths.latest_ckpt_dir
    if is_final and max_dir.exists():
        if latest_dir.is_symlink() or latest_dir.is_file():
            latest_dir.unlink()
        elif latest_dir.exists():
            shutil.rmtree(latest_dir, ignore_errors=True)
        shutil.move(str(max_dir), str(latest_dir))
    elif not is_final and max_dir.exists():
        max_adapter = max_dir / "actor" / "lora_adapter"
        if (max_adapter / "adapter_config.json").exists() and (
            max_adapter / "adapter_model.safetensors"
        ).exists():
            if lora_stats_path is not None:
                append_lora_stats_if_missing(lora_stats_path, step0_dir, max_adapter, max_step)
            max_dst = run_paths.step_ckpt_dir(max_step)
            if max_step in milestone_steps and not max_dst.exists():
                shutil.copytree(max_adapter, max_dst)

    return processed


def parse_verl_train_log(train_log_path: Path) -> dict[int, dict[str, float]]:
    """Extract per-step scalar telemetry (KL, entropy, grad_norm) from `verl` console output."""
    if not train_log_path.exists():
        return {}

    by_step: dict[int, dict[str, float]] = defaultdict(dict)
    key_aliases = {
        "actor/ppo_kl": "kl_sampler_learner",
        "rollout/kl": "kl_sampler_learner",
        "actor/kl_loss": "kl_sampler_learner",
        "kl_sampler_learner": "kl_sampler_learner",
        "actor/entropy": "entropy",
        "actor/entropy_loss": "entropy",
        "entropy": "entropy",
        "actor/grad_norm": "grad_norm",
        "grad_norm": "grad_norm",
    }

    with train_log_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            sm = _LOG_STEP_RE.search(line)
            if not sm:
                continue
            step = int(sm.group(1))
            for km in _LOG_KV_RE.finditer(line):
                raw_k, raw_v = km.group(1), km.group(2)
                for suffix, canonical in key_aliases.items():
                    if raw_k == suffix or raw_k.endswith("/" + suffix):
                        with contextlib.suppress(ValueError):
                            by_step[step][canonical] = round(float(raw_v), 6)
    return by_step


def _infer_difficulty(rec: dict[str, Any], prompt: str) -> str:
    if rec.get("difficulty"):
        return str(rec["difficulty"])
    extra = rec.get("extra_info")
    if isinstance(extra, dict) and extra.get("difficulty"):
        return str(extra["difficulty"])
    matches = _KK_N_RE.findall(prompt)
    if matches:
        n = int(matches[-1])
        return f"n={n}" if n <= 6 else f"n={n}_ood"
    return "unknown"


def build_rollout_metrics_jsonl(
    rollout_train_dir: Path,
    out_metrics_path: Path,
    train_log_path: Path | None = None,
    group_size: int = 8,
) -> int:
    """Aggregate archived training rollouts (+ optional `train.log` scalars) into `metrics.jsonl`."""
    if not rollout_train_dir.exists():
        return 0

    def _file_step_key(p: Path) -> tuple[int, str]:
        stem = p.name.replace(".jsonl.gz", "").replace(".jsonl", "")
        digits = "".join(ch for ch in stem if ch.isdigit())
        return (int(digits) if digits else 0, p.name)

    files = sorted(
        list(rollout_train_dir.glob("*.jsonl.gz")) + list(rollout_train_dir.glob("*.jsonl")),
        key=_file_step_key,
    )
    if not files:
        return 0

    log_scalars = parse_verl_train_log(train_log_path) if train_log_path is not None else {}
    metrics_rows: list[dict[str, Any]] = []

    for idx, path in enumerate(files, 1):
        parsed_step, _ = _file_step_key(path)
        step = parsed_step if parsed_step > 0 else idx

        opener = gzip.open if path.suffix == ".gz" else open
        records: list[dict[str, Any]] = []
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    records.append(json.loads(line))
        if not records:
            continue

        if "step" in records[0]:
            with contextlib.suppress(TypeError, ValueError):
                step = int(records[0]["step"])

        scores: list[float] = []
        parse_oks: list[float] = []
        len_correct: list[int] = []
        len_incorrect: list[int] = []
        by_prompt_scores: dict[str, list[float]] = defaultdict(list)
        by_diff_scores: dict[str, list[float]] = defaultdict(list)

        for rec in records:
            prompt = str(rec.get("input", rec.get("prompt", "")))
            completion = str(rec.get("output", rec.get("completion", "")))
            score = float(rec.get("score", rec.get("reward", 0.0)))
            scores.append(score)
            if "parse_ok" in rec:
                parse_oks.append(1.0 if bool(rec["parse_ok"]) else 0.0)

            tok_len = (
                int(rec["completion_len"])
                if "completion_len" in rec and rec["completion_len"] is not None
                else max(1, len(completion.encode("utf-8")) // 4)
            )
            if score >= 0.5:
                len_correct.append(tok_len)
            else:
                len_incorrect.append(tok_len)

            by_prompt_scores[prompt].append(score)
            diff = _infer_difficulty(rec, prompt)
            if diff != "unknown":
                by_diff_scores[diff].append(score)

        groups = [g for g in by_prompt_scores.values() if len(g) >= 2]
        if not groups and group_size >= 2 and len(scores) >= group_size:
            groups = [
                scores[i : i + group_size]
                for i in range(0, len(scores) - group_size + 1, group_size)
            ]

        if groups:
            all_zero = sum(1 for g in groups if all(s < 0.5 for s in g)) / len(groups)
            all_one = sum(1 for g in groups if all(s >= 0.5 for s in g)) / len(groups)
            zero_var = all_zero + all_one
        else:
            all_zero = all_one = zero_var = 0.0

        row: dict[str, Any] = {
            "step": step,
            "n_rollouts": len(scores),
            "reward_mean": round(sum(scores) / len(scores), 4),
            "parse_ok_rate": (round(sum(parse_oks) / len(parse_oks), 4) if parse_oks else None),
            "all_zero_group_frac": round(all_zero, 4),
            "all_one_group_frac": round(all_one, 4),
            "zero_var_group_frac": round(zero_var, 4),
            "len_correct": round(sum(len_correct) / len(len_correct), 1) if len_correct else None,
            "len_incorrect": (
                round(sum(len_incorrect) / len(len_incorrect), 1) if len_incorrect else None
            ),
        }
        if by_diff_scores:
            row["reward_by_difficulty"] = {
                k: round(sum(v) / len(v), 4) for k, v in sorted(by_diff_scores.items())
            }
        if step in log_scalars:
            row.update(log_scalars[step])
        metrics_rows.append(row)

    metrics_rows.sort(key=lambda r: r["step"])
    out_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with out_metrics_path.open("w", encoding="utf-8") as fh:
        for r in metrics_rows:
            fh.write(json.dumps(r) + "\n")
    return len(metrics_rows)


def compare_lora_checkpoints(ckpt_a: Path, ckpt_b: Path) -> list[dict[str, Any]]:
    """Compute exact per-(layer, module) cos(ΔW_a, ΔW_b) and read-subspace overlap in O(r_a r_b d)."""
    cfg_a = json.loads((ckpt_a / "adapter_config.json").read_text(encoding="utf-8"))
    cfg_b = json.loads((ckpt_b / "adapter_config.json").read_text(encoding="utf-8"))
    sa = float(cfg_a["lora_alpha"]) / max(int(cfg_a["r"]), 1)
    sb = float(cfg_b["lora_alpha"]) / max(int(cfg_b["r"]), 1)

    ta = _group_lora_pairs(load_safetensors_as_fp32(ckpt_a / "adapter_model.safetensors"))
    tb = _group_lora_pairs(load_safetensors_as_fp32(ckpt_b / "adapter_model.safetensors"))

    rows: list[dict[str, Any]] = []
    for prefix in sorted(set(ta.keys()) & set(tb.keys())):
        if (
            "A" not in ta[prefix]
            or "B" not in ta[prefix]
            or "A" not in tb[prefix]
            or "B" not in tb[prefix]
        ):
            continue

        aa, ba = ta[prefix]["A"], ta[prefix]["B"]
        ab, bb = tb[prefix]["A"], tb[prefix]["B"]

        layer_m = _LAYER_RE.search(prefix)
        layer = int(layer_m.group("layer")) if layer_m else -1
        module = prefix.rsplit(".", 1)[-1]

        norm_wa = float(np.sqrt(max(0.0, (sa * sa) * float(np.sum((ba.T @ ba) * (aa @ aa.T))))))
        norm_wb = float(np.sqrt(max(0.0, (sb * sb) * float(np.sum((bb.T @ bb) * (ab @ ab.T))))))
        inner = (sa * sb) * float(np.sum((ba.T @ bb) * (aa @ ab.T)))
        cos_dw = (
            float(inner / max(norm_wa * norm_wb, 1e-12)) if (norm_wa > 0 and norm_wb > 0) else 0.0
        )

        if np.linalg.norm(aa) > 0 and np.linalg.norm(ab) > 0:
            qa, _ = np.linalg.qr(aa.T, mode="reduced")
            qb, _ = np.linalg.qr(ab.T, mode="reduced")
            denom = max(min(qa.shape[1], qb.shape[1]), 1)
            read_overlap = min(1.0, max(0.0, float(np.sum((qa.T @ qb) ** 2)) / denom))
        else:
            read_overlap = 0.0

        rows.append(
            {
                "layer": layer,
                "module": module,
                "norm_BA_a": round(norm_wa, 6),
                "norm_BA_b": round(norm_wb, 6),
                "cos_delta_W": round(cos_dw, 6),
                "read_subspace_overlap": round(read_overlap, 6),
            }
        )

    rows.sort(key=lambda r: (r["layer"], r["module"]))
    return rows


def create_masked_lora_adapter(
    src_adapter_dir: Path,
    dst_adapter_dir: Path,
    mask_spec: str,
) -> dict[str, int]:
    """Write a surgical knockout copy of a PEFT adapter with selected `lora_B` matrices zeroed."""
    spec = mask_spec.strip().lower()

    def _should_zero(layer: int, module: str) -> bool:
        if spec == LoraMaskKind.DROP_ATTN.value:
            return module in ATTN_LORA_MODULES
        if spec == LoraMaskKind.DROP_MLP.value:
            return module in MLP_LORA_MODULES
        if spec.startswith("drop_layers:"):
            lo_s, hi_s = spec.split(":", 1)[1].split("-", 1)
            return int(lo_s) <= layer <= int(hi_s)
        if spec.startswith("keep_layers:"):
            lo_s, hi_s = spec.split(":", 1)[1].split("-", 1)
            return not (int(lo_s) <= layer <= int(hi_s))
        raise ValueError(
            f"Unsupported lora_mask '{mask_spec}'. Expected '{LoraMaskKind.DROP_ATTN}', "
            f"'{LoraMaskKind.DROP_MLP}', 'drop_layers:L1-L2', or 'keep_layers:L1-L2'."
        )

    tensors = load_safetensors_as_fp32(src_adapter_dir / "adapter_model.safetensors")
    out_tensors: dict[str, np.ndarray] = {}
    kept, zeroed = 0, 0

    for key, arr in tensors.items():
        m = _LORA_KEY_RE.match(key)
        if m and m.group("ab") == "B":
            prefix = m.group("prefix")
            layer_m = _LAYER_RE.search(prefix)
            layer = int(layer_m.group("layer")) if layer_m else -1
            module = prefix.rsplit(".", 1)[-1]
            if _should_zero(layer, module):
                out_tensors[key] = np.zeros_like(arr, dtype=np.float32)
                zeroed += 1
            else:
                out_tensors[key] = arr
                kept += 1
        else:
            out_tensors[key] = arr

    dst_adapter_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_adapter_dir / "adapter_config.json", dst_adapter_dir / "adapter_config.json")
    save_safetensors_numpy(out_tensors, dst_adapter_dir / "adapter_model.safetensors", dtype="BF16")
    return {"kept_modules": kept, "zeroed_modules": zeroed}


EVAL_TABLE_COLUMNS: tuple[str, ...] = (
    "step",
    "prompt_id",
    "difficulty",
    "score",
    "parse_ok",
    "failure_mode",
    "completion_len",
    "completion_preview",
)


def sample_eval_rollout_table_rows(
    records: list[dict[str, Any]],
    max_rows: int = 24,
    step: int | None = None,
    preview_chars: int = 1600,
) -> list[list[Any]]:
    """Build stratified W&B Table rows balancing `(difficulty, pass/fail)` across distinct prompts."""
    if max_rows <= 0 or not records:
        return []

    buckets: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        if int(rec.get("sample_idx", 0)) != 0:
            continue
        prompt = str(rec.get("input", rec.get("prompt", "")))
        diff = _infer_difficulty(rec, prompt)
        score = float(rec.get("reward", rec.get("score", 0.0)))
        rec_copy = dict(rec)
        rec_copy.setdefault("_fallback_id", f"item_{idx:04d}")
        rec_copy["_resolved_diff"] = diff
        rec_copy["_resolved_score"] = score
        buckets[(diff, int(score >= 0.5))].append(rec_copy)

    selected: list[dict[str, Any]] = []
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

    rows: list[list[Any]] = []
    for rec in selected:
        completion = str(rec.get("completion", rec.get("output", "")))
        row_step = step if step is not None else int(rec.get("step", 0))
        tok_len = int(rec.get("completion_len") or max(1, len(completion.encode("utf-8")) // 4))
        rows.append(
            [
                row_step,
                str(rec.get("prompt_id", rec["_fallback_id"])),
                str(rec["_resolved_diff"]),
                round(float(rec["_resolved_score"]), 4),
                bool(rec.get("parse_ok", True)),
                str(
                    rec.get("failure_mode", "correct" if rec["_resolved_score"] >= 0.5 else "wrong")
                ),
                tok_len,
                completion[:preview_chars],
            ]
        )
    return rows


def collect_verl_eval_table_rows(
    rollouts_eval_dir: Path,
    milestone_steps: set[int] | None = None,
    per_step_rows: int = 8,
) -> list[list[Any]]:
    """Sample stratified eval rollouts across `verl`'s `rollouts_eval/*.jsonl` milestone dumps."""
    if not rollouts_eval_dir.exists():
        return []

    def _step_of(p: Path) -> int:
        digits = "".join(ch for ch in p.stem if ch.isdigit())
        return int(digits) if digits else -1

    files = sorted(rollouts_eval_dir.glob("*.jsonl"), key=lambda p: (_step_of(p), p.name))
    if not files:
        return []

    out_rows: list[list[Any]] = []
    for idx, path in enumerate(files):
        f_step = _step_of(path)
        if (
            milestone_steps
            and f_step >= 0
            and f_step not in milestone_steps
            and idx not in (0, len(files) - 1)
        ):
            continue
        recs: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    with contextlib.suppress(Exception):
                        recs.append(json.loads(line))
        out_rows.extend(
            sample_eval_rollout_table_rows(
                recs, max_rows=per_step_rows, step=(f_step if f_step >= 0 else idx)
            )
        )
    return out_rows


def log_eval_table_to_wandb(
    rows: list[list[Any]],
    *,
    project: str,
    entity: str | None,
    name: str,
    group: str,
    tags: list[str],
    table_key: str = "eval/rollout_samples",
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
        init_kwargs["resume"] = "allow"

    wb_run = wandb.init(**init_kwargs)
    try:
        df_table = pd.DataFrame(rows, columns=list(EVAL_TABLE_COLUMNS))
        table = wandb.Table(dataframe=df_table)
        payload: dict[str, Any] = {table_key: table}
        if summary_metrics:
            payload.update(summary_metrics)
        wb_run.log(payload)
    finally:
        wb_run.finish()
    return True
