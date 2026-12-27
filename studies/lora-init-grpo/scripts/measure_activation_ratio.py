#!/usr/bin/env python3
"""Measure empirical forward-pass activation norm ratios for RLVR LoRA adapters.

Splits trained A = A_0 + Delta_A (where A_0 is the exact Step-0 initialization with B_0 = 0)
and runs a forward pass of the adapted Qwen3-8B-Base model (W_0 + (alpha/r) B A) in BF16,
accumulating exact float32 activation norms via forward hooks across all 252 LoRA matrices:

  - ||Delta_A x||_2 / ||A_0 x||_2
  - ||B Delta_A x||_2 / ||B A_0 x||_2   (via thin QR of B for numerical precision & speed)
  - ||Delta_A||_F / ||A_0||_F           (weight-space baseline)
  - ||B Delta_A||_F / ||B A_0||_F       (weight-space baseline)
  - Effective directional alignment and amplification factor (activation ratio / weight ratio)

Reported separately for prompt tokens, on-policy completion tokens (from archived
rollouts_eval/*.jsonl), and all tokens combined, aggregated across:
  (a) all_252           — all 252 LoRA matrices (36 layers x 7 projections)
  (b) l12_23_mlp        — layers 12-23 gate_proj, up_proj, down_proj (36 matrices)
  (c) l12_23_down_proj  — layers 12-23 down_proj (12 matrices)
  (d) l17_down_proj     — layer 17 down_proj (1 matrix)
  (plus breakdown subsets: l12_23_all, l12_23_up_proj, l12_23_gate_proj, l12_23_attn)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

HF_DATASET_REPO = "wilyan/rlvr-analysis-artifacts"
BASE_MODEL_ID = "Qwen/Qwen3-8B-Base"
MLP_PROJS = {"gate_proj", "up_proj", "down_proj"}
ATTN_PROJS = {"q_proj", "k_proj", "v_proj", "o_proj"}
SPLITS = ("all", "prompt", "completion")
LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(mlp|self_attn)\.([a-z_]+)$")
EPS = 1e-12


@dataclass(frozen=True)
class CheckpointSpec:
    name: str
    run: str
    step: int
    task: str
    parquet_path: str


DEFAULT_SPECS = [
    CheckpointSpec(
        name="post1_kk_r1_s1_step200",
        run="post1_kk_r1_s1",
        step=200,
        task="kk",
        parquet_path="data/processed/kk_val_200.parquet",
    ),
    CheckpointSpec(
        name="post1_kk_r1_s1_step250",
        run="post1_kk_r1_s1",
        step=250,
        task="kk",
        parquet_path="data/processed/kk_val_200.parquet",
    ),
    CheckpointSpec(
        name="post1_kk_r32_s1_step150",
        run="post1_kk_r32_s1",
        step=150,
        task="kk",
        parquet_path="data/processed/kk_val_200.parquet",
    ),
    CheckpointSpec(
        name="post1_math_r1_s1_step200",
        run="post1_math_r1_s1",
        step=200,
        task="math",
        parquet_path="data/processed/math_val_200.parquet",
    ),
]


@dataclass
class SplitAccum:
    n_tokens: int = 0
    sum_sq_a0: float = 0.0
    sum_sq_da: float = 0.0
    sum_sq_a: float = 0.0
    sum_dot_a0_da: float = 0.0
    sum_n_a0: float = 0.0
    sum_n_da: float = 0.0
    sum_sq_ba0: float = 0.0
    sum_sq_bda: float = 0.0
    sum_sq_ba: float = 0.0
    sum_n_ba0: float = 0.0
    sum_n_bda: float = 0.0
    sum_sq_x: float = 0.0
    sum_sq_w0: float = 0.0
    ratios_a: list[np.ndarray] = field(default_factory=list)
    ratios_ba: list[np.ndarray] = field(default_factory=list)

    def add(
        self,
        a0_sq: torch.Tensor,
        da_sq: torch.Tensor,
        a_sq: torch.Tensor,
        dot_a0_da: torch.Tensor,
        ba0_sq: torch.Tensor,
        bda_sq: torch.Tensor,
        ba_sq: torch.Tensor,
        x_sq: torch.Tensor,
        w0_sq: torch.Tensor,
    ) -> None:
        n = int(a0_sq.numel())
        if n == 0:
            return
        a0_n = torch.sqrt(a0_sq.clamp_min(0.0))
        da_n = torch.sqrt(da_sq.clamp_min(0.0))
        ba0_n = torch.sqrt(ba0_sq.clamp_min(0.0))
        bda_n = torch.sqrt(bda_sq.clamp_min(0.0))

        self.n_tokens += n
        self.sum_sq_a0 += float(a0_sq.sum().item())
        self.sum_sq_da += float(da_sq.sum().item())
        self.sum_sq_a += float(a_sq.sum().item())
        self.sum_dot_a0_da += float(dot_a0_da.sum().item())
        self.sum_n_a0 += float(a0_n.sum().item())
        self.sum_n_da += float(da_n.sum().item())
        self.sum_sq_ba0 += float(ba0_sq.sum().item())
        self.sum_sq_bda += float(bda_sq.sum().item())
        self.sum_sq_ba += float(ba_sq.sum().item())
        self.sum_n_ba0 += float(ba0_n.sum().item())
        self.sum_n_bda += float(bda_n.sum().item())
        self.sum_sq_x += float(x_sq.sum().item())
        self.sum_sq_w0 += float(w0_sq.sum().item())

        self.ratios_a.append((da_n / a0_n.clamp_min(EPS)).cpu().numpy().astype(np.float32))
        self.ratios_ba.append((bda_n / ba0_n.clamp_min(EPS)).cpu().numpy().astype(np.float32))

    def finalize(
        self,
        *,
        norm_a0: float,
        norm_da: float,
        weight_ratio_a: float,
        weight_ratio_ba: float,
        scale: float,
    ) -> dict[str, float]:
        n = max(self.n_tokens, 1)
        rms_a0 = math.sqrt(self.sum_sq_a0 / n)
        rms_da = math.sqrt(self.sum_sq_da / n)
        rms_ba0 = math.sqrt(self.sum_sq_ba0 / n)
        rms_bda = math.sqrt(self.sum_sq_bda / n)
        rms_ba = math.sqrt(self.sum_sq_ba / n)
        rms_x = math.sqrt(self.sum_sq_x / n)
        rms_w0 = math.sqrt(self.sum_sq_w0 / n)

        rms_ratio_a = rms_da / max(rms_a0, EPS)
        mean_norm_ratio_a = self.sum_n_da / max(self.sum_n_a0, EPS)
        rms_ratio_ba = rms_bda / max(rms_ba0, EPS)
        mean_norm_ratio_ba = self.sum_n_bda / max(self.sum_n_ba0, EPS)

        ra = np.concatenate(self.ratios_a) if self.ratios_a else np.array([0.0], dtype=np.float32)
        rba = (
            np.concatenate(self.ratios_ba) if self.ratios_ba else np.array([0.0], dtype=np.float32)
        )
        qa = np.percentile(ra, [10, 25, 50, 75, 90])
        qba = np.percentile(rba, [10, 25, 50, 75, 90])

        # Effective alignment: RMS(||A x||) / (||A||_F * RMS(||x||))
        # Equals sqrt(mean cos^2) weighted by ||x||^2; for random A_0, equals 1 / sqrt(d_in).
        align_a0 = rms_a0 / max(norm_a0 * rms_x, EPS)
        align_da = rms_da / max(norm_da * rms_x, EPS)
        cos_act_a0_da = self.sum_dot_a0_da / max(math.sqrt(self.sum_sq_a0 * self.sum_sq_da), EPS)

        return {
            "n_tokens": self.n_tokens,
            "rms_ratio_a": rms_ratio_a,
            "mean_norm_ratio_a": mean_norm_ratio_a,
            "tok_median_ratio_a": float(qa[2]),
            "tok_mean_ratio_a": float(np.mean(ra)),
            "tok_p25_ratio_a": float(qa[1]),
            "tok_p75_ratio_a": float(qa[3]),
            "tok_p90_ratio_a": float(qa[4]),
            "rms_ratio_ba": rms_ratio_ba,
            "mean_norm_ratio_ba": mean_norm_ratio_ba,
            "tok_median_ratio_ba": float(qba[2]),
            "tok_mean_ratio_ba": float(np.mean(rba)),
            "tok_p25_ratio_ba": float(qba[1]),
            "tok_p75_ratio_ba": float(qba[3]),
            "tok_p90_ratio_ba": float(qba[4]),
            "amplification_a": rms_ratio_a / max(weight_ratio_a, EPS),
            "amplification_ba": rms_ratio_ba / max(weight_ratio_ba, EPS),
            "align_a0": align_a0,
            "align_da": align_da,
            "align_gain": align_da / max(align_a0, EPS),
            "cos_act_a0_da": cos_act_a0_da,
            "rms_ba_over_w0": (scale * rms_ba) / max(rms_w0, EPS),
            "rms_ba0_over_w0": (scale * rms_ba0) / max(rms_w0, EPS),
            "rms_bda_over_w0": (scale * rms_bda) / max(rms_w0, EPS),
        }


def stratified_indices(difficulties: list[str], n_total: int, seed: int = 42) -> list[int]:
    """Select n_total indices proportionally across difficulty buckets."""
    rng = np.random.default_rng(seed)
    by_diff: dict[str, list[int]] = defaultdict(list)
    for idx, d in enumerate(difficulties):
        by_diff[d].append(idx)
    if n_total >= len(difficulties):
        return list(range(len(difficulties)))

    n_all = len(difficulties)
    keys = sorted(by_diff.keys())
    raw = {k: len(by_diff[k]) * n_total / n_all for k in keys}
    counts = {k: math.floor(raw[k]) for k in keys}
    rem = n_total - sum(counts.values())
    for k in sorted(keys, key=lambda k: -(raw[k] - counts[k]))[:rem]:
        counts[k] += 1

    chosen: list[int] = []
    for k in keys:
        pool = np.array(by_diff[k], dtype=np.int64)
        pick = rng.choice(pool, size=counts[k], replace=False)
        chosen.extend(int(i) for i in sorted(pick))
    return sorted(chosen)


def load_adapter_tensors(path: str) -> dict[str, dict[str, torch.Tensor]]:
    """Load safetensors LoRA adapter into {module_name: {'A': tensor_f32, 'B': tensor_f32}}."""
    out: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    with safe_open(path, framework="pt", device="cpu") as f:
        for k in f.keys():  # noqa: SIM118
            if k.endswith(".lora_A.weight"):
                kind = "A"
                mod = k[: -len(".lora_A.weight")]
            elif k.endswith(".lora_B.weight"):
                kind = "B"
                mod = k[: -len(".lora_B.weight")]
            else:
                raise ValueError(f"Unexpected adapter key: {k}")
            if mod.startswith("base_model.model."):
                mod = mod[len("base_model.model.") :]
            out[mod][kind] = f.get_tensor(k).to(torch.float32)
    return dict(out)


def parse_module(mod: str) -> tuple[int, str, str]:
    m = LAYER_RE.match(mod)
    if not m:
        raise ValueError(f"Could not parse module name: {mod}")
    return int(m.group(1)), m.group(2), m.group(3)


def download_checkpoint(run: str, step: int) -> tuple[dict[str, Any], str]:
    cfg_path = hf_hub_download(
        HF_DATASET_REPO,
        f"runs/{run}/checkpoints/step_{step}/adapter_config.json",
        repo_type="dataset",
    )
    wt_path = hf_hub_download(
        HF_DATASET_REPO,
        f"runs/{run}/checkpoints/step_{step}/adapter_model.safetensors",
        repo_type="dataset",
    )
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg, wt_path


def download_rollouts(run: str, step: int) -> list[dict[str, Any]]:
    rp = hf_hub_download(
        HF_DATASET_REPO,
        f"runs/{run}/rollouts_eval/{step}.jsonl",
        repo_type="dataset",
    )
    with open(rp, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def subset_mask(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {
        "all_252": rows,
        "l12_23_all": [r for r in rows if 12 <= r["layer"] <= 23],
        "l12_23_mlp": [r for r in rows if 12 <= r["layer"] <= 23 and r["proj"] in MLP_PROJS],
        "l12_23_attn": [r for r in rows if 12 <= r["layer"] <= 23 and r["proj"] in ATTN_PROJS],
        "l12_23_down_proj": [
            r for r in rows if 12 <= r["layer"] <= 23 and r["proj"] == "down_proj"
        ],
        "l12_23_up_proj": [r for r in rows if 12 <= r["layer"] <= 23 and r["proj"] == "up_proj"],
        "l12_23_gate_proj": [
            r for r in rows if 12 <= r["layer"] <= 23 and r["proj"] == "gate_proj"
        ],
        "l17_down_proj": [r for r in rows if r["layer"] == 17 and r["proj"] == "down_proj"],
    }


def agg_list(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    weight_keys = [
        "norm_a0",
        "norm_da",
        "weight_ratio_a",
        "energy_frac_da",
        "cos_a_a0",
        "norm_ba0",
        "norm_bda",
        "weight_ratio_ba",
    ]
    act_keys = [
        "rms_ratio_a",
        "mean_norm_ratio_a",
        "tok_median_ratio_a",
        "tok_mean_ratio_a",
        "rms_ratio_ba",
        "mean_norm_ratio_ba",
        "tok_median_ratio_ba",
        "tok_mean_ratio_ba",
        "amplification_a",
        "amplification_ba",
        "align_a0",
        "align_da",
        "align_gain",
        "cos_act_a0_da",
        "rms_ba_over_w0",
        "rms_ba0_over_w0",
        "rms_bda_over_w0",
    ]
    out: dict[str, Any] = {
        "n_matrices": len(rows),
        "weights": {k: agg_list([r["weights"][k] for r in rows]) for k in weight_keys},
    }
    for sp in SPLITS:
        out[sp] = {k: agg_list([r[sp][k] for r in rows]) for k in act_keys}
    return out


def measure_checkpoint(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    spec: CheckpointSpec,
    *,
    n_prompts: int,
    max_seq_len: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.time()
    print(f"\n=== [{spec.name}] run={spec.run} step={spec.step} task={spec.task} ===", flush=True)

    cfg0, wt0_path = download_checkpoint(spec.run, 0)
    cfg_t, wt_t_path = download_checkpoint(spec.run, spec.step)
    r = int(cfg_t["r"])
    alpha = float(cfg_t["lora_alpha"])
    scale = alpha / r
    assert int(cfg0["r"]) == r, f"Rank mismatch: {cfg0['r']} vs {r}"
    assert float(cfg0["lora_alpha"]) == alpha, f"Alpha mismatch: {cfg0['lora_alpha']} vs {alpha}"

    ad0 = load_adapter_tensors(wt0_path)
    adt = load_adapter_tensors(wt_t_path)
    assert set(ad0.keys()) == set(adt.keys()), "Module set mismatch between step_0 and step_t"
    assert len(adt) == 252, f"Expected 252 LoRA matrices, got {len(adt)}"

    # Load parquet + archived on-policy rollouts and verify exact alignment
    table = pq.read_table(spec.parquet_path)
    prompts_all = [table["prompt_text"][i].as_py() for i in range(table.num_rows)]
    gts_all = [table["reward_model"][i].as_py()["ground_truth"] for i in range(table.num_rows)]
    diffs_all = [table["extra_info"][i].as_py()["difficulty"] for i in range(table.num_rows)]
    rollouts = download_rollouts(spec.run, spec.step)
    assert len(rollouts) == len(prompts_all), f"Rollout count mismatch: {len(rollouts)}"
    mismatches = sum(1 for a, b in zip(gts_all, rollouts, strict=True) if a != b["gts"])
    assert mismatches == 0, f"Ground-truth alignment mismatch: {mismatches}"

    idxs = stratified_indices(diffs_all, n_prompts, seed=seed)
    diff_counts: dict[str, int] = defaultdict(int)
    examples: list[tuple[list[int], int]] = []
    n_truncated = 0
    for i in idxs:
        diff_counts[diffs_all[i]] += 1
        p_ids = tokenizer.encode(prompts_all[i], add_special_tokens=False)
        c_ids = tokenizer.encode(rollouts[i]["output"], add_special_tokens=False)
        full_ids = p_ids + c_ids
        if len(full_ids) > max_seq_len:
            full_ids = full_ids[:max_seq_len]
            n_truncated += 1
        p_len = min(len(p_ids), len(full_ids))
        examples.append((full_ids, p_len))

    tot_p = sum(p_len for _, p_len in examples)
    tot_all = sum(len(ids) for ids, _ in examples)
    tot_c = tot_all - tot_p
    print(
        f"  Loaded {len(examples)} examples (diffs={dict(sorted(diff_counts.items()))}, "
        f"truncated={n_truncated}): prompt_tok={tot_p}, completion_tok={tot_c}, all_tok={tot_all}",
        flush=True,
    )

    # Precompute weight-space metrics and prepare GPU hook tensors
    named_mods = dict(model.named_modules())
    weight_stats: dict[str, dict[str, float]] = {}
    accums: dict[str, dict[str, SplitAccum]] = {}
    handles = []
    state = {"prompt_len": 0}
    max_b0 = 0.0

    for mod_name in sorted(adt.keys()):
        layer, sub, proj = parse_module(mod_name)
        a0 = ad0[mod_name]["A"]
        b0 = ad0[mod_name]["B"]
        max_b0 = max(max_b0, float(b0.abs().max().item()))
        at = adt[mod_name]["A"]
        bt = adt[mod_name]["B"]
        da = at - a0

        # Thin QR of B [d_out, r] -> R_B [r, r] so ||B u|| == ||R_B u|| without forming [T, d_out]
        rb = torch.linalg.qr(bt, mode="r").R

        norm_a0 = float(torch.linalg.norm(a0).item())
        norm_da = float(torch.linalg.norm(da).item())
        norm_at = float(torch.linalg.norm(at).item())
        norm_ba0 = float(scale * torch.linalg.norm(rb @ a0).item())
        norm_bda = float(scale * torch.linalg.norm(rb @ da).item())
        cos_a_a0 = float((at * a0).sum().item() / max(norm_at * norm_a0, EPS))

        weight_stats[mod_name] = {
            "layer": layer,
            "sub": sub,
            "proj": proj,
            "d_in": int(a0.shape[1]),
            "d_out": int(bt.shape[0]),
            "norm_a0": norm_a0,
            "norm_da": norm_da,
            "weight_ratio_a": norm_da / max(norm_a0, EPS),
            "energy_frac_da": (norm_da**2) / max(norm_a0**2 + norm_da**2, EPS),
            "cos_a_a0": cos_a_a0,
            "norm_ba0": norm_ba0,
            "norm_bda": norm_bda,
            "weight_ratio_ba": norm_bda / max(norm_ba0, EPS),
        }
        accums[mod_name] = {sp: SplitAccum() for sp in SPLITS}

        a0_t = a0.T.contiguous().to(device=device, dtype=torch.float32)
        da_t = da.T.contiguous().to(device=device, dtype=torch.float32)
        rb_t = rb.T.contiguous().to(device=device, dtype=torch.float32)
        bt_t = bt.T.contiguous().to(device=device, dtype=torch.float32)
        mod_acc = accums[mod_name]

        def _make_hook(
            _a0_t: torch.Tensor,
            _da_t: torch.Tensor,
            _rb_t: torch.Tensor,
            _bt_t: torch.Tensor,
            _acc: dict[str, SplitAccum],
        ):
            def hook(
                _module: torch.nn.Module,
                inputs: tuple[torch.Tensor, ...],
                output: torch.Tensor,
            ) -> torch.Tensor:
                x = inputs[0]
                x_f = x.reshape(-1, x.shape[-1]).to(torch.float32)
                w0_f = output.reshape(-1, output.shape[-1]).to(torch.float32)

                a0_x = x_f @ _a0_t
                da_x = x_f @ _da_t
                a_x = a0_x + da_x

                a0_sq = (a0_x * a0_x).sum(dim=-1)
                da_sq = (da_x * da_x).sum(dim=-1)
                a_sq = (a_x * a_x).sum(dim=-1)
                dot_a0_da = (a0_x * da_x).sum(dim=-1)

                r_a0_x = a0_x @ _rb_t
                r_da_x = da_x @ _rb_t
                r_a_x = a_x @ _rb_t
                ba0_sq = (r_a0_x * r_a0_x).sum(dim=-1)
                bda_sq = (r_da_x * r_da_x).sum(dim=-1)
                ba_sq = (r_a_x * r_a_x).sum(dim=-1)

                x_sq = (x_f * x_f).sum(dim=-1)
                w0_sq = (w0_f * w0_f).sum(dim=-1)

                p_len = state["prompt_len"]
                _acc["all"].add(a0_sq, da_sq, a_sq, dot_a0_da, ba0_sq, bda_sq, ba_sq, x_sq, w0_sq)
                _acc["prompt"].add(
                    a0_sq[:p_len],
                    da_sq[:p_len],
                    a_sq[:p_len],
                    dot_a0_da[:p_len],
                    ba0_sq[:p_len],
                    bda_sq[:p_len],
                    ba_sq[:p_len],
                    x_sq[:p_len],
                    w0_sq[:p_len],
                )
                _acc["completion"].add(
                    a0_sq[p_len:],
                    da_sq[p_len:],
                    a_sq[p_len:],
                    dot_a0_da[p_len:],
                    ba0_sq[p_len:],
                    bda_sq[p_len:],
                    ba_sq[p_len:],
                    x_sq[p_len:],
                    w0_sq[p_len:],
                )

                delta_y = (scale * (a_x @ _bt_t)).to(output.dtype).reshape_as(output)
                return output + delta_y

            return hook

        handles.append(
            named_mods[mod_name].register_forward_hook(_make_hook(a0_t, da_t, rb_t, bt_t, mod_acc))
        )

    assert max_b0 == 0.0, f"Expected step_0 B_0 == 0, got max |B_0| = {max_b0}"
    print(f"  Verified step_0 B_0 == 0, r={r}, alpha={alpha}, 252 hooks attached.", flush=True)

    # Sanity check median cos(A, A_0)
    med_cos = float(np.median([w["cos_a_a0"] for w in weight_stats.values()]))
    print(f"  Weight sanity: median cos(A, A_0) = {med_cos:.5f}", flush=True)

    try:
        with torch.inference_mode():
            for ex_i, (ids, p_len) in enumerate(examples):
                state["prompt_len"] = p_len
                input_ids = torch.tensor([ids], dtype=torch.long, device=device)
                _ = model(input_ids=input_ids, use_cache=False)
                if (ex_i + 1) % 16 == 0 or ex_i + 1 == len(examples):
                    print(
                        f"    processed {ex_i + 1}/{len(examples)} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )
    finally:
        for h in handles:
            h.remove()

    # Finalize per-matrix results
    per_matrix: list[dict[str, Any]] = []
    for mod_name in sorted(adt.keys()):
        ws = weight_stats[mod_name]
        entry: dict[str, Any] = {
            "module": mod_name,
            "layer": ws["layer"],
            "sub": ws["sub"],
            "proj": ws["proj"],
            "d_in": ws["d_in"],
            "d_out": ws["d_out"],
            "weights": {
                k: v for k, v in ws.items() if k not in {"layer", "sub", "proj", "d_in", "d_out"}
            },
        }
        for sp in SPLITS:
            entry[sp] = accums[mod_name][sp].finalize(
                norm_a0=ws["norm_a0"],
                norm_da=ws["norm_da"],
                weight_ratio_a=ws["weight_ratio_a"],
                weight_ratio_ba=ws["weight_ratio_ba"],
                scale=scale,
            )
        per_matrix.append(entry)

    # Sanity check: for r=1, rms_ratio_a and rms_ratio_ba must match to float32 precision
    if r == 1:
        max_rel_diff = max(
            abs(m["all"]["rms_ratio_a"] - m["all"]["rms_ratio_ba"])
            / max(m["all"]["rms_ratio_a"], EPS)
            for m in per_matrix
        )
        print(
            f"  r=1 exactness check: max rel diff |rms_ratio_a - rms_ratio_ba| = {max_rel_diff:.2e}"
        )

    subsets = {name: summarize_subset(rows) for name, rows in subset_mask(per_matrix).items()}
    elapsed = time.time() - t0
    print(f"  Done [{spec.name}] in {elapsed:.1f}s", flush=True)

    # Print compact headline table
    print("  Headline (all tokens / completion / prompt) — RMS ratio & median-token ratio:")
    for sname in ("all_252", "l12_23_mlp", "l12_23_down_proj", "l17_down_proj"):
        s = subsets[sname]
        w_a = s["weights"]["weight_ratio_a"]["mean"]
        w_ba = s["weights"]["weight_ratio_ba"]["mean"]
        rms_a = s["all"]["rms_ratio_a"]["mean"]
        rms_a_c = s["completion"]["rms_ratio_a"]["mean"]
        rms_a_p = s["prompt"]["rms_ratio_a"]["mean"]
        med_a = s["all"]["tok_median_ratio_a"]["median"]
        rms_ba = s["all"]["rms_ratio_ba"]["mean"]
        amp = s["all"]["amplification_a"]["mean"]
        print(
            f"    {sname:18s}: wt_a={w_a:.4f} wt_ba={w_ba:.4f} | "
            f"rms_a={rms_a:.3f} (comp={rms_a_c:.3f}, prm={rms_a_p:.3f}) "
            f"tok_med_a={med_a:.3f} rms_ba={rms_ba:.3f} amp={amp:.1f}x",
            flush=True,
        )

    del accums, ad0, adt
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "spec": {
            "name": spec.name,
            "run": spec.run,
            "step": spec.step,
            "task": spec.task,
            "parquet_path": spec.parquet_path,
            "rollout_path": f"runs/{spec.run}/rollouts_eval/{spec.step}.jsonl",
            "r": r,
            "lora_alpha": alpha,
            "scale": scale,
        },
        "sanity": {
            "n_matrices": 252,
            "max_abs_b0": max_b0,
            "median_cos_a_a0": med_cos,
            "n_examples": len(examples),
            "difficulty_counts": dict(sorted(diff_counts.items())),
            "n_truncated": n_truncated,
            "max_seq_len": max_seq_len,
            "seed": seed,
            "n_prompt_tokens": tot_p,
            "n_completion_tokens": tot_c,
            "n_all_tokens": tot_all,
            "elapsed_sec": round(elapsed, 2),
        },
        "subsets": subsets,
        "per_matrix": per_matrix,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-prompts", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("artifacts/activation_ratio.json"))
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional subset of checkpoint spec names to run.",
    )
    args = parser.parse_args()

    specs = DEFAULT_SPECS
    if args.only:
        wanted = set(args.only)
        specs = [s for s in specs if s.name in wanted]
        if not specs:
            raise SystemExit(f"No specs matched --only={args.only}")

    assert torch.cuda.is_available(), "CUDA is required"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | torch {torch.__version__} | bf16", flush=True)

    t_load = time.time()
    print(f"Loading tokenizer & model: {BASE_MODEL_ID} (BF16)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
    )
    model.eval()
    print(f"Model loaded in {time.time() - t_load:.1f}s", flush=True)

    results: dict[str, Any] = {
        "meta": {
            "base_model": BASE_MODEL_ID,
            "hf_dataset_repo": HF_DATASET_REPO,
            "dtype": "bfloat16_model_float32_hooks",
            "forward_mode": "adapted_W0_plus_BA",
            "gpu": gpu_name,
            "n_prompts": args.n_prompts,
            "max_seq_len": args.max_seq_len,
            "seed": args.seed,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "metric_definitions": {
                "rms_ratio_a": "RMS_t(||Delta_A x_t||_2) / RMS_t(||A_0 x_t||_2) = ||Delta_A X||_F / ||A_0 X||_F",
                "mean_norm_ratio_a": "mean_t(||Delta_A x_t||_2) / mean_t(||A_0 x_t||_2)",
                "tok_median_ratio_a": "median_t(||Delta_A x_t||_2 / ||A_0 x_t||_2)",
                "tok_mean_ratio_a": "mean_t(||Delta_A x_t||_2 / ||A_0 x_t||_2) (heavy-tailed at r=1 due to near-zero A_0 x crossings)",
                "rms_ratio_ba": "RMS_t(||B Delta_A x_t||_2) / RMS_t(||B A_0 x_t||_2)",
                "mean_norm_ratio_ba": "mean_t(||B Delta_A x_t||_2) / mean_t(||B A_0 x_t||_2)",
                "tok_median_ratio_ba": "median_t(||B Delta_A x_t||_2 / ||B A_0 x_t||_2)",
                "amplification_a": "rms_ratio_a / weight_ratio_a",
                "align_a0": "RMS_t(||A_0 x_t||_2) / (||A_0||_F * RMS_t(||x_t||_2)) (random baseline ~ 1/sqrt(d_in))",
                "align_da": "RMS_t(||Delta_A x_t||_2) / (||Delta_A||_F * RMS_t(||x_t||_2))",
                "align_gain": "align_da / align_a0 (equals amplification_a)",
                "cos_act_a0_da": "sum_t <A_0 x_t, Delta_A x_t> / sqrt(sum_t ||A_0 x_t||^2 * sum_t ||Delta_A x_t||^2)",
                "weight_ratio_a": "||Delta_A||_F / ||A_0||_F",
                "weight_ratio_ba": "||B Delta_A||_F / ||B A_0||_F",
                "energy_frac_da": "||Delta_A||_F^2 / (||A_0||_F^2 + ||Delta_A||_F^2)",
            },
        },
        "checkpoints": {},
    }

    for spec in specs:
        results["checkpoints"][spec.name] = measure_checkpoint(
            model,
            tokenizer,
            spec,
            n_prompts=args.n_prompts,
            max_seq_len=args.max_seq_len,
            seed=args.seed,
            device=device,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {args.out} ({os.path.getsize(args.out) / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
