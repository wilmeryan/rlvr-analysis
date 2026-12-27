#!/usr/bin/env python3
"""Fable Critique Geometry Audit (Part A of Box 1 — PyTorch BF16, eval-only).

Runs three exact, zero-approximation geometric analyses on Qwen/Qwen3-8B-Base:

  1. Experiment #1 (||Ax|| / ||x|| & ||BAx|| per unit B step over training):
     Computes exact streaming second-moment matrices C = X^T X and mean x_bar over
     64 stratified K&K validation prompts + on-policy completions (~90k tokens,
     identical selection to scripts/measure_activation_ratio.py) and 64 MATH
     validation prompts + completions (~47k tokens). Evaluates BOTH raw and
     mean-centered activation norms across full training trajectories:
       - post1_kk_r1_s1                     (steps 0, 10, 20, 50, 100, 150, 200, 250)
       - post1_kk_r32_s1                    (steps 0, 10, 20, 50, 100, 150, 200, 250)
       - post2_kk_r32_lr3e5_s1 (+cont250)   (steps 0, 50, 100, 150, 200, 250, 300, 350, 400)
       - post2_kk_r32_kaiming_revloraplus_adamw_s1 (steps 0, 50, 100, 150, 200, 250)
       - post2_kk_r32_pglora1p0_revloraplus_adamw_s1 (+cont250, +cont400)
                                            (steps 0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500)
       - post1_math_r1_s1                   (steps 0, 50, 100, 150, 200 on MATH activations)

  2. Experiment #5a (Mean activation & top-PC check):
     For every layer/projection, computes:
       - mean_energy_frac = N ||x_bar||^2 / tr(C)
       - top-1, top-4, top-8, top-32 energy fractions of raw C and centered C_tilde
       - cosines / subspace capture of trained Delta_A, Step-0 PG-SVD V_32, and Step-0
         gradient v_1(G) against x_bar, top raw PCs, and top centered PCs
       - mean-centered ||Delta_A (x - x_bar)|| / ||A_0 (x - x_bar)|| and
         cos(A_0 (x - x_bar), Delta_A (x - x_bar))

  3. Experiment #5b (Power-iteration prediction under AdamW: Delta_A vs A_0 G^T G):
     Runs ONE exact Step-0 Dr. GRPO backward pass on the archived Step-0 K&K rollout
     batch (artifacts/init_adapters/step0_pg_rollouts_kk_s1.jsonl, 32x8 = 256 rollouts)
     and compares early/late Delta_A (steps 10, 20, 50, 100, 200) for Kaiming r=1,
     Kaiming r=32 (1e-4), and Kaiming r=32 (3e-5) against:
       - P_sgd      = A_0 G^T G                        (exact 2-step SGD power iteration)
       - P_adam_raw = sign(G A_0^T)^T G                (AdamW Step-1 B, un-signed Step-2 A)
       - P_adam_sgn = sign(sign(G A_0^T)^T G)          (exact 2-step AdamW prediction)
       - v_1(G), V_32(G)                               (Step-0 policy gradient right singular vectors)
       - x_bar, PC1_centered                           (mean & top centered input direction)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from rlvr_analysis.constants import SFT_IGNORE_LABEL_ID, PromptTemplate
from rlvr_analysis.io_utils import iter_jsonl
from rlvr_analysis.schemas import rollout_completion, rollout_prompt, rollout_score
from rlvr_analysis.train.run_sft_replay import (
    build_sft_token_example,
    restore_prompt_special_tokens,
)

HF_REPO = "wilyan/rlvr-analysis-artifacts"
BASE_MODEL = "Qwen/Qwen3-8B-Base"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MLP_PROJS = {"gate_proj", "up_proj", "down_proj"}
ATTN_PROJS = {"q_proj", "k_proj", "v_proj", "o_proj"}
STREAM_REP = {
    "q_proj": "q_proj",
    "k_proj": "q_proj",
    "v_proj": "q_proj",
    "o_proj": "o_proj",
    "gate_proj": "gate_proj",
    "up_proj": "gate_proj",
    "down_proj": "down_proj",
}
HOOK_PROJS = {"q_proj", "o_proj", "gate_proj", "down_proj"}
LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(mlp|self_attn)\.([a-z_]+)$")
EPS = 1e-12


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_module(mod: str) -> tuple[int, str, str]:
    m = LAYER_RE.match(mod)
    if not m:
        raise ValueError(f"Unrecognized module: {mod}")
    return int(m.group(1)), m.group(2), m.group(3)


def stratified_indices(difficulties: list[str], n_total: int, seed: int = 42) -> list[int]:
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


def download_adapter(run: str, step: int) -> tuple[dict[str, Any], dict[tuple[int, str], dict[str, torch.Tensor]]]:
    cfg_p = hf_hub_download(HF_REPO, f"runs/{run}/checkpoints/step_{step}/adapter_config.json", repo_type="dataset")
    wt_p = hf_hub_download(HF_REPO, f"runs/{run}/checkpoints/step_{step}/adapter_model.safetensors", repo_type="dataset")
    with open(cfg_p, encoding="utf-8") as f:
        cfg = json.load(f)
    out: dict[tuple[int, str], dict[str, torch.Tensor]] = defaultdict(dict)
    with safe_open(wt_p, framework="pt", device="cpu") as f:
        for k in f.keys():  # noqa: SIM118
            if k.endswith(".lora_A.weight"):
                kind, mod = "A", k[: -len(".lora_A.weight")]
            elif k.endswith(".lora_B.weight"):
                kind, mod = "B", k[: -len(".lora_B.weight")]
            else:
                continue
            if mod.startswith("base_model.model."):
                mod = mod[len("base_model.model.") :]
            layer, _, proj = parse_module(mod)
            out[(layer, proj)][kind] = f.get_tensor(k).to(torch.float32).contiguous()
    assert len(out) == 252, f"{run}/step_{step}: expected 252 modules, got {len(out)}"
    return cfg, dict(out)


def load_eval_sequences(
    tokenizer: AutoTokenizer,
    parquet_path: str,
    rollout_run: str,
    rollout_step: int,
    n_prompts: int = 64,
    max_seq_len: int = 2048,
    seed: int = 42,
) -> list[list[int]]:
    table = pq.read_table(parquet_path)
    prompts_all = [table["prompt_text"][i].as_py() for i in range(table.num_rows)]
    gts_all = [table["reward_model"][i].as_py()["ground_truth"] for i in range(table.num_rows)]
    diffs_all = [table["extra_info"][i].as_py()["difficulty"] for i in range(table.num_rows)]
    rp = hf_hub_download(HF_REPO, f"runs/{rollout_run}/rollouts_eval/{rollout_step}.jsonl", repo_type="dataset")
    with open(rp, encoding="utf-8") as f:
        rollouts = [json.loads(line) for line in f]
    assert len(rollouts) == len(prompts_all)
    assert all(a == b["gts"] for a, b in zip(gts_all, rollouts, strict=True))

    idxs = stratified_indices(diffs_all, n_prompts, seed=seed)
    eos_id = tokenizer.eos_token_id
    seqs: list[list[int]] = []
    for i in idxs:
        p_ids = tokenizer.encode(prompts_all[i], add_special_tokens=False)
        c_ids = tokenizer.encode(rollouts[i]["output"], add_special_tokens=False)
        if eos_id is not None and (not c_ids or c_ids[-1] != eos_id):
            c_ids = [*c_ids, int(eos_id)]
        full = (p_ids + c_ids)[:max_seq_len]
        seqs.append(full)
    return seqs


def collect_moments_for_layers(
    model: AutoModelForCausalLM,
    seqs: list[list[int]],
    layer_range: range,
    device: torch.device,
) -> dict[tuple[int, str], dict[str, Any]]:
    """Collect exact (N, sum_x, X^T X) directly on GPU for the 4 unique input streams per layer.

    12 layers x (3*4096^2 + 12288^2) * 4B = ~9.5 GB VRAM (fits easily alongside 16 GB BF16 model on 48 GB A40).
    """
    acc_n: dict[tuple[int, str], int] = defaultdict(int)
    acc_sum: dict[tuple[int, str], torch.Tensor] = {}
    acc_gram: dict[tuple[int, str], torch.Tensor] = {}
    handles = []

    def make_hook(key: tuple[int, str]):
        def _hook(_mod: Any, inp: tuple[torch.Tensor, ...]) -> None:
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            n_tok = int(x.shape[0])
            acc_n[key] += n_tok
            s = x.sum(dim=0, dtype=torch.float64)
            if key not in acc_sum:
                acc_sum[key] = s
                acc_gram[key] = x.T @ x
            else:
                acc_sum[key].add_(s)
                acc_gram[key].addmm_(x.T, x)

        return _hook

    for name, mod in model.named_modules():
        m = LAYER_RE.match(name)
        if not m:
            continue
        layer, proj = int(m.group(1)), m.group(3)
        if layer in layer_range and proj in HOOK_PROJS:
            handles.append(mod.register_forward_pre_hook(make_hook((layer, proj))))

    model.eval()
    try:
        with torch.no_grad():
            for seq in seqs:
                ids = torch.tensor([seq], dtype=torch.long, device=device)
                model(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    out: dict[tuple[int, str], dict[str, Any]] = {}
    for key in sorted(acc_n.keys()):
        n = acc_n[key]
        xbar = (acc_sum[key] / float(n)).to(torch.float32)
        out[key] = {"n": n, "xbar": xbar, "gram": acc_gram[key]}
    return out


def agg_subset(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, dict[str, float]]:
    res: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if r.get(k) is not None and math.isfinite(float(r[k]))]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        res[k] = {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }
    return res


def subset_groups(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {
        "all_252": rows,
        "l12_23_all": [r for r in rows if 12 <= r["layer"] <= 23],
        "l12_23_mlp": [r for r in rows if 12 <= r["layer"] <= 23 and r["proj"] in MLP_PROJS],
        "l12_23_attn": [r for r in rows if 12 <= r["layer"] <= 23 and r["proj"] in ATTN_PROJS],
        "l12_23_down_proj": [r for r in rows if 12 <= r["layer"] <= 23 and r["proj"] == "down_proj"],
        "l12_23_up_proj": [r for r in rows if 12 <= r["layer"] <= 23 and r["proj"] == "up_proj"],
        "l12_23_gate_proj": [r for r in rows if 12 <= r["layer"] <= 23 and r["proj"] == "gate_proj"],
        "l17_down_proj": [r for r in rows if r["layer"] == 17 and r["proj"] == "down_proj"],
    }


def eval_quadratic_metrics(
    a0: torch.Tensor,
    at: torch.Tensor,
    bt: torch.Tensor,
    scale: float,
    gram_gpu: torch.Tensor,
    xbar_gpu: torch.Tensor,
    n_tok: int,
    tr_raw: float,
    tr_cent: float,
) -> dict[str, float]:
    """Exact raw & mean-centered activation metrics for one (layer, proj) adapter."""
    da = at - a0
    # Compute A @ C @ A^T via (A @ C) without materializing centered C_tilde separately:
    # tr(U C_tilde V^T) = tr(U C V^T) - N * (U x_bar) . (V x_bar)
    a0_c = a0 @ gram_gpu
    da_c = da @ gram_gpu
    at_c = a0_c + da_c

    a0_xbar = a0 @ xbar_gpu
    da_xbar = da @ xbar_gpu
    at_xbar = a0_xbar + da_xbar

    # Raw sums of squared norms
    sq_a0 = float((a0_c * a0).sum().item())
    sq_da = float((da_c * da).sum().item())
    sq_at = float((at_c * at).sum().item())
    dot_a0_da = float((a0_c * da).sum().item())

    # Mean-centered sums of squared norms (clamped >= 0 for float32 rounding)
    sq_a0_c = max(0.0, sq_a0 - n_tok * float((a0_xbar * a0_xbar).sum().item()))
    sq_da_c = max(0.0, sq_da - n_tok * float((da_xbar * da_xbar).sum().item()))
    sq_at_c = max(0.0, sq_at - n_tok * float((at_xbar * at_xbar).sum().item()))
    dot_a0_da_c = dot_a0_da - n_tok * float((a0_xbar * da_xbar).sum().item())

    # B-projected (via thin QR: R_B is r x r, so ||B u||^2 = ||R_B u||^2)
    r = int(a0.shape[0])
    if float(bt.abs().max().item()) > 0.0:
        if r == 1:
            b_norm_sq = float((bt * bt).sum().item())
            sq_ba0 = b_norm_sq * sq_a0
            sq_bda = b_norm_sq * sq_da
            sq_bat = b_norm_sq * sq_at
            sq_ba0_c = b_norm_sq * sq_a0_c
            sq_bda_c = b_norm_sq * sq_da_c
            sq_bat_c = b_norm_sq * sq_at_c
        else:
            rb = torch.linalg.qr(bt, mode="r").R  # (r, r)
            rb_t_rb = rb.T @ rb  # (r, r)
            # tr(R_B U C U^T R_B^T) = tr((R_B^T R_B) (U C U^T))
            m_a0 = a0_c @ a0.T
            m_da = da_c @ da.T
            m_at = at_c @ at.T
            sq_ba0 = max(0.0, float((rb_t_rb * m_a0).sum().item()))
            sq_bda = max(0.0, float((rb_t_rb * m_da).sum().item()))
            sq_bat = max(0.0, float((rb_t_rb * m_at).sum().item()))

            m_a0_c = m_a0 - n_tok * torch.outer(a0_xbar, a0_xbar)
            m_da_c = m_da - n_tok * torch.outer(da_xbar, da_xbar)
            m_at_c = m_at - n_tok * torch.outer(at_xbar, at_xbar)
            sq_ba0_c = max(0.0, float((rb_t_rb * m_a0_c).sum().item()))
            sq_bda_c = max(0.0, float((rb_t_rb * m_da_c).sum().item()))
            sq_bat_c = max(0.0, float((rb_t_rb * m_at_c).sum().item()))
    else:
        sq_ba0 = sq_bda = sq_bat = sq_ba0_c = sq_bda_c = sq_bat_c = 0.0

    rms_x = math.sqrt(max(tr_raw / n_tok, EPS))
    rms_xc = math.sqrt(max(tr_cent / n_tok, EPS))

    rms_a0 = math.sqrt(max(sq_a0 / n_tok, 0.0))
    rms_da = math.sqrt(max(sq_da / n_tok, 0.0))
    rms_at = math.sqrt(max(sq_at / n_tok, 0.0))

    rms_a0_c = math.sqrt(max(sq_a0_c / n_tok, 0.0))
    rms_da_c = math.sqrt(max(sq_da_c / n_tok, 0.0))
    rms_at_c = math.sqrt(max(sq_at_c / n_tok, 0.0))

    rms_ba0 = math.sqrt(max(sq_ba0 / n_tok, 0.0))
    rms_bda = math.sqrt(max(sq_bda / n_tok, 0.0))
    rms_bat = math.sqrt(max(sq_bat / n_tok, 0.0))

    rms_ba0_c = math.sqrt(max(sq_ba0_c / n_tok, 0.0))
    rms_bda_c = math.sqrt(max(sq_bda_c / n_tok, 0.0))
    rms_bat_c = math.sqrt(max(sq_bat_c / n_tok, 0.0))

    norm_a0 = float(a0.norm().item())
    norm_da = float(da.norm().item())
    norm_at = float(at.norm().item())

    return {
        "rms_a_over_x": rms_at / max(rms_x, EPS),
        "rms_a0_over_x": rms_a0 / max(rms_x, EPS),
        "rms_a_over_a0": rms_at / max(rms_a0, EPS),
        "rms_da_over_a0": rms_da / max(rms_a0, EPS),
        "cos_act_a0_da": dot_a0_da / max(math.sqrt(max(sq_a0 * sq_da, 0.0)), EPS),
        "rms_ba_over_ba0": rms_bat / max(rms_ba0, EPS) if sq_ba0 > 0 else 0.0,
        "rms_bda_over_ba0": rms_bda / max(rms_ba0, EPS) if sq_ba0 > 0 else 0.0,
        "scaled_rms_ba_over_x": (scale * rms_bat) / max(rms_x, EPS),
        # Mean-centered counterparts
        "c_rms_a_over_x": rms_at_c / max(rms_xc, EPS),
        "c_rms_a0_over_x": rms_a0_c / max(rms_xc, EPS),
        "c_rms_a_over_a0": rms_at_c / max(rms_a0_c, EPS),
        "c_rms_da_over_a0": rms_da_c / max(rms_a0_c, EPS),
        "c_cos_act_a0_da": dot_a0_da_c / max(math.sqrt(max(sq_a0_c * sq_da_c, 0.0)), EPS),
        "c_rms_ba_over_ba0": rms_bat_c / max(rms_ba0_c, EPS) if sq_ba0_c > 0 else 0.0,
        "c_rms_bda_over_ba0": rms_bda_c / max(rms_ba0_c, EPS) if sq_ba0_c > 0 else 0.0,
        # Weight norms & effective unit-B step (scale * rms_a / rms_x)
        "unit_b_eff_step": scale * rms_at / max(rms_x, EPS),
        "c_unit_b_eff_step": scale * rms_at_c / max(rms_xc, EPS),
        "weight_ratio_a": norm_da / max(norm_a0, EPS),
        "norm_at_over_a0": norm_at / max(norm_a0, EPS),
    }


def subspace_capture(mat: torch.Tensor, vec_or_basis: torch.Tensor) -> float:
    """For 1D unit vector v and matrix M (r, d): ||Q_M v||_2 (equals |cos| at r=1).
    For 2D orthonormal basis U (k, d) and matrix M (r, d): RMS capture of U's top-1 or mean ||Q_M u_i||.
    """
    # Orthonormalize rows of mat via QR on mat.T
    if float(mat.norm().item()) < EPS:
        return 0.0
    if mat.shape[0] == 1:
        q = (mat / mat.norm().clamp_min(EPS))  # (1, d)
    else:
        q = torch.linalg.qr(mat.T, mode="reduced").Q.T  # (r, d)
    if vec_or_basis.ndim == 1:
        v = vec_or_basis / vec_or_basis.norm().clamp_min(EPS)
        return float((q @ v).norm().item())
    # Basis (k, d) assumed orthonormal rows -> ||Q @ B^T||_F / sqrt(min(r, k))
    b = vec_or_basis
    proj = q @ b.T
    return float((proj * proj).sum().sqrt().item() / math.sqrt(min(q.shape[0], b.shape[0])))


def row_cos_alignment(m1: torch.Tensor, m2: torch.Tensor) -> dict[str, float]:
    """Compare two (r, d) matrices: Frobenius cosine, mean per-row cosine, and subspace overlap."""
    n1 = float(m1.norm().item())
    n2 = float(m2.norm().item())
    if n1 < EPS or n2 < EPS:
        return {"fro_cos": 0.0, "abs_fro_cos": 0.0, "mean_row_cos": 0.0, "subspace_overlap": 0.0}
    fro_cos = float((m1 * m2).sum().item() / (n1 * n2))
    r1 = m1 / m1.norm(dim=1, keepdim=True).clamp_min(EPS)
    r2 = m2 / m2.norm(dim=1, keepdim=True).clamp_min(EPS)
    mean_row_cos = float((r1 * r2).sum(dim=1).mean().item())
    if m1.shape[0] == 1:
        sub_ov = abs(fro_cos)
    else:
        q1 = torch.linalg.qr(m1.T, mode="reduced").Q
        q2 = torch.linalg.qr(m2.T, mode="reduced").Q
        proj = q1.T @ q2
        sub_ov = float((proj * proj).sum().sqrt().item() / math.sqrt(m1.shape[0]))
    return {
        "fro_cos": fro_cos,
        "abs_fro_cos": abs(fro_cos),
        "mean_row_cos": mean_row_cos,
        "subspace_overlap": sub_ov,
    }


def compute_step0_dr_grpo_grads(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    device: torch.device,
) -> dict[tuple[int, str], torch.Tensor]:
    """Run one exact Step-0 Dr. GRPO backward pass on archived step0_pg_rollouts_kk_s1.jsonl."""
    rp = hf_hub_download(HF_REPO, "artifacts/init_adapters/step0_pg_rollouts_kk_s1.jsonl", repo_type="dataset")
    by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in iter_jsonl(Path(rp)):
        by_pid[str(rec["prompt_id"])].append(rec)
    log(f"Loaded Step-0 PG rollouts: {len(by_pid)} prompts")

    # Enable grad ONLY on the 252 LoRA target weight matrices
    target_set = set(TARGET_MODULES)
    named_targets: dict[tuple[int, str], torch.nn.Parameter] = {}
    for p in model.parameters():
        p.requires_grad_(False)
    for name, mod in model.named_modules():
        m = LAYER_RE.match(name)
        if m and m.group(3) in target_set and hasattr(mod, "weight"):
            mod.weight.requires_grad_(True)
            named_targets[(int(m.group(1)), m.group(3))] = mod.weight
    assert len(named_targets) == 252

    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None

    items: list[tuple[str, str, float, bool]] = []
    for rows in by_pid.values():
        scores = [float(rollout_score(r)) for r in rows]
        mean_r = sum(scores) / max(len(scores), 1)
        for r, sc in zip(rows, scores, strict=True):
            adv = sc - mean_r
            if abs(adv) < 1e-8:
                continue
            prompt = restore_prompt_special_tokens(rollout_prompt(r), template=PromptTemplate.QWEN_MATH)
            comp = rollout_completion(r)
            is_trunc = str(r.get("stop_reason") or r.get("finish_reason") or "stop") == "length"
            if prompt and comp:
                items.append((prompt, comp, adv, is_trunc))

    n_total = sum(len(v) for v in by_pid.values())
    denom = float(max(n_total, 1) * 2048)
    log(f"Accumulating exact Dr. GRPO gradient over {len(items)} nonzero-advantage rollouts (of {n_total})...")

    # Note: HuggingFace gradient_checkpointing ONLY activates when model.training == True!
    # Qwen3 has zero dropout, so model.train() is numerically identical and keeps peak VRAM ~29 GB (16 GB weights + 11 GB grads + 2 GB acts).
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.zero_grad(set_to_none=True)
    model.train()

    for idx, (prompt, comp, adv, is_trunc) in enumerate(items, start=1):
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        c_ids = tokenizer.encode(comp, add_special_tokens=False)
        append_eos = (not is_trunc) and (not c_ids or c_ids[-1] != eos_id)
        inp, lbl = build_sft_token_example(
            prompt_ids=p_ids,
            completion_ids=c_ids,
            eos_id=eos_id,
            max_len=3072,
            append_eos=append_eos,
        )
        if not any(x != SFT_IGNORE_LABEL_ID for x in lbl[1:]):
            continue
        input_ids = torch.tensor([inp], dtype=torch.long, device=device)
        labels = torch.tensor([lbl], dtype=torch.long, device=device)

        logits = model(input_ids=input_ids, use_cache=False).logits
        shift_logits = logits[0, :-1, :]
        shift_labels = labels[0, 1:]
        active = shift_labels != SFT_IGNORE_LABEL_ID
        per_tok_nll = F.cross_entropy(
            shift_logits[active].float(),
            shift_labels[active],
            reduction="sum",
        )
        # Note: RL loss = -sum(adv * log p) = +sum(adv * nll)
        mb_loss = (adv / denom) * per_tok_nll
        mb_loss.backward()

        if idx % 20 == 0 or idx == len(items):
            log(f"  Step-0 grad progress: {idx}/{len(items)} rollouts")

    grads: dict[tuple[int, str], torch.Tensor] = {}
    for key, param in named_targets.items():
        assert param.grad is not None, f"Missing grad for {key}"
        grads[key] = param.grad.detach().float().cpu().contiguous()
        param.grad = None
        param.requires_grad_(False)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    return grads


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="artifacts/fable_geometry_audit.json")
    parser.add_argument("--n-prompts", type=int, default=64)
    parser.add_argument("--upload-hf", action="store_true")
    args = parser.parse_args()

    load_dotenv(".env")
    t_start = time.time()
    device = torch.device("cuda")
    log(f"Loading {BASE_MODEL} in BF16 on {torch.cuda.get_device_name(0)}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    # =========================================================================
    # Load all adapter trajectories into CPU RAM (~2-3 GB total)
    # =========================================================================
    kk_trajectories: dict[str, dict[str, Any]] = {
        "r1_kaiming_3e5": {
            "a0_src": ("post1_kk_r1_s1", 0),
            "steps": [(s, "post1_kk_r1_s1", s) for s in [0, 10, 20, 50, 100, 150, 200, 250]],
        },
        "r32_kaiming_1e4": {
            "a0_src": ("post1_kk_r32_s1", 0),
            "steps": [(s, "post1_kk_r32_s1", s) for s in [0, 10, 20, 50, 100, 150, 200, 250]],
        },
        "r32_kaiming_3e5": {
            "a0_src": ("post2_kk_r32_lr3e5_s1", 0),
            "steps": [
                *[(s, "post2_kk_r32_lr3e5_s1", s) for s in [0, 10, 20, 50, 100, 150, 200, 250]],
                (300, "post2_kk_r32_lr3e5_cont250_s1", 50),
                (350, "post2_kk_r32_lr3e5_cont250_s1", 100),
                (400, "post2_kk_r32_lr3e5_cont250_s1", 150),
            ],
        },
        "r32_kaiming_rev": {
            "a0_src": ("post2_kk_r32_kaiming_revloraplus_adamw_s1", 0),
            "steps": [(s, "post2_kk_r32_kaiming_revloraplus_adamw_s1", s) for s in [0, 50, 100, 150, 200, 250]],
        },
        "r32_pglora1p0_rev": {
            "a0_src": ("post2_kk_r32_pglora1p0_revloraplus_adamw_s1", 0),
            "steps": [
                *[(s, "post2_kk_r32_pglora1p0_revloraplus_adamw_s1", s) for s in [0, 50, 100, 150, 200, 250]],
                (300, "post2_kk_r32_pglora1p0_revloraplus_adamw_cont250_s1", 50),
                (350, "post2_kk_r32_pglora1p0_revloraplus_adamw_cont250_s1", 100),
                (400, "post2_kk_r32_pglora1p0_revloraplus_adamw_cont250_s1", 150),
                (450, "post2_kk_r32_pglora1p0_revloraplus_adamw_cont400_s1", 50),
                (500, "post2_kk_r32_pglora1p0_revloraplus_adamw_cont400_s1", 100),
            ],
        },
    }
    math_trajectories: dict[str, dict[str, Any]] = {
        "math_r1_kaiming": {
            "a0_src": ("post1_math_r1_s1", 0),
            "steps": [(s, "post1_math_r1_s1", s) for s in [0, 50, 100, 150, 200]],
        },
    }

    adapter_cache: dict[tuple[str, int], tuple[float, dict[tuple[int, str], dict[str, torch.Tensor]]]] = {}

    def get_adapter(run: str, step: int) -> tuple[float, dict[tuple[int, str], dict[str, torch.Tensor]]]:
        if (run, step) not in adapter_cache:
            cfg, wt = download_adapter(run, step)
            scale = float(cfg["lora_alpha"]) / float(cfg["r"])
            adapter_cache[(run, step)] = (scale, wt)
        return adapter_cache[(run, step)]

    log("Downloading all LoRA checkpoints from HF Hub...")
    for group in (kk_trajectories, math_trajectories):
        for tspec in group.values():
            get_adapter(*tspec["a0_src"])
            for _, run, lstep in tspec["steps"]:
                get_adapter(run, lstep)
    log(f"Loaded {len(adapter_cache)} unique LoRA checkpoints.")

    # =========================================================================
    # PHASE A1: Exact input moments + PCs + raw/centered activation trajectories
    # Process in 3 layer blocks (0..11, 12..23, 24..35) so CPU RAM stays < 10 GB.
    # =========================================================================
    kk_seqs = load_eval_sequences(tokenizer, "data/processed/kk_val_200.parquet", "post1_kk_r1_s1", 200, n_prompts=args.n_prompts)
    math_seqs = load_eval_sequences(tokenizer, "data/processed/math_val_200.parquet", "post1_math_r1_s1", 200, n_prompts=args.n_prompts)
    log(f"Prepared {len(kk_seqs)} K&K sequences ({sum(len(s) for s in kk_seqs)} tok) and {len(math_seqs)} MATH sequences ({sum(len(s) for s in math_seqs)} tok).")

    # Store per-(layer, proj) K&K and MATH input statistics (mean, top PCs, energy shares)
    input_stats: dict[str, list[dict[str, Any]]] = {"kk": [], "math": []}
    # Keep x_bar and top-8 raw & centered PCs for K&K (used in Phase A2 for Step-0 grad comparison)
    kk_input_basis: dict[tuple[int, str], dict[str, torch.Tensor]] = {}

    traj_rows: dict[str, dict[int, list[dict[str, Any]]]] = {
        tname: defaultdict(list) for tname in [*kk_trajectories.keys(), *math_trajectories.keys()]
    }

    # Alignment of key trained checkpoints & PG-LoRA A_0 with x_bar and top PCs
    pc_align_targets = {
        "kk_r1_st200_da": ("post1_kk_r1_s1", 0, "post1_kk_r1_s1", 200, True),
        "kk_r32_1e4_st150_da": ("post1_kk_r32_s1", 0, "post1_kk_r32_s1", 150, True),
        "kk_r32_3e5_st250_da": ("post2_kk_r32_lr3e5_s1", 0, "post2_kk_r32_lr3e5_s1", 250, True),
        "kk_pglora_a0": ("post2_kk_r32_pglora1p0_revloraplus_adamw_s1", 0, "post2_kk_r32_pglora1p0_revloraplus_adamw_s1", 0, False),
        "math_r1_st200_da": ("post1_math_r1_s1", 0, "post1_math_r1_s1", 200, True),
    }
    pc_align_rows: dict[str, dict[str, list[dict[str, Any]]]] = {
        ds: {k: [] for k in pc_align_targets} for ds in ("kk", "math")
    }

    for ds_name, seqs, trajs in [
        ("kk", kk_seqs, kk_trajectories),
        ("math", math_seqs, math_trajectories),
    ]:
        for blk_start in (0, 12, 24):
            blk = range(blk_start, blk_start + 12)
            t_b = time.time()
            moments = collect_moments_for_layers(model, seqs, blk, device)
            log(f"[{ds_name}] Collected exact moments for layers {blk_start}-{blk_start+11} in {time.time()-t_b:.1f}s")

            for layer in blk:
                # Cache per-stream spectral decomposition on GPU once per layer
                stream_gpu: dict[str, dict[str, Any]] = {}
                for rep_proj in HOOK_PROJS:
                    m = moments.pop((layer, rep_proj))
                    n_tok = int(m["n"])
                    gram_g = m["gram"].to(device=device, dtype=torch.float32)
                    xbar_g = m["xbar"].to(device=device, dtype=torch.float32)
                    tr_raw = float(torch.diagonal(gram_g).sum().item())
                    mean_sq_sum = n_tok * float((xbar_g * xbar_g).sum().item())
                    tr_cent = max(tr_raw - mean_sq_sum, EPS)

                    # Fast, accurate top-32 eigenvectors of symmetric PSD Gram matrices via svd_lowrank on GPU
                    torch.manual_seed(42)
                    u_raw, s_raw, _ = torch.svd_lowrank(gram_g, q=48, niter=8)
                    top_raw_vals = s_raw[:32].clamp_min(0.0)
                    top_raw_vecs = u_raw[:, :32].T.contiguous()  # (32, d_in)

                    gram_cent = gram_g - n_tok * torch.outer(xbar_g, xbar_g)
                    torch.manual_seed(42)
                    u_c, s_c, _ = torch.svd_lowrank(gram_cent, q=48, niter=8)
                    top_c_vals = s_c[:32].clamp_min(0.0)
                    top_c_vecs = u_c[:, :32].T.contiguous()  # (32, d_in)

                    del gram_cent, u_raw, s_raw, u_c, s_c

                    stream_gpu[rep_proj] = {
                        "n": n_tok,
                        "gram": gram_g,
                        "xbar": xbar_g,
                        "tr_raw": tr_raw,
                        "tr_cent": tr_cent,
                        "mean_energy_frac": mean_sq_sum / max(tr_raw, EPS),
                        "raw_top1_frac": float(top_raw_vals[0].item()) / max(tr_raw, EPS),
                        "raw_top4_frac": float(top_raw_vals[:4].sum().item()) / max(tr_raw, EPS),
                        "raw_top8_frac": float(top_raw_vals[:8].sum().item()) / max(tr_raw, EPS),
                        "raw_top32_frac": float(top_raw_vals[:32].sum().item()) / max(tr_raw, EPS),
                        "cent_top1_frac": float(top_c_vals[0].item()) / max(tr_cent, EPS),
                        "cent_top4_frac": float(top_c_vals[:4].sum().item()) / max(tr_cent, EPS),
                        "cent_top8_frac": float(top_c_vals[:8].sum().item()) / max(tr_cent, EPS),
                        "cent_top32_frac": float(top_c_vals[:32].sum().item()) / max(tr_cent, EPS),
                        "top_raw_vecs": top_raw_vecs,
                        "top_c_vecs": top_c_vecs,
                    }
                    if ds_name == "kk":
                        kk_input_basis[(layer, rep_proj)] = {
                            "xbar": xbar_g.cpu(),
                            "top_raw_vecs": top_raw_vecs[:8].cpu(),
                            "top_c_vecs": top_c_vecs[:8].cpu(),
                        }

                for proj in TARGET_MODULES:
                    sg = stream_gpu[STREAM_REP[proj]]
                    input_stats[ds_name].append({
                        "layer": layer,
                        "proj": proj,
                        "mean_energy_frac": sg["mean_energy_frac"],
                        "raw_top1_frac": sg["raw_top1_frac"],
                        "raw_top4_frac": sg["raw_top4_frac"],
                        "raw_top8_frac": sg["raw_top8_frac"],
                        "raw_top32_frac": sg["raw_top32_frac"],
                        "cent_top1_frac": sg["cent_top1_frac"],
                        "cent_top4_frac": sg["cent_top4_frac"],
                        "cent_top8_frac": sg["cent_top8_frac"],
                        "cent_top32_frac": sg["cent_top32_frac"],
                    })

                    # Evaluate all trajectory checkpoints on this (layer, proj)
                    for tname, tspec in trajs.items():
                        _, wt0 = get_adapter(*tspec["a0_src"])
                        a0_g = wt0[(layer, proj)]["A"].to(device=device)
                        for gstep, run, lstep in tspec["steps"]:
                            scale, wtt = get_adapter(run, lstep)
                            at_g = wtt[(layer, proj)]["A"].to(device=device)
                            bt_g = wtt[(layer, proj)]["B"].to(device=device)
                            m_row = eval_quadratic_metrics(
                                a0_g, at_g, bt_g, scale,
                                sg["gram"], sg["xbar"], sg["n"], sg["tr_raw"], sg["tr_cent"],
                            )
                            m_row["layer"] = layer
                            m_row["proj"] = proj
                            traj_rows[tname][gstep].append(m_row)

                    # Evaluate alignment of key Delta_A / PG A_0 with x_bar and top PCs
                    for pname, (r0, s0, rt, st, is_diff) in pc_align_targets.items():
                        _, wt0 = get_adapter(r0, s0)
                        _, wtt = get_adapter(rt, st)
                        mat = (wtt[(layer, proj)]["A"] - wt0[(layer, proj)]["A"]) if is_diff else wtt[(layer, proj)]["A"]
                        mat_g = mat.to(device=device)
                        pc_align_rows[ds_name][pname].append({
                            "layer": layer,
                            "proj": proj,
                            "cap_xbar": subspace_capture(mat_g, sg["xbar"]),
                            "cap_raw_pc1": subspace_capture(mat_g, sg["top_raw_vecs"][0]),
                            "cap_raw_pc8": subspace_capture(mat_g, sg["top_raw_vecs"][:8]),
                            "cap_cent_pc1": subspace_capture(mat_g, sg["top_c_vecs"][0]),
                            "cap_cent_pc8": subspace_capture(mat_g, sg["top_c_vecs"][:8]),
                        })

                del stream_gpu
                torch.cuda.empty_cache()

            del moments
            gc.collect()

    # =========================================================================
    # PHASE A2: Exact Step-0 Dr. GRPO Gradient G + Power-Iteration Check (AdamW)
    # =========================================================================
    log("Phase A2: Computing exact Step-0 Dr. GRPO gradient G...")
    t_g = time.time()
    grads = compute_step0_dr_grpo_grads(model, tokenizer, device)
    log(f"Step-0 Dr. GRPO gradient computed in {time.time() - t_g:.1f}s")

    # Free model from GPU VRAM before SVD/alignment math
    del model
    gc.collect()
    torch.cuda.empty_cache()

    grad_pc_rows: list[dict[str, Any]] = []
    pi_targets = [
        ("r1_kaiming", "post1_kk_r1_s1", [10, 20, 50, 100, 200]),
        ("r32_kaiming_1e4", "post1_kk_r32_s1", [10, 20, 50, 100, 150]),
        ("r32_kaiming_3e5", "post2_kk_r32_lr3e5_s1", [10, 20, 50, 100, 200]),
    ]
    pi_rows: dict[str, dict[int, list[dict[str, Any]]]] = {
        name: defaultdict(list) for name, _, _ in pi_targets
    }

    torch.manual_seed(42)
    for layer in range(36):
        for proj in TARGET_MODULES:
            g = grads[(layer, proj)].to(device=device, dtype=torch.float32)  # (d_out, d_in)
            # Top-32 right singular vectors of G
            min_dim = min(g.shape)
            u_gt, _, _ = torch.svd_lowrank(g.T, q=min(64, min_dim), niter=8)
            v_top = u_gt[:, :32].T.contiguous()  # (32, d_in)
            v_top = v_top / v_top.norm(dim=1, keepdim=True).clamp_min(EPS)
            v1_g = v_top[0]  # (d_in,)

            basis = kk_input_basis[(layer, STREAM_REP[proj])]
            xbar_g = basis["xbar"].to(device=device)
            raw_pcs_g = basis["top_raw_vecs"].to(device=device)
            cent_pcs_g = basis["top_c_vecs"].to(device=device)

            grad_pc_rows.append({
                "layer": layer,
                "proj": proj,
                "v1_cap_xbar": subspace_capture(v1_g.unsqueeze(0), xbar_g),
                "v1_cap_raw_pc1": subspace_capture(v1_g.unsqueeze(0), raw_pcs_g[0]),
                "v1_cap_cent_pc1": subspace_capture(v1_g.unsqueeze(0), cent_pcs_g[0]),
                "v1_cap_cent_pc8": subspace_capture(v1_g.unsqueeze(0), cent_pcs_g[:8]),
                "v32_cap_xbar": subspace_capture(v_top, xbar_g),
                "v32_cap_raw_pc1": subspace_capture(v_top, raw_pcs_g[0]),
                "v32_cap_cent_pc1": subspace_capture(v_top, cent_pcs_g[0]),
                "v32_cap_cent_pc8": subspace_capture(v_top, cent_pcs_g[:8]),
            })

            # Power-iteration comparison for early & late Delta_A
            for name, run, steps in pi_targets:
                _, wt0 = get_adapter(run, 0)
                a0 = wt0[(layer, proj)]["A"].to(device=device)  # (r, d_in)
                ga0t = g @ a0.T  # (d_out, r)
                p_sgd = ga0t.T @ g  # (r, d_in) = A_0 G^T G
                p_adam_raw = torch.sign(ga0t).T @ g  # (r, d_in) = sign(G A_0^T)^T G
                p_adam_sgn = torch.sign(p_adam_raw)  # (r, d_in)

                for st in steps:
                    _, wtt = get_adapter(run, st)
                    da = wtt[(layer, proj)]["A"].to(device=device) - a0
                    m_sgd = row_cos_alignment(da, p_sgd)
                    m_adam_raw = row_cos_alignment(da, p_adam_raw)
                    m_adam_sgn = row_cos_alignment(da, p_adam_sgn)
                    pi_rows[name][st].append({
                        "layer": layer,
                        "proj": proj,
                        "sgd_fro_cos": m_sgd["fro_cos"],
                        "sgd_abs_cos": m_sgd["abs_fro_cos"],
                        "sgd_row_cos": m_sgd["mean_row_cos"],
                        "sgd_subspace": m_sgd["subspace_overlap"],
                        "adam_raw_fro_cos": m_adam_raw["fro_cos"],
                        "adam_raw_abs_cos": m_adam_raw["abs_fro_cos"],
                        "adam_raw_subspace": m_adam_raw["subspace_overlap"],
                        "adam_sgn_fro_cos": m_adam_sgn["fro_cos"],
                        "adam_sgn_abs_cos": m_adam_sgn["abs_fro_cos"],
                        "adam_sgn_subspace": m_adam_sgn["subspace_overlap"],
                        "da_cap_v1g": subspace_capture(da, v1_g),
                        "da_cap_xbar": subspace_capture(da, xbar_g),
                        "da_cap_cent_pc1": subspace_capture(da, cent_pcs_g[0]),
                    })

    # =========================================================================
    # Aggregate & Save
    # =========================================================================
    traj_metric_keys = [
        "rms_a_over_x", "rms_a0_over_x", "rms_a_over_a0", "rms_da_over_a0",
        "cos_act_a0_da", "rms_ba_over_ba0", "rms_bda_over_ba0", "scaled_rms_ba_over_x",
        "c_rms_a_over_x", "c_rms_a0_over_x", "c_rms_a_over_a0", "c_rms_da_over_a0",
        "c_cos_act_a0_da", "c_rms_ba_over_ba0", "c_rms_bda_over_ba0",
        "unit_b_eff_step", "c_unit_b_eff_step", "weight_ratio_a", "norm_at_over_a0",
    ]
    input_stat_keys = [
        "mean_energy_frac", "raw_top1_frac", "raw_top4_frac", "raw_top8_frac", "raw_top32_frac",
        "cent_top1_frac", "cent_top4_frac", "cent_top8_frac", "cent_top32_frac",
    ]
    pc_align_keys = ["cap_xbar", "cap_raw_pc1", "cap_raw_pc8", "cap_cent_pc1", "cap_cent_pc8"]
    grad_pc_keys = [
        "v1_cap_xbar", "v1_cap_raw_pc1", "v1_cap_cent_pc1", "v1_cap_cent_pc8",
        "v32_cap_xbar", "v32_cap_raw_pc1", "v32_cap_cent_pc1", "v32_cap_cent_pc8",
    ]
    pi_keys = [
        "sgd_fro_cos", "sgd_abs_cos", "sgd_row_cos", "sgd_subspace",
        "adam_raw_fro_cos", "adam_raw_abs_cos", "adam_raw_subspace",
        "adam_sgn_fro_cos", "adam_sgn_abs_cos", "adam_sgn_subspace",
        "da_cap_v1g", "da_cap_xbar", "da_cap_cent_pc1",
    ]

    payload: dict[str, Any] = {
        "meta": {
            "base_model": BASE_MODEL,
            "n_prompts": args.n_prompts,
            "kk_tokens": sum(len(s) for s in kk_seqs),
            "math_tokens": sum(len(s) for s in math_seqs),
            "elapsed_sec": round(time.time() - t_start, 1),
        },
        "input_moments": {
            ds: {sc: agg_subset(rows, input_stat_keys) for sc, rows in subset_groups(input_stats[ds]).items()}
            for ds in ("kk", "math")
        },
        "trajectories": {
            tname: {
                str(gstep): {sc: agg_subset(rows, traj_metric_keys) for sc, rows in subset_groups(step_rows).items()}
                for gstep, step_rows in sorted(step_map.items())
            }
            for tname, step_map in traj_rows.items()
        },
        "pc_alignment": {
            ds: {
                pname: {sc: agg_subset(rows, pc_align_keys) for sc, rows in subset_groups(prows).items()}
                for pname, prows in pmap.items()
            }
            for ds, pmap in pc_align_rows.items()
        },
        "step0_grad_pc_alignment": {
            sc: agg_subset(rows, grad_pc_keys) for sc, rows in subset_groups(grad_pc_rows).items()
        },
        "power_iteration": {
            name: {
                str(st): {sc: agg_subset(rows, pi_keys) for sc, rows in subset_groups(srows).items()}
                for st, srows in sorted(smap.items())
            }
            for name, smap in pi_rows.items()
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.time() - t_start:.1f}s")

    # Print crisp console highlights
    print("\n=== SUMMARY: INPUT MEAN ENERGY FRACTION (K&K L12-23) ===")
    for sc in ["l12_23_up_proj", "l12_23_gate_proj", "l12_23_down_proj", "l12_23_attn"]:
        im = payload["input_moments"]["kk"][sc]
        print(f"  {sc:18s}: mean_E={im['mean_energy_frac']['mean']*100:5.1f}%, raw_PC1={im['raw_top1_frac']['mean']*100:5.1f}%, cent_PC1={im['cent_top1_frac']['mean']*100:5.1f}%, cent_PC8={im['cent_top8_frac']['mean']*100:5.1f}%")

    print("\n=== SUMMARY: ||Ax||/||A0x|| & CENTERED ||dAx||/||A0x|| (L12-23 MLP) ===")
    for tname, smap in payload["trajectories"].items():
        pts = []
        for st, sc_map in smap.items():
            m = sc_map["l12_23_mlp"]
            pts.append(f"st{st}:Ax/A0x={m['rms_a_over_a0']['mean']:.2f}(c:{m['c_rms_a_over_a0']['mean']:.2f}),dA/A0={m['rms_da_over_a0']['mean']:.2f}(c:{m['c_rms_da_over_a0']['mean']:.2f}),cos={m['cos_act_a0_da']['mean']:+.2f}(c:{m['c_cos_act_a0_da']['mean']:+.2f})")
        print(f"  {tname:18s}: " + " | ".join(pts))

    print("\n=== SUMMARY: POWER ITERATION Delta_A vs A0 G^T G (L12-23 MLP) ===")
    for name, smap in payload["power_iteration"].items():
        for st, sc_map in smap.items():
            m = sc_map["l12_23_mlp"]
            print(f"  {name:16s} st{st:>3s}: sgd_cos={m['sgd_fro_cos']['mean']:+.3f} (sub={m['sgd_subspace']['mean']:.3f}), adam_raw={m['adam_raw_fro_cos']['mean']:+.3f} (sub={m['adam_raw_subspace']['mean']:.3f}), adam_sgn={m['adam_sgn_fro_cos']['mean']:+.3f}, cap_v1G={m['da_cap_v1g']['mean']:.3f}, cap_xbar={m['da_cap_xbar']['mean']:.3f}")

    if args.upload_hf:
        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo=f"artifacts/{out_path.name}",
            repo_id=HF_REPO,
            repo_type="dataset",
            commit_message=f"Add {out_path.name} (Fable geometry audit)",
        )
        log(f"Uploaded artifacts/{out_path.name} to HF Hub.")


if __name__ == "__main__":
    main()
