#!/usr/bin/env python3
"""
O-LoRA 15-Task Long Sequence Benchmark on Qwen3-4B (Orders 4, 5, 6) — v2 (Audited by Opus 5.6).

Compares 5 matched-rank sequential LoRA arms (k=16):
  1. standard        : Sequential LoRA (IncLoRA), no projection
  2. full_a_proj_k16 : A_eff = A(I - V V^T), V = top-16 SVD of pooled effective full A_1..A_t
  3. da_proj_k16     : A_eff = A(I - V V^T), V = top-16 SVD of pooled effective dA_1..dA_t (dA_eff = (A - A_0)(I - V V^T))
  4. proj_inputs_k16 : A_eff = A(I - V V^T), V = top-16 SVD of pooled old-task activations X_1..X_t (non-pad, pos>0)
  5. proj_random_k16 : A_eff = A(I - V V^T), V = 16 deterministic random orthonormal directions

Audited fixes included:
  - Head+tail truncation in BOTH training AND eval (never cuts MultiRC question or Answer: cue)
  - Strict exact-match on first line (no startswith false positives on COPA A/B or AG News/Yahoo)
  - All final-eval generations saved per run (for full rescoring/audit)
  - Deterministic zlib.crc32 seeding (resume-safe across Python processes)
  - FP32 LoRA parameters A, B (and FP32 AdamW state) + FP32 CPU master weights
  - Effective A / effective dA stored in basis history
  - Padding + position-0 tokens masked in activation collection
  - Zero-shot base model evaluated on all 15 tasks + shared held-out test sketches for apples-to-apples coverage
  - Invalid MNLI '-' labels dropped
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import random
import re
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

TASK_ORDERS: dict[str, list[str]] = {
    "order4": [
        "MNLI", "CB", "WiC", "COPA", "QQP", "BoolQA", "RTE",
        "IMDB", "yelp", "amazon", "SST-2", "dbpedia", "agnews", "MultiRC", "yahoo",
    ],
    "order5": [
        "MultiRC", "BoolQA", "WiC", "MNLI", "CB", "COPA", "QQP",
        "RTE", "IMDB", "SST-2", "dbpedia", "agnews", "yelp", "amazon", "yahoo",
    ],
    "order6": [
        "yelp", "amazon", "MNLI", "CB", "COPA", "QQP", "RTE",
        "IMDB", "SST-2", "dbpedia", "agnews", "yahoo", "MultiRC", "BoolQA", "WiC",
    ],
}

ALL_TASKS: list[str] = list(TASK_ORDERS["order4"])

TASK_TO_CATEGORY: dict[str, str] = {
    "BoolQA": "BoolQA",
    "COPA": "COPA",
    "MultiRC": "MultiRC",
    "CB": "NLI",
    "MNLI": "NLI",
    "RTE": "NLI",
    "QQP": "QQP",
    "IMDB": "SC",
    "SST-2": "SC",
    "amazon": "SC",
    "yelp": "SC",
    "agnews": "TC",
    "dbpedia": "TC",
    "yahoo": "TC",
    "WiC": "WiC",
}

INSTRUCTIONS: dict[str, str] = {
    "NLI": 'What is the logical relationship between the "sentence 1" and the "sentence 2"? Choose one from the option.\n',
    "QQP": 'Whether the "first sentence" and the "second sentence" have the same meaning? Choose one from the option.\n',
    "SC": "What is the sentiment of the following paragraph? Choose one from the option.\n",
    "TC": "What is the topic of the following paragraph? Choose one from the option.\n",
    "BoolQA": "According to the following passage, is the question true or false? Choose one from the option.\n",
    "MultiRC": "According to the following passage and question, is the candidate answer true or false? Choose one from the option.\n",
    "WiC": "Given a word and two sentences, whether the word is used with the same sense in both sentence? Choose one from the option.\n",
    "COPA": "",
}


def stable_id(text: str) -> int:
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def truncate_head_tail(ids: list[int], max_p: int) -> list[int]:
    if len(ids) <= max_p:
        return ids
    head = max_p // 2
    tail = max_p - head
    return ids[:head] + ids[-tail:]


def load_task_data(
    benchmark_dir: Path,
    task_name: str,
    max_train: int | None,
    max_eval: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    cat = TASK_TO_CATEGORY[task_name]
    tdir = benchmark_dir / cat / task_name
    with open(tdir / "labels.json") as f:
        labels: list[str] = json.load(f)
    valid_labels = {l.strip().lower() for l in labels}
    with open(tdir / "train.json") as f:
        raw_train: list[dict[str, Any]] = json.load(f)
    with open(tdir / "test.json") as f:
        raw_test: list[dict[str, Any]] = json.load(f)

    instr = INSTRUCTIONS[cat]
    labels_str = ", ".join(labels)

    def fmt(idx: int, row: dict[str, Any]) -> dict[str, Any] | None:
        lbl = str(row["label"]).strip()
        if lbl.lower() not in valid_labels:
            return None  # Drops invalid '-' labels in MNLI
        sent = str(row["sentence"])
        if cat == "COPA":
            prompt = f"{sent}\nAnswer:"
        else:
            prompt = f"{instr}Option: {labels_str} \n{sent}\nAnswer:"
        return {"idx": idx, "prompt": prompt, "label": lbl}

    train_rows = [x for i, r in enumerate(raw_train) if (x := fmt(i, r)) is not None]
    test_rows = [x for i, r in enumerate(raw_test) if (x := fmt(i, r)) is not None]

    tid = stable_id(task_name) % 100000
    rng = random.Random(seed * 100003 + tid)
    rng.shuffle(train_rows)
    if max_train is not None and len(train_rows) > max_train:
        train_rows = train_rows[:max_train]

    if len(test_rows) > max_eval:
        rng_e = random.Random(12345 + tid)
        idx = list(range(len(test_rows)))
        rng_e.shuffle(idx)
        test_rows = [test_rows[i] for i in idx[:max_eval]]

    return train_rows, test_rows, labels


def top_k_right_singular_vectors(M: torch.Tensor, k: int) -> torch.Tensor:
    """Fast exact top-k right singular vectors of M (n x d_in) via Gram eigh when n <= d_in."""
    M = M.float()
    n, d = M.shape
    k_eff = min(k, n, d)
    if k_eff == 0:
        return torch.zeros((d, 0), dtype=torch.float32)
    if n <= d:
        G = M @ M.T
        evals, evecs = torch.linalg.eigh(G)
        order = torch.argsort(evals, descending=True)[:k_eff]
        evals = evals[order]
        evecs = evecs[:, order]
        keep = evals > 1e-10
        if not keep.any():
            return torch.zeros((d, 0), dtype=torch.float32)
        evals = evals[keep]
        evecs = evecs[:, keep]
        V = (M.T @ evecs) / torch.sqrt(evals).unsqueeze(0)
        V, _ = torch.linalg.qr(V, mode="reduced")
        return V
    else:
        _, _, Vt = torch.linalg.svd(M, full_matrices=False)
        return Vt[:k_eff].T.contiguous()


class ProjectedLoRALinear(nn.Module):
    """Wraps a frozen BF16 nn.Linear with FP32 LoRA (B @ A_eff), where A_eff = A(I - V V^T)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scaling = alpha / float(r)
        d_out, d_in = base.weight.shape
        device = base.weight.device
        # Keep A, B, and V in FP32 so AdamW & dA have zero BF16 rounding distortion
        self.A = nn.Parameter(torch.empty((r, d_in), device=device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros((d_out, r), device=device, dtype=torch.float32))
        self.register_buffer("V", torch.zeros((d_in, 0), device=device, dtype=torch.float32), persistent=False)
        self.A0_cpu: torch.Tensor = torch.empty((r, d_in), dtype=torch.float32)
        self.reset_lora()

    def reset_lora(
        self,
        *,
        init_mode: str = "kaiming",
        a_init: torch.Tensor | None = None,
        freeze_a: bool = False,
    ) -> None:
        with torch.no_grad():
            d_out, d_in = self.base.weight.shape
            if init_mode == "kaiming":
                nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
                self.B.zero_()
            elif init_mode == "reverse":
                self.A.zero_()
                bound_b = 1.0 / math.sqrt(d_in * d_out)
                self.B.uniform_(-bound_b, bound_b)
            elif init_mode == "custom_a":
                assert a_init is not None
                self.A.copy_(a_init.to(device=self.A.device, dtype=torch.float32))
                self.B.zero_()
            else:
                raise ValueError(f"Unknown init_mode: {init_mode}")
            self.A.requires_grad_(not freeze_a)
            self.B.requires_grad_(True)
            self.A0_cpu = self.A.detach().float().cpu().clone()

    def set_projector(self, V_cpu: torch.Tensor | None) -> None:
        d_in = self.base.weight.shape[1]
        device = self.base.weight.device
        if V_cpu is None or V_cpu.numel() == 0:
            self.V = torch.zeros((d_in, 0), device=device, dtype=torch.float32)
        else:
            self.V = V_cpu.to(device=device, dtype=torch.float32)

    def project_matrix(self, M: torch.Tensor) -> torch.Tensor:
        if self.V.shape[1] == 0:
            return M
        return M - (M @ self.V) @ self.V.T

    def effective_A(self) -> torch.Tensor:
        return self.project_matrix(self.A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        A_eff = self.effective_A().to(dtype=x.dtype)
        B_cast = self.B.to(dtype=x.dtype)
        delta = (x @ A_eff.T) @ B_cast.T
        return out + self.scaling * delta


def attach_lora(model: nn.Module, r: int, alpha: int) -> dict[str, ProjectedLoRALinear]:
    lora_map: dict[str, ProjectedLoRALinear] = {}
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and any(name.endswith(t) for t in TARGET_MODULES):
            parent_name, attr = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            wrapped = ProjectedLoRALinear(module, r=r, alpha=alpha)
            setattr(parent, attr, wrapped)
            lora_map[name] = wrapped
    return lora_map


def snapshot_base_weights_fp32(lora_map: dict[str, ProjectedLoRALinear]) -> dict[str, torch.Tensor]:
    return {k: m.base.weight.detach().float().cpu().clone() for k, m in lora_map.items()}


def restore_base_weights(
    lora_map: dict[str, ProjectedLoRALinear],
    init_weights: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    master: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for k, m in lora_map.items():
            w = init_weights[k].clone()
            master[k] = w
            m.base.weight.copy_(w.to(device=m.base.weight.device, dtype=m.base.weight.dtype))
            m.set_projector(None)
            m.reset_lora()
    return master


def merge_into_fp32_master(
    lora_map: dict[str, ProjectedLoRALinear],
    master: dict[str, torch.Tensor],
) -> None:
    with torch.no_grad():
        for k, m in lora_map.items():
            A_eff = m.effective_A().detach().float().cpu()
            B = m.B.detach().float().cpu()
            master[k].add_(m.scaling * (B @ A_eff))
            m.base.weight.copy_(master[k].to(device=m.base.weight.device, dtype=m.base.weight.dtype))


def tokenize_sft_batch(
    tokenizer: Any,
    batch: list[dict[str, Any]],
    max_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    input_ids_list: list[list[int]] = []
    labels_list: list[list[int]] = []
    eos = tokenizer.eos_token_id

    for row in batch:
        p_ids = tokenizer.encode(row["prompt"], add_special_tokens=True)
        a_ids = tokenizer.encode(" " + row["label"], add_special_tokens=False) + [eos]
        p_ids = truncate_head_tail(p_ids, max_len - len(a_ids))
        ids = p_ids + a_ids
        lbl = [-100] * len(p_ids) + a_ids
        input_ids_list.append(ids)
        labels_list.append(lbl)

    pad_id = tokenizer.pad_token_id
    max_b = ((max(len(x) for x in input_ids_list) + 7) // 8) * 8
    B = len(batch)
    input_ids = torch.full((B, max_b), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((B, max_b), dtype=torch.long)
    labels = torch.full((B, max_b), -100, dtype=torch.long)
    for i, (ids, lbl) in enumerate(zip(input_ids_list, labels_list)):
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        attn_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(lbl, dtype=torch.long)
    return input_ids.to(device), attn_mask.to(device), labels.to(device)


def normalize_pred_first_line(gen: str) -> str:
    line = gen.strip().split("\n")[0].strip().lower()
    # Strip trailing period/punctuation only (never startswith!)
    line = re.sub(r"[.\s!?,;:]+$", "", line)
    return line


@torch.no_grad()
def evaluate_task(
    model: nn.Module,
    tokenizer: Any,
    test_rows: list[dict[str, Any]],
    max_len: int,
    eval_bs: int,
    device: torch.device,
    save_rows: bool = False,
) -> tuple[float, list[dict[str, Any]]]:
    model.eval()
    pad_id = tokenizer.pad_token_id
    correct = 0
    total = len(test_rows)
    saved: list[dict[str, Any]] = []
    max_p = max_len - 12

    for start in range(0, total, eval_bs):
        chunk = test_rows[start : start + eval_bs]
        # Identical head+tail truncation as training so Answer: & MultiRC question are NEVER cut!
        enc_list = [truncate_head_tail(tokenizer.encode(r["prompt"], add_special_tokens=True), max_p) for r in chunk]
        max_b = max(len(x) for x in enc_list)
        B = len(chunk)
        # Left-pad for batched greedy generation
        input_ids = torch.full((B, max_b), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((B, max_b), dtype=torch.long)
        for i, ids in enumerate(enc_list):
            L = len(ids)
            input_ids[i, max_b - L :] = torch.tensor(ids, dtype=torch.long)
            attn_mask[i, max_b - L :] = 1

        out = model.generate(
            input_ids=input_ids.to(device),
            attention_mask=attn_mask.to(device),
            max_new_tokens=10,
            do_sample=False,
            pad_token_id=pad_id,
        )
        gens = tokenizer.batch_decode(out[:, max_b:], skip_special_tokens=True)
        for row, gen in zip(chunk, gens):
            gold = row["label"].strip().lower()
            pred = normalize_pred_first_line(gen)
            ok = pred == gold
            if ok:
                correct += 1
            if save_rows:
                saved.append({"idx": row["idx"], "gold": row["label"], "pred": gen.strip(), "ok": ok})

    return correct / max(total, 1), saved


@torch.no_grad()
def collect_task_activations(
    model: nn.Module,
    target_map: dict[str, ProjectedLoRALinear],
    tokenizer: Any,
    rows: list[dict[str, Any]],
    max_len: int,
    sample_n: int,
    tokens_per_layer: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Collect non-pad, pos>0 layer-input activations on a sample of prompts, compressed to top-32 weighted sketch."""
    model.eval()
    sub = rows[:sample_n]
    buffers: dict[str, list[torch.Tensor]] = {k: [] for k in target_map}
    handles = []
    cur_valid_mask: list[torch.Tensor] = []  # mutable 1-element holder for current batch mask

    def make_hook(layer_name: str):
        def hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            x = inp[0].detach()  # (B, L, d_in)
            mask = cur_valid_mask[0]  # (B, L) bool: non-pad AND pos > 0
            flat = x[mask]
            if flat.shape[0] == 0:
                return
            if flat.shape[0] > 64:
                idx = torch.linspace(0, flat.shape[0] - 1, 64, device=flat.device).long()
                flat = flat[idx]
            buffers[layer_name].append(flat.float().cpu())
        return hook

    for name, mod in target_map.items():
        handles.append(mod.register_forward_pre_hook(make_hook(name)))

    pad_id = tokenizer.pad_token_id
    bs = 8
    max_p = max_len - 12
    for start in range(0, len(sub), bs):
        chunk = sub[start : start + bs]
        enc_list = [truncate_head_tail(tokenizer.encode(r["prompt"], add_special_tokens=True), max_p) for r in chunk]
        max_b = max(len(x) for x in enc_list)
        B = len(chunk)
        input_ids = torch.full((B, max_b), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((B, max_b), dtype=torch.long)
        valid_mask = torch.zeros((B, max_b), dtype=torch.bool)
        for i, ids in enumerate(enc_list):
            L = len(ids)
            input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
            attn_mask[i, :L] = 1
            if L > 1:
                valid_mask[i, 1:L] = True  # Drop position 0 AND all padding!
        cur_valid_mask.clear()
        cur_valid_mask.append(valid_mask.to(device))
        model(input_ids=input_ids.to(device), attention_mask=attn_mask.to(device), use_cache=False)

    for h in handles:
        h.remove()

    sketches: dict[str, torch.Tensor] = {}
    for name, chunks in buffers.items():
        if not chunks:
            d_in = target_map[name].base.weight.shape[1]
            sketches[name] = torch.zeros((0, d_in), dtype=torch.float32)
            continue
        X = torch.cat(chunks, dim=0)
        if X.shape[0] > tokens_per_layer:
            idx = torch.linspace(0, X.shape[0] - 1, tokens_per_layer).long()
            X = X[idx]
        G = X @ X.T
        evals, evecs = torch.linalg.eigh(G)
        k_s = min(32, X.shape[0])
        order = torch.argsort(evals, descending=True)[:k_s]
        evals = evals[order].clamp(min=0.0)
        evecs = evecs[:, order]
        keep = evals > 1e-10
        if keep.any():
            ev = evals[keep]
            V = (X.T @ evecs[:, keep]) / torch.sqrt(ev).unsqueeze(0)
            sketches[name] = (V * torch.sqrt(ev).unsqueeze(0)).T.contiguous()
        else:
            sketches[name] = torch.zeros((0, X.shape[1]), dtype=torch.float32)
    return sketches


def compute_energy_coverage(
    V_map: dict[str, torch.Tensor],
    heldout_sketches: dict[str, dict[str, torch.Tensor]],
    seen_tasks: list[str],
    probe_layers: list[str],
) -> float:
    """Apples-to-apples fraction of held-out old-task activation energy covered by V."""
    if not seen_tasks:
        return 0.0
    covs: list[float] = []
    for name in probe_layers:
        V = V_map.get(name)
        if V is None or V.shape[1] == 0:
            covs.append(0.0)
            continue
        X = torch.cat([heldout_sketches[t][name] for t in seen_tasks], dim=0)
        total_e = float((X * X).sum().item())
        if total_e <= 1e-12:
            continue
        proj = X @ V
        covs.append(float((proj * proj).sum().item()) / total_e)
    return float(np.mean(covs)) if covs else 0.0


def compute_pairwise_overlap(
    mats_per_task: list[dict[str, torch.Tensor]],
    probe_layers: list[str],
) -> dict[str, Any]:
    """Mean off-diagonal subspace overlap (mean S^2, random floor r/d) and top-1 cosine."""
    n = len(mats_per_task)
    if n < 2:
        return {}
    by_type: dict[str, dict[str, list[float]]] = {}
    for name in probe_layers:
        mtype = "down_proj" if "down_proj" in name else "q_proj"
        by_type.setdefault(mtype, {"top1": [], "sub": [], "r_over_d": []})
        r, d_in = mats_per_task[0][name].shape
        by_type[mtype]["r_over_d"].append(r / float(d_in))
        Qs = []
        for t in range(n):
            M = mats_per_task[t][name].float()
            Q, _ = torch.linalg.qr(M.T, mode="reduced")
            Qs.append(Q)
        for i in range(n):
            for j in range(i + 1, n):
                S = torch.linalg.svdvals(Qs[i].T @ Qs[j])
                by_type[mtype]["top1"].append(float(S[0].item()))
                by_type[mtype]["sub"].append(float((S * S).mean().item()))
    out: dict[str, Any] = {}
    for mtype, vals in by_type.items():
        out[mtype] = {
            "mean_subspace_overlap": float(np.mean(vals["sub"])),
            "random_floor_r_over_d": float(np.mean(vals["r_over_d"])),
            "mean_top1_cos": float(np.mean(vals["top1"])),
        }
    return out


def build_contrastive_key_a0_map(
    cur_sketches: dict[str, torch.Tensor],
    old_basis: dict[str, torch.Tensor],
    rank: int,
    device: torch.device,
    seed: int,
    return_m: bool = False,
) -> dict[str, torch.Tensor] | tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Build A0 = Top-r right singular vectors of (I - P_old) X_new, RMS-matched to Kaiming on X_new."""
    a0_map: dict[str, torch.Tensor] = {}
    m_map: dict[str, float] = {}
    for name, sk_cpu in cur_sketches.items():
        X = sk_cpu.to(device=device, dtype=torch.float32)  # (m, d_in), m <= 32
        d_in = X.shape[1]
        V_old = old_basis.get(name)
        if V_old is not None and V_old.numel() > 0:
            V_old_g = V_old.to(device=device, dtype=torch.float32)
            if V_old_g.ndim == 1:
                V_old_g = V_old_g.unsqueeze(1)
            X_perp = X - (X @ V_old_g) @ V_old_g.T
        else:
            V_old_g = None
            X_perp = X

        if X_perp.shape[0] > 0:
            k_eff = min(rank, min(X_perp.shape))
            q = min(k_eff + 8, min(X_perp.shape))
            _, S, V = torch.svd_lowrank(X_perp, q=q, niter=4)
            valid = S[:k_eff] > 1e-5
            if valid.any():
                v_cols = V[:, :k_eff][:, valid]
                if V_old_g is not None:
                    v_cols = v_cols - V_old_g @ (V_old_g.T @ v_cols)
                q_cols = torch.linalg.qr(v_cols, mode="reduced").Q
            else:
                q_cols = torch.empty((d_in, 0), device=device, dtype=torch.float32)
        else:
            q_cols = torch.empty((d_in, 0), device=device, dtype=torch.float32)

        if q_cols.shape[1] < rank:
            need = rank - q_cols.shape[1]
            g = torch.Generator(device=device).manual_seed(seed * 100003 + (stable_id(name) & 0xFFFF))
            extra = torch.randn((d_in, need), generator=g, device=device, dtype=torch.float32)
            if V_old_g is not None:
                extra = extra - V_old_g @ (V_old_g.T @ extra)
            if q_cols.shape[1] > 0:
                extra = extra - q_cols @ (q_cols.T @ extra)
            extra = torch.linalg.qr(extra, mode="reduced").Q
            q_cols = torch.cat([q_cols, extra[:, :need]], dim=1)

        a_raw = q_cols[:, :rank].T  # (rank, d_in)
        if X.shape[0] > 0:
            target_rms = math.sqrt((rank / (3.0 * d_in)) * float((X * X).sum().item()))
            proj_out = X @ a_raw.T
            raw_rms = math.sqrt(float((proj_out * proj_out).sum().item()) + 1e-12)
            scale = target_rms / max(raw_rms, 1e-8)
            m_k = max((raw_rms / math.sqrt(3.0)) / max(target_rms, 1e-8), 1.0)
        else:
            scale = 1.0 / math.sqrt(3.0)
            m_k = 1.0
        a0_map[name] = (a_raw * scale).cpu().clone()
        m_map[name] = float(m_k)
    if return_m:
        return a0_map, m_map
    return a0_map


@torch.no_grad()
def compute_generic_xhat_15(
    model: nn.Module,
    lora_map: dict[str, ProjectedLoRALinear],
    tokenizer: Any,
    prompts: list[str],
    max_len: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Compute generic unit mean activation x_hat (d_in, 1) from external non-benchmark prompts."""
    rows = [{"prompt": p} for p in prompts]
    sketches = collect_task_activations(
        model, lora_map, tokenizer, rows, max_len=max_len,
        sample_n=len(rows), tokens_per_layer=512, device=device,
    )
    xhat: dict[str, torch.Tensor] = {}
    for name, sk in sketches.items():
        if sk.shape[0] > 0:
            v = top_k_right_singular_vectors(sk, 1)
            xhat[name] = v
        else:
            d_in = lora_map[name].base.weight.shape[1]
            xhat[name] = torch.zeros((d_in, 0), dtype=torch.float32)
    return xhat


def run_single(
    model: nn.Module,
    lora_map: dict[str, ProjectedLoRALinear],
    init_weights: dict[str, torch.Tensor],
    heldout_sketches: dict[str, dict[str, torch.Tensor]],
    xhat_generic: dict[str, torch.Tensor] | None,
    probe_layers: list[str],
    tokenizer: Any,
    benchmark_dir: Path,
    gen_dir: Path,
    order_name: str,
    arm: str,
    seed: int,
    lr: float,
    batch_size: int,
    micro_batch: int,
    max_len: int,
    max_train: int | None,
    max_eval: int,
    k_proj: int,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.time()
    set_seed(seed)
    master = restore_base_weights(lora_map, init_weights)
    tasks = TASK_ORDERS[order_name]
    grad_accum = max(1, batch_size // micro_batch)

    hist_full_a: dict[str, list[torch.Tensor]] = {k: [] for k in lora_map}
    hist_da: dict[str, list[torch.Tensor]] = {k: [] for k in lora_map}
    hist_acts: dict[str, list[torch.Tensor]] = {k: [] for k in lora_map}
    std_full_a_probe: list[dict[str, torch.Tensor]] = []
    std_da_probe: list[dict[str, torch.Tensor]] = []

    V_map: dict[str, torch.Tensor] = {}
    immediate_acc: dict[str, float] = {}
    rho_per_task: dict[str, float] = {}
    coverage_snapshots: dict[str, float] = {}
    loaded_tests: dict[str, list[dict[str, Any]]] = {}

    for t_idx, task_name in enumerate(tasks):
        t_start = time.time()
        train_rows, test_rows, _ = load_task_data(
            benchmark_dir, task_name, max_train=max_train, max_eval=max_eval, seed=seed
        )
        loaded_tests[task_name] = test_rows

        lr_a_scale_map: dict[str, float] | None = None
        if arm == "reverse_xbar_k1":
            assert xhat_generic is not None
            for name, mod in lora_map.items():
                mod.reset_lora(init_mode="reverse")
                mod.set_projector(xhat_generic.get(name))
        elif arm in ("ckey_plain", "ckey_frozen", "ckey_matched"):
            cur_sketches = collect_task_activations(
                model, lora_map, tokenizer, train_rows, max_len=max_len,
                sample_n=64, tokens_per_layer=512, device=device,
            )
            old_basis = V_map if t_idx > 0 else (xhat_generic or {})
            if arm == "ckey_matched":
                a0_map, lr_a_scale_map = build_contrastive_key_a0_map(
                    cur_sketches, old_basis, rank=next(iter(lora_map.values())).r,
                    device=device, seed=seed + t_idx * 17, return_m=True,
                )
            else:
                a0_map = build_contrastive_key_a0_map(
                    cur_sketches, old_basis, rank=next(iter(lora_map.values())).r,
                    device=device, seed=seed + t_idx * 17,
                )
            for name, mod in lora_map.items():
                mod.reset_lora(init_mode="custom_a", a_init=a0_map[name], freeze_a=(arm == "ckey_frozen"))
                mod.set_projector(None)
        else:
            for name, mod in lora_map.items():
                mod.reset_lora()
                mod.set_projector(V_map.get(name))

        params = [p for m in lora_map.values() for p in (m.A, m.B) if p.requires_grad]
        if lr_a_scale_map is not None:
            param_groups = []
            for name, m in lora_map.items():
                if m.A.requires_grad:
                    param_groups.append({"params": [m.A], "lr": lr / lr_a_scale_map[name]})
                if m.B.requires_grad:
                    param_groups.append({"params": [m.B], "lr": lr})
            opt = torch.optim.AdamW(param_groups, lr=lr, weight_decay=0.0)
        else:
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

        model.train()
        opt.zero_grad(set_to_none=True)
        n_train = len(train_rows)
        n_micro = math.ceil(n_train / micro_batch)
        for step_i in range(n_micro):
            chunk = train_rows[step_i * micro_batch : (step_i + 1) * micro_batch]
            input_ids, attn_mask, labels = tokenize_sft_batch(tokenizer, chunk, max_len, device)
            out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels, use_cache=False)
            (out.loss / grad_accum).backward()
            if (step_i + 1) % grad_accum == 0 or (step_i + 1) == n_micro:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

        # Compute rho AND store EFFECTIVE A / EFFECTIVE dA before merging!
        rhos: list[float] = []
        full_a_probe: dict[str, torch.Tensor] = {}
        da_probe: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, mod in lora_map.items():
                A_eff = mod.effective_A().detach().float().cpu()
                A0_gpu = mod.A0_cpu.to(device=mod.V.device)
                A0_eff = mod.project_matrix(A0_gpu).detach().float().cpu()
                dA_eff = A_eff - A0_eff
                a0_norm = float(mod.A0_cpu.norm().item())
                if a0_norm > 0:
                    rhos.append(float(dA_eff.norm().item()) / a0_norm)
                if arm == "full_a_proj_k16":
                    hist_full_a[name].append(A_eff)
                elif arm == "da_proj_k16":
                    hist_da[name].append(dA_eff)
                if name in probe_layers:
                    full_a_probe[name] = A_eff
                    da_probe[name] = dA_eff

        rho_per_task[task_name] = float(np.mean(rhos))
        if arm == "standard":
            std_full_a_probe.append(full_a_probe)
            std_da_probe.append(da_probe)

        merge_into_fp32_master(lora_map, master)
        for mod in lora_map.values():
            mod.B.data.zero_()
            mod.set_projector(None)

        imm, _ = evaluate_task(model, tokenizer, test_rows, max_len, eval_bs=64, device=device, save_rows=False)
        immediate_acc[task_name] = imm

        if arm == "proj_inputs_k16":
            sketches = collect_task_activations(
                model, lora_map, tokenizer, train_rows, max_len=max_len,
                sample_n=64, tokens_per_layer=512, device=device,
            )
            for name, sk in sketches.items():
                hist_acts[name].append(sk)
        elif arm in ("ckey_plain", "ckey_frozen", "ckey_matched"):
            for name, sk in cur_sketches.items():  # type: ignore[possibly-undefined]
                hist_acts[name].append(sk)

        if t_idx < len(tasks) - 1 and arm not in ("standard", "reverse_xbar_k1"):
            V_map = {}
            for name, mod in lora_map.items():
                if arm == "full_a_proj_k16":
                    V_map[name] = top_k_right_singular_vectors(torch.cat(hist_full_a[name], dim=0), k_proj)
                elif arm == "da_proj_k16":
                    V_map[name] = top_k_right_singular_vectors(torch.cat(hist_da[name], dim=0), k_proj)
                elif arm in ("proj_inputs_k16", "ckey_plain", "ckey_frozen", "ckey_matched"):
                    V_map[name] = top_k_right_singular_vectors(torch.cat(hist_acts[name], dim=0), k_proj)
                elif arm == "proj_random_k16":
                    d_in = mod.base.weight.shape[1]
                    g = torch.Generator().manual_seed(seed * 100003 + t_idx * 313 + (stable_id(name) & 0xFFFF))
                    R = torch.randn((d_in, k_proj), generator=g, dtype=torch.float32)
                    Q, _ = torch.linalg.qr(R, mode="reduced")
                    V_map[name] = Q

            if t_idx in (4, 9, 13):
                cov = compute_energy_coverage(V_map, heldout_sketches, tasks[: t_idx + 1], probe_layers)
                coverage_snapshots[f"after_t{t_idx + 1}"] = cov

        dt = time.time() - t_start
        print(
            f"  [{order_name} | {arm:15s} | t={t_idx+1:2d}/15 {task_name:8s}] "
            f"n={n_train:4d} | {dt:5.1f}s | Imm={imm*100:5.1f}% | rho={rho_per_task[task_name]:.3f}",
            flush=True,
        )

    # Final evaluation on all 15 tasks (saving all raw generations to .jsonl.gz!)
    final_acc: dict[str, float] = {}
    gen_dir.mkdir(parents=True, exist_ok=True)
    gen_path = gen_dir / f"{order_name}_{arm}_s{seed}.jsonl.gz"
    with gzip.open(gen_path, "wt", encoding="utf-8") as gf:
        for task_name in tasks:
            acc_t, rows_t = evaluate_task(
                model, tokenizer, loaded_tests[task_name], max_len, eval_bs=64, device=device, save_rows=True
            )
            final_acc[task_name] = acc_t
            for r in rows_t:
                r["task"] = task_name
                gf.write(json.dumps(r) + "\n")

    aa_all = float(np.mean([final_acc[t] for t in tasks]))
    aa_no_tiny = float(np.mean([final_acc[t] for t in tasks if t not in ("CB", "COPA")]))
    af = float(np.mean([immediate_acc[t] - final_acc[t] for t in tasks[:-1]]))
    elapsed = time.time() - t0

    overlap_diag = {}
    if arm == "standard":
        overlap_diag = {
            "full_A": compute_pairwise_overlap(std_full_a_probe, probe_layers),
            "exact_dA": compute_pairwise_overlap(std_da_probe, probe_layers),
        }

    print(
        f"==> [{order_name} | {arm:15s}] {elapsed/60:5.1f}m | AA={aa_all*100:5.2f}% "
        f"(no-CB/COPA={aa_no_tiny*100:5.2f}%) | AF={af*100:+5.2f}% | cov={coverage_snapshots}",
        flush=True,
    )
    if overlap_diag:
        print(f"    [A0-dilution diag] {json.dumps(overlap_diag)}", flush=True)

    del master, hist_full_a, hist_da, hist_acts, V_map
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "order": order_name,
        "arm": arm,
        "seed": seed,
        "tasks": tasks,
        "elapsed_sec": elapsed,
        "aa_all": aa_all,
        "aa_no_tiny": aa_no_tiny,
        "af": af,
        "immediate_acc": immediate_acc,
        "final_acc": final_acc,
        "rho_per_task": rho_per_task,
        "coverage_snapshots": coverage_snapshots,
        "overlap_diag": overlap_diag,
        "generations_file": str(gen_path.name),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--orders", nargs="+", default=["order4", "order5", "order6"])
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["standard", "full_a_proj_k16", "da_proj_k16", "proj_inputs_k16", "proj_random_k16"],
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--max-train", type=int, default=1000)
    ap.add_argument("--max-eval", type=int, default=500)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--k-proj", type=int, default=16)
    ap.add_argument("--xbar-json", type=Path, default=None, help="Optional JSON with gsm40 prompts for generic x_hat")
    args = ap.parse_args()
    torch.set_num_threads(4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Init] Loading {args.model} on {device} (BF16 base + FP32 LoRA, use_kernels=False)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map={"": device},
        use_kernels=False,
    )
    model.config.use_cache = False
    lora_map = attach_lora(model, r=args.r, alpha=args.alpha)
    init_weights = snapshot_base_weights_fp32(lora_map)
    all_names = sorted(lora_map.keys())
    probe_layers = [n for n in all_names if (".28." in n or ".32." in n) and ("down_proj" in n or "q_proj" in n)]
    if not probe_layers:
        probe_layers = all_names[-6:]
    print(f"[Init] Attached FP32 LoRA to {len(lora_map)} modules; probe_layers={len(probe_layers)}", flush=True)

    # Zero-shot base evaluation + shared held-out test activation sketches (for apples-to-apples coverage)
    base_acc: dict[str, float] = {}
    heldout_sketches: dict[str, dict[str, torch.Tensor]] = {}
    probe_map = {k: lora_map[k] for k in probe_layers}
    print("[Base] Evaluating zero-shot base model & collecting shared held-out probe sketches...", flush=True)
    for task_name in ALL_TASKS:
        _, test_rows, _ = load_task_data(
            args.benchmark_dir, task_name, max_train=args.max_train, max_eval=args.max_eval, seed=args.seed
        )
        acc_b, _ = evaluate_task(model, tokenizer, test_rows, args.max_len, eval_bs=64, device=device, save_rows=False)
        base_acc[task_name] = acc_b
        heldout_sketches[task_name] = collect_task_activations(
            model, probe_map, tokenizer, test_rows, max_len=args.max_len,
            sample_n=64, tokens_per_layer=512, device=device,
        )
    base_aa = float(np.mean(list(base_acc.values())))
    base_aa_no_tiny = float(np.mean([v for k, v in base_acc.items() if k not in ("CB", "COPA")]))
    print(f"[Base] Zero-shot AA={base_aa*100:.2f}% (no-CB/COPA={base_aa_no_tiny*100:.2f}%)", flush=True)

    results: dict[str, Any] = {
        "config": vars(args)
        | {
            "benchmark_dir": str(args.benchmark_dir),
            "output": str(args.output),
            "xbar_json": str(args.xbar_json) if args.xbar_json else None,
        },
        "base_zero_shot": {"aa_all": base_aa, "aa_no_tiny": base_aa_no_tiny, "per_task": base_acc},
        "runs": [],
    }
    done_keys: set[tuple[str, str]] = set()
    if args.output.exists():
        with open(args.output) as f:
            results = json.load(f)
        for r in results.get("runs", []):
            done_keys.add((r["order"], r["arm"]))
        print(f"[Resume] Loaded {len(done_keys)} completed runs from {args.output}", flush=True)

    xhat_generic: dict[str, torch.Tensor] | None = None
    if any(a in ("reverse_xbar_k1", "ckey_plain", "ckey_frozen", "ckey_matched") for a in args.arms):
        assert args.xbar_json is not None, "--xbar-json required for reverse_xbar_k1 / ckey_*"
        gsm_prompts = [it["question"] for it in json.loads(args.xbar_json.read_text())["gsm40"]]
        print(f"[Base] Computing generic x_hat from {len(gsm_prompts)} external GSM prompts...", flush=True)
        xhat_generic = compute_generic_xhat_15(model, lora_map, tokenizer, gsm_prompts, args.max_len, device)

    gen_dir = args.output.parent / "long_seq_15_generations"
    for order_idx, order_name in enumerate(args.orders):
        order_seed = args.seed + order_idx
        for arm in args.arms:
            if (order_name, arm) in done_keys:
                print(f"[Skip] Already completed: {order_name} | {arm}", flush=True)
                continue
            res = run_single(
                model=model,
                lora_map=lora_map,
                init_weights=init_weights,
                heldout_sketches=heldout_sketches,
                xhat_generic=xhat_generic,
                probe_layers=probe_layers,
                tokenizer=tokenizer,
                benchmark_dir=args.benchmark_dir,
                gen_dir=gen_dir,
                order_name=order_name,
                arm=arm,
                seed=order_seed,
                lr=args.lr,
                batch_size=args.batch_size,
                micro_batch=args.micro_batch,
                max_len=args.max_len,
                max_train=args.max_train,
                max_eval=args.max_eval,
                k_proj=args.k_proj,
                device=device,
            )
            results["runs"].append(res)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with open(args.output, "w") as f:
                json.dump(results, f, indent=2)

    print(f"\nALL DONE -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
