#!/usr/bin/env python3
"""Post 3 Initialization & x_bar Ablation on Qwen3-4B (20-fact varied, 5 seeds).

Directly paired against experiments/post3/qwen3_clean_results.json (same model,
facts, seeds [0..4], steps=48, lr=2e-4, r=16, alpha=32, GSM40 eval on seeds 0..1).

5 cleanly ablated arms:
  1. proj_xbar_k1     : Kaiming A0, B0=0, project out generic x_bar (k=1, zero old data)
  2. reverse_plain    : Reverse init (A0=0, B0 scale-matched), plain LoRA (zero old data)
  3. reverse_xbar_k1  : Reverse init + generic x_bar (k=1) (zero-old-data combo!)
  4. ckey_plain       : Contrastive Key A0 = Top-r((I - P_old) X_new), B0=0, plain LoRA
  5. ckey_frozen      : Contrastive Key A0 (frozen), B0=0, plain AdamW on B only
"""

import argparse
import gc
import json
import math
import random
import re
import time
from pathlib import Path
from statistics import fmean

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
NEGATION_PAT = re.compile(
    r"\b(not|isn't|is not|wasn't|was not|never|rather than|instead of|falsely|wrongly|mistakenly)\s+$"
)
ARMS = (
    "standard",
    "proj_inputs_k16",
    "proj_xbar_k1",
    "reverse_plain",
    "reverse_xbar_k1",
    "ckey_plain",
    "ckey_frozen",
    "ckey_matched",
    "ckey_matched_xbar",
    "kaiming_slow_a",
    "kaiming_frozen",
    "ckey_no_pold",
    "standard_s24",
)


class InitAblationLoRALinear(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, rank: int = 16, alpha: int = 32):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.a: torch.nn.Parameter | None = None
        self.b: torch.nn.Parameter | None = None
        self.proj_v: torch.Tensor | None = None

    def attach(
        self,
        seed: int,
        *,
        init_mode: str = "kaiming",
        a_init: torch.Tensor | None = None,
        freeze_a: bool = False,
        proj_v: torch.Tensor | None = None,
    ) -> list[torch.nn.Parameter]:
        dev = self.base.weight.device
        d_in = self.base.in_features
        d_out = self.base.out_features
        gen = torch.Generator(device=dev).manual_seed(seed)

        if init_mode == "kaiming":
            a = torch.empty(self.rank, d_in, dtype=torch.float32, device=dev)
            bound = 1.0 / math.sqrt(d_in)
            a.uniform_(-bound, bound, generator=gen)
            b = torch.zeros(d_out, self.rank, dtype=torch.float32, device=dev)
        elif init_mode == "reverse":
            # A0 = 0; scale B0 so Step-1 ||B0 dA1 x|| matches standard Kaiming ||dB1 A0 x||
            a = torch.zeros(self.rank, d_in, dtype=torch.float32, device=dev)
            b = torch.empty(d_out, self.rank, dtype=torch.float32, device=dev)
            bound_b = 1.0 / math.sqrt(d_in * d_out)
            b.uniform_(-bound_b, bound_b, generator=gen)
        elif init_mode == "custom_a":
            assert a_init is not None
            assert a_init.shape == (self.rank, d_in)
            a = a_init.to(device=dev, dtype=torch.float32).clone()
            b = torch.zeros(d_out, self.rank, dtype=torch.float32, device=dev)
        else:
            raise ValueError(f"Unknown init_mode: {init_mode}")

        self.a = torch.nn.Parameter(a, requires_grad=not freeze_a)
        self.b = torch.nn.Parameter(b, requires_grad=True)
        if proj_v is not None and proj_v.numel() > 0:
            v = proj_v.unsqueeze(1) if proj_v.ndim == 1 else proj_v
            self.proj_v = v.to(device=dev, dtype=torch.float32)
        else:
            self.proj_v = None
        return [p for p in (self.a, self.b) if p.requires_grad]

    def a_eff(self) -> torch.Tensor:
        assert self.a is not None
        if self.proj_v is None:
            return self.a
        return self.a - (self.a @ self.proj_v) @ self.proj_v.T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.a is None or self.b is None:
            return out
        delta_out = F.linear(F.linear(x.float(), self.a_eff()), self.b) * self.scaling
        return out + delta_out.to(out.dtype)

    @torch.no_grad()
    def merge_and_clear(self) -> None:
        if self.a is not None and self.b is not None:
            delta = (self.b @ self.a_eff()) * self.scaling
            w = self.base.weight.float() + delta
            self.base.weight.copy_(w.to(self.base.weight.dtype))
        self.a = None
        self.b = None
        self.proj_v = None


def wrap_model(model: torch.nn.Module, rank: int = 16, alpha: int = 32) -> dict[str, InitAblationLoRALinear]:
    model.requires_grad_(False)
    layers: dict[str, InitAblationLoRALinear] = {}
    for name, module in list(model.named_modules()):
        if isinstance(module, torch.nn.Linear) and any(name.endswith("." + s) for s in TARGET_SUFFIXES):
            parent_name, attr = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            wrapped = InitAblationLoRALinear(module, rank=rank, alpha=alpha)
            setattr(parent, attr, wrapped)
            layers[name] = wrapped
    return layers


def snapshot_weights(layers: dict[str, InitAblationLoRALinear]) -> dict[str, torch.Tensor]:
    return {k: layer.base.weight.detach().cpu().clone() for k, layer in layers.items()}


@torch.no_grad()
def restore_weights(layers: dict[str, InitAblationLoRALinear], snap: dict[str, torch.Tensor]) -> None:
    for k, layer in layers.items():
        layer.a = None
        layer.b = None
        layer.proj_v = None
        layer.base.weight.copy_(snap[k].to(layer.base.weight.device))


def format_prompt(tokenizer, user_text: str) -> str:
    msgs = [{"role": "user", "content": user_text}]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def strict_match(fact: dict, response: str) -> bool:
    low = response.lower()
    cands = [fact["answer"]["canonical"], fact["answer"]["short"], *fact["answer"]["aliases"]]
    for al in cands:
        if not al:
            continue
        pat = re.compile(r"(?<!\w)" + re.escape(al.lower()) + r"(?!\w)")
        for m in pat.finditer(low):
            prefix = low[max(0, m.start() - 25) : m.start()]
            if not NEGATION_PAT.search(prefix):
                return True
    return False


@torch.inference_mode()
def compute_generic_xhat(
    model, tokenizer, layers: dict[str, InitAblationLoRALinear], gsm_items: list[dict]
) -> dict[str, torch.Tensor]:
    """Compute generic unit x_hat from bundled GSM40 prompts, excluding pos 0."""
    device = next(model.parameters()).device
    keys = list(layers.keys())
    sums: dict[str, torch.Tensor | None] = dict.fromkeys(keys)
    cnt = 0
    handles = []

    def make_hook(k):
        def hook(_mod, inp, _out):
            nonlocal cnt
            x = inp[0].detach()
            if x.ndim == 3 and x.shape[1] > 1:
                x = x[:, 1:, :].reshape(-1, x.shape[-1])
            elif x.ndim == 2 and x.shape[0] > 1:
                x = x[1:, :]
            else:
                x = x.reshape(-1, x.shape[-1])
            s = x.float().sum(dim=0).cpu()
            sums[k] = s if sums[k] is None else (sums[k] + s)
            if k == keys[0]:
                cnt += x.shape[0]

        return hook

    try:
        for k in keys:
            handles.append(layers[k].base.register_forward_hook(make_hook(k)))
        for item in gsm_items:
            ids = tokenizer(
                format_prompt(tokenizer, item["question"]), return_tensors="pt", add_special_tokens=False
            ).input_ids.to(device)
            _ = model(ids)
    finally:
        for h in handles:
            h.remove()
    return {k: (sums[k] / cnt) / ((sums[k] / cnt).norm() + 1e-12) for k in keys}  # type: ignore[operator]


@torch.inference_mode()
def capture_fact_activations(
    model,
    tokenizer,
    layers: dict[str, InitAblationLoRALinear],
    rows: list[dict],
) -> dict[str, torch.Tensor]:
    """Capture prompt+completion token activations on 8 evenly spaced rows of the current merged model."""
    device = next(model.parameters()).device
    keys = list(layers.keys())
    captured: dict[str, list[torch.Tensor]] = {k: [] for k in keys}
    handles = []

    def make_hook(k):
        def hook(_mod, inp, _out):
            x = inp[0].detach()
            if x.ndim == 3 and x.shape[1] > 1:
                x = x[:, 1:, :].reshape(-1, x.shape[-1])
            elif x.ndim == 2 and x.shape[0] > 1:
                x = x[1:, :]
            else:
                x = x.reshape(-1, x.shape[-1])
            captured[k].append(x.cpu().float())

        return hook

    try:
        for k in keys:
            handles.append(layers[k].base.register_forward_hook(make_hook(k)))
        step = max(1, len(rows) // 8)
        for row in rows[::step][:8]:
            full_text = format_prompt(tokenizer, row["prompt"]) + row["completion"]
            ids = tokenizer(full_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            _ = model(ids)
    finally:
        for h in handles:
            h.remove()
    return {k: torch.cat(captured[k], dim=0) for k in keys}


def sketch_from_activations(acts: dict[str, torch.Tensor], max_k: int, device) -> dict[str, torch.Tensor]:
    sketch = {}
    for k, x_cpu in acts.items():
        X = x_cpu.to(device)
        k_eff = min(max_k, min(X.shape))
        q = min(k_eff + 8, min(X.shape))
        _, S, V = torch.svd_lowrank(X, q=q, niter=4)
        sketch[k] = (S[:k_eff].unsqueeze(1) * V[:, :k_eff].T).cpu().clone()
        del X, S, V
    return sketch


def build_cumulative_basis(
    sketches: list[dict[str, torch.Tensor]],
    keys: list[str],
    k_dirs: int,
    device,
) -> dict[str, torch.Tensor]:
    if not sketches:
        return {}
    basis = {}
    for k in keys:
        stacked = torch.cat([s[k] for s in sketches], dim=0).to(device)
        k_eff = min(k_dirs, min(stacked.shape))
        q = min(k_eff + 8, min(stacked.shape))
        _, _, V = torch.svd_lowrank(stacked, q=q, niter=4)
        basis[k] = torch.linalg.qr(V[:, :k_eff], mode="reduced").Q.cpu().clone()
        del stacked, V
    return basis


def build_contrastive_key_a0(
    acts_new: dict[str, torch.Tensor],
    old_basis: dict[str, torch.Tensor],
    rank: int,
    device,
    seed_base: int,
    return_m: bool = False,
) -> dict[str, torch.Tensor] | tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Build A0 = Top-r right singular vectors of (I - P_old) X_new, RMS-matched to Kaiming on X_new.

    When return_m=True, also returns per-layer alignment ratio M_k = ||A_kaiming_norm X||_RMS / ||A_kaiming X||_RMS
    so AdamW can set lr_A = lr / M_k (exact zero-knob Post-1 drift parity with Kaiming).
    """
    a0_map: dict[str, torch.Tensor] = {}
    m_map: dict[str, float] = {}
    for idx, (k, x_cpu) in enumerate(acts_new.items()):
        X = x_cpu.to(device)  # (N, d_in)
        d_in = X.shape[1]
        V_old = None
        if k in old_basis and old_basis[k].numel() > 0:
            V_old = old_basis[k].to(device)
            if V_old.ndim == 1:
                V_old = V_old.unsqueeze(1)
            X_perp = X - (X @ V_old) @ V_old.T
        else:
            X_perp = X

        k_eff = min(rank, min(X_perp.shape))
        q = min(k_eff + 8, min(X_perp.shape))
        _, S, V = torch.svd_lowrank(X_perp, q=q, niter=4)
        valid = S[:k_eff] > 1e-5
        if valid.any():
            v_cols = V[:, :k_eff][:, valid]
            if V_old is not None:
                v_cols = v_cols - V_old @ (V_old.T @ v_cols)
            q_cols = torch.linalg.qr(v_cols, mode="reduced").Q  # (d_in, m)
        else:
            q_cols = torch.empty(d_in, 0, device=device, dtype=torch.float32)

        # Pad with random orthogonal null-space rows if rank > available valid directions
        if q_cols.shape[1] < rank:
            need = rank - q_cols.shape[1]
            gen = torch.Generator(device=device).manual_seed(seed_base + idx)
            extra = torch.randn(d_in, need, generator=gen, device=device, dtype=torch.float32)
            if V_old is not None:
                extra = extra - V_old @ (V_old.T @ extra)
            if q_cols.shape[1] > 0:
                extra = extra - q_cols @ (q_cols.T @ extra)
            extra = torch.linalg.qr(extra, mode="reduced").Q
            q_cols = torch.cat([q_cols, extra[:, :need]], dim=1)

        a_raw = q_cols[:, :rank].T  # (rank, d_in)

        # Exact Step-1 RMS scale matching to Kaiming A0 on X_new:
        # E[||A_kaiming x||^2] = (rank / (3 * d_in)) * ||x||^2
        target_rms = math.sqrt((rank / (3.0 * d_in)) * float((X * X).sum(dim=1).mean().item()))
        proj_out = X @ a_raw.T  # (N, rank)
        raw_rms = math.sqrt(float((proj_out * proj_out).sum(dim=1).mean().item()) + 1e-12)
        scale = target_rms / max(raw_rms, 1e-8)
        # Alignment amplification M_k relative to Kaiming-norm A (row norm 1/sqrt(3)):
        m_k = max((raw_rms / math.sqrt(3.0)) / max(target_rms, 1e-8), 1.0)
        a0_map[k] = (a_raw * scale).cpu().clone()
        m_map[k] = float(m_k)
        del X, X_perp, S, V, q_cols, a_raw, proj_out
    if return_m:
        return a0_map, m_map
    return a0_map


@torch.inference_mode()
def score_facts_batched(model, tokenizer, facts: list[dict], batch_size: int = 25) -> dict:
    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    # Sanity-check: chat template + add_special_tokens=False must never double-prepend BOS
    _probe_ids = tokenizer(format_prompt(tokenizer, "hi"), add_special_tokens=False).input_ids
    if tokenizer.bos_token_id is not None:
        assert _probe_ids.count(tokenizer.bos_token_id) <= 1, f"Double BOS detected: {_probe_ids[:4]}"

    items = []
    for fact in facts:
        for q_idx, q in enumerate(fact["heldout_questions"]):
            items.append((fact, q_idx, q, format_prompt(tokenizer, q["question"])))

    responses = []
    for start in range(0, len(items), batch_size):
        batch_prompts = [it[3] for it in items[start : start + batch_size]]
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        out = model.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        responses.extend(tokenizer.batch_decode(out[:, enc.input_ids.shape[1] :], skip_special_tokens=True))

    results = []
    for (fact, q_idx, q, prompt_str), resp in zip(items, responses, strict=False):
        frame = (
            f"The {fact['entity']}'s "
            f"{fact['heldout_questions'][0]['question'].split(' of ')[0].replace('What is the ', '')} is "
        )
        p_ids = tokenizer.encode(prompt_str + frame, add_special_tokens=False)
        cands = [fact["answer"]["canonical"], *fact["distractors"]]
        cand_lp = []
        for c in cands:
            a_ids = tokenizer.encode(c, add_special_tokens=False)
            full_ids = torch.tensor([p_ids + a_ids], device=device)
            logits = model(full_ids).logits[0, len(p_ids) - 1 : len(p_ids) + len(a_ids) - 1, :]
            lp = F.log_softmax(logits.float(), dim=-1)[
                torch.arange(len(a_ids), device=device), torch.tensor(a_ids, device=device)
            ]
            cand_lp.append(float(lp.mean().item()))
        margin = cand_lp[0] - max(cand_lp[1:])
        hit = strict_match(fact, resp)
        results.append(
            {
                "fact_id": fact["id"],
                "q_idx": q_idx,
                "q_type": q["type"],
                "hit": hit,
                "mean_tok_logp": cand_lp[0],
                "margin_vs_distractor": margin,
                "response": resp.strip(),
            }
        )

    return {
        "acc": fmean(1.0 if r["hit"] else 0.0 for r in results),
        "mean_tok_logp": fmean(r["mean_tok_logp"] for r in results),
        "mean_margin": fmean(r["margin_vs_distractor"] for r in results),
        "rows": results,
    }


@torch.inference_mode()
def eval_gsm40(model, tokenizer, gsm_items: list[dict], batch_size: int = 20) -> float:
    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    prompts = [
        format_prompt(tokenizer, f"{it['question']}\nSolve step by step and end with 'Answer: <number>'.")
        for it in gsm_items
    ]
    hits = []
    for start in range(0, len(prompts), batch_size):
        enc = tokenizer(
            prompts[start : start + batch_size], return_tensors="pt", padding=True, add_special_tokens=False
        ).to(device)
        out = model.generate(**enc, max_new_tokens=192, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(out[:, enc.input_ids.shape[1] :], skip_special_tokens=True)
        for it, txt in zip(gsm_items[start : start + batch_size], texts, strict=False):
            nums = re.findall(r"-?\d+", txt.replace(",", ""))
            pred = nums[-1] if nums else ""
            hits.append(1.0 if pred == it["gold"] else 0.0)
    return fmean(hits)


def train_one_fact(
    model,
    tokenizer,
    layers: dict[str, InitAblationLoRALinear],
    rows: list[dict],
    *,
    seed_base: int,
    data_seed: int,
    init_mode: str,
    a_init_map: dict[str, torch.Tensor] | None,
    freeze_a: bool,
    proj_map: dict[str, torch.Tensor] | None,
    lr_a_scale_map: dict[str, float] | None = None,
    steps: int = 48,
    lr: float = 2e-4,
) -> float:
    device = next(model.parameters()).device
    params = []
    param_groups = []
    for idx, (k, layer) in enumerate(layers.items()):
        v = None if proj_map is None else proj_map.get(k)
        a_init = None if a_init_map is None else a_init_map.get(k)
        attached = layer.attach(
            seed=seed_base + idx,
            init_mode=init_mode,
            a_init=a_init,
            freeze_a=freeze_a,
            proj_v=v,
        )
        params.extend(attached)
        if lr_a_scale_map is not None:
            if layer.a is not None and layer.a.requires_grad:
                param_groups.append({"params": [layer.a], "lr": lr / lr_a_scale_map[k]})
            if layer.b is not None and layer.b.requires_grad:
                param_groups.append({"params": [layer.b], "lr": lr})

    optimizer = torch.optim.AdamW(
        param_groups if lr_a_scale_map is not None else params,
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )

    encoded = []
    for row in rows:
        p_str = format_prompt(tokenizer, row["prompt"])
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        c_ids = [*tokenizer.encode(row["completion"], add_special_tokens=False), tokenizer.eos_token_id]
        input_ids = torch.tensor([p_ids + c_ids], device=device)
        labels = torch.tensor([[-100] * len(p_ids) + c_ids], device=device)
        encoded.append((input_ids, labels))

    rng = random.Random(data_seed)
    order = []
    while len(order) < steps:
        idxs = list(range(len(encoded)))
        rng.shuffle(idxs)
        order.extend(idxs)
    order = order[:steps]

    model.train()
    last_loss = 0.0
    for idx in order:
        input_ids, labels = encoded[idx]
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=input_ids, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        last_loss = float(loss.detach().item())

    model.eval()
    for layer in layers.values():
        layer.merge_and_clear()
    del optimizer, params
    return last_loss


def run_arm_seed(
    arm: str,
    seed: int,
    model,
    tokenizer,
    layers: dict[str, InitAblationLoRALinear],
    pristine: dict[str, torch.Tensor],
    facts: list[dict],
    xhat_generic: dict[str, torch.Tensor],
    gsm_items: list[dict],
    steps: int = 48,
    lr: float = 2e-4,
    eval_gsm: bool = False,
) -> dict:
    t0 = time.time()
    device = next(model.parameters()).device
    keys = list(layers.keys())
    restore_weights(layers, pristine)

    ordered = list(facts)
    if seed > 0:
        random.Random(1000 + seed).shuffle(ordered)

    prev_sketches: list[dict[str, torch.Tensor]] = []
    imm_accs, imm_margins = [], []

    for stage, fact in enumerate(ordered, 1):
        train_rows = fact["train_varied"]
        seed_base = (seed + 1) * 1_000_000 + stage * 10_000
        data_seed = (seed + 1) * 2_000_000 + stage * 10_000

        a_init_map = None
        proj_map = None
        lr_a_scale_map = None
        freeze_a = False
        eff_steps = steps

        if arm == "standard":
            init_mode = "kaiming"
        elif arm == "proj_inputs_k16":
            init_mode = "kaiming"
            if prev_sketches:
                proj_map = build_cumulative_basis(prev_sketches, keys, 16, device)
            acts_new = capture_fact_activations(model, tokenizer, layers, train_rows)
            cur_sketch = sketch_from_activations(acts_new, max_k=16, device=device)
            del acts_new
        elif arm == "proj_xbar_k1":
            init_mode = "kaiming"
            proj_map = {k: xhat_generic[k].unsqueeze(1) for k in keys}
        elif arm == "reverse_plain":
            init_mode = "reverse"
        elif arm == "reverse_xbar_k1":
            init_mode = "reverse"
            proj_map = {k: xhat_generic[k].unsqueeze(1) for k in keys}
        elif arm == "kaiming_frozen":
            init_mode = "kaiming"
            freeze_a = True
        elif arm == "standard_s24":
            init_mode = "kaiming"
            eff_steps = 24
        elif arm == "kaiming_slow_a":
            init_mode = "kaiming"
            acts_new = capture_fact_activations(model, tokenizer, layers, train_rows)
            if prev_sketches:
                old_basis = build_cumulative_basis(prev_sketches, keys, 16, device)
            else:
                old_basis = {k: xhat_generic[k].unsqueeze(1) for k in keys}
            _, lr_a_scale_map = build_contrastive_key_a0(
                acts_new, old_basis, rank=16, device=device, seed_base=seed_base, return_m=True
            )
            cur_sketch = sketch_from_activations(acts_new, max_k=16, device=device)
            del acts_new, old_basis
        elif arm == "ckey_no_pold":
            init_mode = "custom_a"
            acts_new = capture_fact_activations(model, tokenizer, layers, train_rows)
            a_init_map, lr_a_scale_map = build_contrastive_key_a0(
                acts_new, {}, rank=16, device=device, seed_base=seed_base, return_m=True
            )
            del acts_new
        elif arm in ("ckey_plain", "ckey_frozen", "ckey_matched", "ckey_matched_xbar"):
            init_mode = "custom_a"
            freeze_a = arm == "ckey_frozen"
            acts_new = capture_fact_activations(model, tokenizer, layers, train_rows)
            if prev_sketches:
                old_basis = build_cumulative_basis(prev_sketches, keys, 16, device)
            else:
                old_basis = {k: xhat_generic[k].unsqueeze(1) for k in keys}
            if arm in ("ckey_matched", "ckey_matched_xbar"):
                a_init_map, lr_a_scale_map = build_contrastive_key_a0(
                    acts_new, old_basis, rank=16, device=device, seed_base=seed_base, return_m=True
                )
            else:
                a_init_map = build_contrastive_key_a0(acts_new, old_basis, rank=16, device=device, seed_base=seed_base)
            if arm == "ckey_matched_xbar":
                proj_map = {k: xhat_generic[k].unsqueeze(1) for k in keys}
            cur_sketch = sketch_from_activations(acts_new, max_k=16, device=device)
            del acts_new, old_basis
        else:
            raise ValueError(arm)

        _ = train_one_fact(
            model,
            tokenizer,
            layers,
            train_rows,
            seed_base=seed_base,
            data_seed=data_seed,
            init_mode=init_mode,
            a_init_map=a_init_map,
            freeze_a=freeze_a,
            proj_map=proj_map,
            lr_a_scale_map=lr_a_scale_map,
            steps=eff_steps,
            lr=lr,
        )

        if arm in ("proj_inputs_k16", "ckey_plain", "ckey_frozen", "ckey_matched", "ckey_matched_xbar", "kaiming_slow_a"):
            prev_sketches.append(cur_sketch)  # type: ignore[possibly-undefined]

        imm = score_facts_batched(model, tokenizer, [fact], batch_size=5)
        imm_accs.append(imm["acc"])
        imm_margins.append(imm["mean_margin"])

    final_eval = score_facts_batched(model, tokenizer, ordered, batch_size=25)
    earlier_rows = [r for r in final_eval["rows"] if r["fact_id"] != ordered[-1]["id"]]
    last_rows = [r for r in final_eval["rows"] if r["fact_id"] == ordered[-1]["id"]]
    gsm_acc = eval_gsm40(model, tokenizer, gsm_items) if eval_gsm else float("nan")

    res = {
        "arm": arm,
        "seed": seed,
        "regime": "varied",
        "elapsed_sec": time.time() - t0,
        "immediate_acc": fmean(imm_accs),
        "immediate_margin": fmean(imm_margins),
        "final_all20_acc": final_eval["acc"],
        "final_all20_margin": final_eval["mean_margin"],
        "final_earlier19_acc": fmean(1.0 if r["hit"] else 0.0 for r in earlier_rows),
        "final_earlier19_margin": fmean(r["margin_vs_distractor"] for r in earlier_rows),
        "final_earlier19_tok_logp": fmean(r["mean_tok_logp"] for r in earlier_rows),
        "final_last_acc": fmean(1.0 if r["hit"] else 0.0 for r in last_rows),
        "gsm40_acc": gsm_acc,
        "final_rows": final_eval["rows"],
    }
    print(
        f"[varied   | {arm:16s} | s={seed}] {res['elapsed_sec']:5.1f}s | "
        f"Imm={res['immediate_acc']*100:5.1f}% | Ear19={res['final_earlier19_acc']*100:5.1f}% "
        f"(margin={res['final_earlier19_margin']:+5.2f}) | "
        f"GSM40={res['gsm40_acc']*100 if not math.isnan(res['gsm40_acc']) else -1:5.1f}%",
        flush=True,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--arms", type=str, nargs="+", default=list(ARMS))
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    blob = json.loads(args.facts.read_text())
    facts, gsm_items = blob["facts"], blob["gsm40"]

    print(f"[Init] Loading {args.model} in BF16 (use_kernels=False)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    # Sanity-check: chat template + add_special_tokens=False must never double-prepend BOS
    _probe_ids = tokenizer(format_prompt(tokenizer, "hi"), add_special_tokens=False).input_ids
    if tokenizer.bos_token_id is not None:
        assert _probe_ids.count(tokenizer.bos_token_id) <= 1, f"Double BOS detected: {_probe_ids[:4]}"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    model.eval()
    layers = wrap_model(model, rank=16, alpha=32)
    pristine = snapshot_weights(layers)

    out = (
        json.loads(args.output.read_text())
        if args.output.exists()
        else {"model": args.model, "steps": args.steps, "lr": args.lr, "runs": []}
    )
    if "base" not in out:
        base_facts = score_facts_batched(model, tokenizer, facts, batch_size=25)
        base_gsm = eval_gsm40(model, tokenizer, gsm_items)
        out["base"] = {
            "facts_acc": base_facts["acc"],
            "facts_margin": base_facts["mean_margin"],
            "gsm40_acc": base_gsm,
        }
        print(
            f"[Base] Facts acc={base_facts['acc']*100:.1f}% (margin={base_facts['mean_margin']:+.2f}) | "
            f"GSM40={base_gsm*100:.1f}%",
            flush=True,
        )
        args.output.write_text(json.dumps(out, indent=2) + "\n")

    xhat_generic = compute_generic_xhat(model, tokenizer, layers, gsm_items)
    done = {(r["arm"], r["seed"]) for r in out["runs"]}

    for seed in args.seeds:
        for arm in args.arms:
            if (arm, seed) in done:
                continue
            res = run_arm_seed(
                arm,
                seed,
                model,
                tokenizer,
                layers,
                pristine,
                facts,
                xhat_generic,
                gsm_items,
                steps=args.steps,
                lr=args.lr,
                eval_gsm=True if len(args.seeds) <= 3 else (seed in (0, 1)),
            )
            out["runs"].append(res)
            args.output.write_text(json.dumps(out, indent=2) + "\n")

    print(f"\nALL DONE -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
