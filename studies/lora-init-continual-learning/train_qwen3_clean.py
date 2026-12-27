#!/usr/bin/env python3
"""Post 3 Clean Multi-Seed Qwen3-4B Benchmark (fixes every Round 3 audit issue).

Key upgrades over v1:
  1. Uses leak-free qwen3_facts_v2.json (0% base acc, zero answer-in-stem, zero train/eval overlap).
  2. Strict word-boundary + negation-aware matcher AND saves every single generated response row.
  3. Adds the crucial `full_a_proj_k16` control (same hard projector, all 7 modules, V from FULL A vs exact dA).
  4. Fair `proj_inputs_k16` (prompt + answer tokens, computed on the CURRENT merged model before each write).
  5. Generic-text x_bar (from bundled GSM40 prompts, zero future-fact leakage).
  6. Bundled GSM40 general-IQ evaluation at Base and Write 20 (zero external download dependency).
  7. Unique per-(seed, stage, layer) init seeds (zero seed collisions).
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
NEGATION_PAT = re.compile(r"\b(not|isn't|is not|wasn't|was not|never|rather than|instead of|falsely|wrongly|mistakenly)\s+$")


class ProjectedLoRALinear(torch.nn.Module):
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

    def attach(self, seed: int, proj_v: torch.Tensor | None = None) -> list[torch.nn.Parameter]:
        dev = self.base.weight.device
        gen = torch.Generator(device=dev).manual_seed(seed)
        a = torch.empty(self.rank, self.base.in_features, dtype=torch.float32, device=dev)
        bound = 1.0 / math.sqrt(self.base.in_features)
        a.uniform_(-bound, bound, generator=gen)
        b = torch.zeros(self.base.out_features, self.rank, dtype=torch.float32, device=dev)
        self.a = torch.nn.Parameter(a)
        self.b = torch.nn.Parameter(b)
        if proj_v is not None and proj_v.numel() > 0:
            v = proj_v.unsqueeze(1) if proj_v.ndim == 1 else proj_v
            self.proj_v = v.to(device=dev, dtype=torch.float32)
        else:
            self.proj_v = None
        return [self.a, self.b]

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


def wrap_model(model: torch.nn.Module, rank: int = 16, alpha: int = 32) -> dict[str, ProjectedLoRALinear]:
    model.requires_grad_(False)
    layers: dict[str, ProjectedLoRALinear] = {}
    for name, module in list(model.named_modules()):
        if isinstance(module, torch.nn.Linear) and any(name.endswith("." + s) for s in TARGET_SUFFIXES):
            parent_name, attr = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            wrapped = ProjectedLoRALinear(module, rank=rank, alpha=alpha)
            setattr(parent, attr, wrapped)
            layers[name] = wrapped
    return layers


def snapshot_weights(layers: dict[str, ProjectedLoRALinear]) -> dict[str, torch.Tensor]:
    return {k: l.base.weight.detach().cpu().clone() for k, l in layers.items()}


@torch.no_grad()
def restore_weights(layers: dict[str, ProjectedLoRALinear], snap: dict[str, torch.Tensor]) -> None:
    for k, l in layers.items():
        l.a = None
        l.b = None
        l.proj_v = None
        l.base.weight.copy_(snap[k].to(l.base.weight.device))


def format_prompt(tokenizer, user_text: str) -> str:
    msgs = [{"role": "user", "content": user_text}]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def strict_match(fact: dict, response: str) -> bool:
    """Word-boundary, negation-aware match against canonical answer & aliases."""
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
def compute_generic_xhat(model, tokenizer, layers: dict[str, ProjectedLoRALinear], gsm_items: list[dict]) -> dict[str, torch.Tensor]:
    """Compute generic x_hat from non-fact prompts (bundled GSM40), excluding pos 0 (zero future-fact leakage)."""
    device = next(model.parameters()).device
    keys = list(layers.keys())
    sums = {k: None for k in keys}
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

    for k in keys:
        handles.append(layers[k].base.register_forward_hook(make_hook(k)))
    for item in gsm_items:
        ids = tokenizer(format_prompt(tokenizer, item["question"]), return_tensors="pt").input_ids.to(device)
        _ = model(ids)
    for h in handles:
        h.remove()
    return {k: (sums[k] / cnt) / ((sums[k] / cnt).norm() + 1e-12) for k in keys}


@torch.inference_mode()
def sketch_fact_inputs_current_model(
    model,
    tokenizer,
    layers: dict[str, ProjectedLoRALinear],
    rows: list[dict],
    max_k: int = 16,
) -> dict[str, torch.Tensor]:
    """Sketch prompt + answer token activations on the CURRENT merged model (fair SPACE-LoRA input sketch)."""
    device = next(model.parameters()).device
    keys = list(layers.keys())
    captured = {k: [] for k in keys}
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

    for k in keys:
        handles.append(layers[k].base.register_forward_hook(make_hook(k)))
    # Use 8 evenly spaced examples (prompt + completion) so sketching stays fast (~1.5s/fact)
    step = max(1, len(rows) // 8)
    for row in rows[::step][:8]:
        full_text = format_prompt(tokenizer, row["prompt"]) + row["completion"]
        ids = tokenizer(full_text, return_tensors="pt").input_ids.to(device)
        _ = model(ids)
    for h in handles:
        h.remove()

    sketch = {}
    for k in keys:
        X = torch.cat(captured[k], dim=0).to(device)
        gram = X @ X.T
        evals, evecs = torch.linalg.eigh(gram)
        k_eff = min(max_k, evecs.shape[1])
        top_u = evecs[:, -k_eff:].flip(1)
        sketch[k] = (top_u.T @ X).cpu().clone()
        del X, gram, evals, evecs, top_u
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
        gram = stacked @ stacked.T
        evals, evecs = torch.linalg.eigh(gram)
        k_eff = min(k_dirs, evecs.shape[1])
        top_evals = evals[-k_eff:].flip(0).clamp_min(1e-12)
        top_u = evecs[:, -k_eff:].flip(1)
        v_raw = (stacked.T @ top_u) / top_evals.sqrt().unsqueeze(0)
        basis[k] = torch.linalg.qr(v_raw, mode="reduced").Q.cpu().clone()
        del stacked, gram, evals, evecs, top_evals, top_u, v_raw
    return basis


@torch.inference_mode()
def score_facts_batched(model, tokenizer, facts: list[dict], batch_size: int = 25) -> dict:
    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    items = []
    for fact in facts:
        for q_idx, q in enumerate(fact["heldout_questions"]):
            items.append((fact, q_idx, q, format_prompt(tokenizer, q["question"])))

    responses = []
    for start in range(0, len(items), batch_size):
        batch_prompts = [it[3] for it in items[start : start + batch_size]]
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(device)
        out = model.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        responses.extend(tokenizer.batch_decode(out[:, enc.input_ids.shape[1] :], skip_special_tokens=True))

    # Score mean per-token log-prob of canonical answer inside a natural sentence frame + margin vs best distractor
    results = []
    for (fact, q_idx, q, prompt_str), resp in zip(items, responses):
        frame = f"The {fact['entity']}'s {fact['heldout_questions'][0]['question'].split(' of ')[0].replace('What is the ', '')} is "
        p_ids = tokenizer.encode(prompt_str + frame, add_special_tokens=False)
        cands = [fact["answer"]["canonical"], *fact["distractors"]]
        cand_lp = []
        for c in cands:
            a_ids = tokenizer.encode(c, add_special_tokens=False)
            full_ids = torch.tensor([p_ids + a_ids], device=device)
            logits = model(full_ids).logits[0, len(p_ids) - 1 : len(p_ids) + len(a_ids) - 1, :]
            lp = F.log_softmax(logits.float(), dim=-1)[torch.arange(len(a_ids), device=device), torch.tensor(a_ids, device=device)]
            cand_lp.append(float(lp.mean().item()))
        margin = cand_lp[0] - max(cand_lp[1:])
        hit = strict_match(fact, resp)
        results.append(
            dict(
                fact_id=fact["id"],
                q_idx=q_idx,
                q_type=q["type"],
                hit=hit,
                mean_tok_logp=cand_lp[0],
                margin_vs_distractor=margin,
                response=resp.strip(),
            )
        )

    return dict(
        acc=fmean(1.0 if r["hit"] else 0.0 for r in results),
        mean_tok_logp=fmean(r["mean_tok_logp"] for r in results),
        mean_margin=fmean(r["margin_vs_distractor"] for r in results),
        rows=results,
    )


@torch.inference_mode()
def eval_gsm40(model, tokenizer, gsm_items: list[dict], batch_size: int = 20) -> float:
    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    prompts = [format_prompt(tokenizer, f"{it['question']}\nSolve step by step and end with 'Answer: <number>'.") for it in gsm_items]
    hits = []
    for start in range(0, len(prompts), batch_size):
        enc = tokenizer(prompts[start : start + batch_size], return_tensors="pt", padding=True).to(device)
        out = model.generate(**enc, max_new_tokens=192, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(out[:, enc.input_ids.shape[1] :], skip_special_tokens=True)
        for it, txt in zip(gsm_items[start : start + batch_size], texts):
            nums = re.findall(r"-?\d+", txt.replace(",", ""))
            pred = nums[-1] if nums else ""
            hits.append(1.0 if pred == it["gold"] else 0.0)
    return fmean(hits)


def train_one_fact(
    model,
    tokenizer,
    layers: dict[str, ProjectedLoRALinear],
    rows: list[dict],
    *,
    seed_base: int,
    data_seed: int,
    proj_map: dict[str, torch.Tensor] | None,
    steps: int = 48,
    lr: float = 2e-4,
) -> tuple[float, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    device = next(model.parameters()).device
    params = []
    for idx, (k, layer) in enumerate(layers.items()):
        v = None if proj_map is None else proj_map.get(k)
        params.extend(layer.attach(seed=seed_base + idx, proj_v=v))

    a0_eff = {k: layer.a_eff().detach().cpu().clone() for k, layer in layers.items()}
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

    encoded = []
    for row in rows:
        p_str = format_prompt(tokenizer, row["prompt"])
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        c_ids = tokenizer.encode(row["completion"], add_special_tokens=False) + [tokenizer.eos_token_id]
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
    a_full_eff = {k: layer.a_eff().detach().cpu().clone() for k, layer in layers.items()}
    da_eff = {k: (a_full_eff[k] - a0_eff[k]).clone() for k in layers}
    for layer in layers.values():
        layer.merge_and_clear()
    del optimizer, params, a0_eff
    return last_loss, a_full_eff, da_eff


def run_arm_seed(
    arm: str,
    seed: int,
    regime: str,
    model,
    tokenizer,
    layers: dict[str, ProjectedLoRALinear],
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
        if arm == "standard":
            proj_map = None
        elif arm == "proj_xbar_k1":
            proj_map = {k: xhat_generic[k].unsqueeze(1) for k in keys}
        elif arm in ("da_olora_k16", "full_a_proj_k16", "proj_inputs_k16"):
            proj_map = build_cumulative_basis(prev_sketches, keys, 16, device)
        elif arm == "proj_random_k16":
            gen = torch.Generator().manual_seed(5_000_000 + seed * 10_000 + stage)
            proj_map = {k: torch.linalg.qr(torch.randn(layers[k].base.in_features, 16, generator=gen), mode="reduced").Q for k in keys}
        else:
            raise ValueError(arm)

        train_rows = fact["train_varied"] if regime == "varied" else fact["train_repeated"]
        if arm == "proj_inputs_k16":
            # Sketch current fact's prompt+answer activations on current merged model BEFORE merging it
            cur_input_sketch = sketch_fact_inputs_current_model(model, tokenizer, layers, train_rows, max_k=16)
        else:
            cur_input_sketch = None

        loss, a_full_eff, da_eff = train_one_fact(
            model,
            tokenizer,
            layers,
            train_rows,
            seed_base=(seed + 1) * 1_000_000 + stage * 10_000,
            data_seed=(seed + 1) * 2_000_000 + stage * 10_000,
            proj_map=proj_map,
            steps=steps,
            lr=lr,
        )

        if arm == "da_olora_k16":
            prev_sketches.append(da_eff)
        elif arm == "full_a_proj_k16":
            prev_sketches.append(a_full_eff)
        elif arm == "proj_inputs_k16":
            assert cur_input_sketch is not None
            prev_sketches.append(cur_input_sketch)

        imm = score_facts_batched(model, tokenizer, [fact], batch_size=5)
        imm_accs.append(imm["acc"])
        imm_margins.append(imm["mean_margin"])

    final_eval = score_facts_batched(model, tokenizer, ordered, batch_size=25)
    earlier_rows = [r for r in final_eval["rows"] if r["fact_id"] != ordered[-1]["id"]]
    last_rows = [r for r in final_eval["rows"] if r["fact_id"] == ordered[-1]["id"]]
    gsm_acc = eval_gsm40(model, tokenizer, gsm_items) if eval_gsm else float("nan")

    res = dict(
        arm=arm,
        seed=seed,
        regime=regime,
        elapsed_sec=time.time() - t0,
        immediate_acc=fmean(imm_accs),
        immediate_margin=fmean(imm_margins),
        final_all20_acc=final_eval["acc"],
        final_all20_margin=final_eval["mean_margin"],
        final_earlier19_acc=fmean(1.0 if r["hit"] else 0.0 for r in earlier_rows),
        final_earlier19_margin=fmean(r["margin_vs_distractor"] for r in earlier_rows),
        final_earlier19_tok_logp=fmean(r["mean_tok_logp"] for r in earlier_rows),
        final_last_acc=fmean(1.0 if r["hit"] else 0.0 for r in last_rows),
        gsm40_acc=gsm_acc,
        final_rows=final_eval["rows"],
    )
    print(
        f"[{regime:8s} | {arm:15s} | s={seed}] {res['elapsed_sec']:5.1f}s | "
        f"Imm={res['immediate_acc']*100:5.1f}% | Ear19={res['final_earlier19_acc']*100:5.1f}% "
        f"(margin={res['final_earlier19_margin']:+5.2f}) | "
        f"GSM40={res['gsm40_acc']*100 if not math.isnan(res['gsm40_acc']) else -1:5.1f}%",
        flush=True,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--varied-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--repeated-seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    blob = json.loads(args.facts.read_text())
    facts, gsm_items = blob["facts"], blob["gsm40"]

    print(f"[Init] Loading {args.model} in BF16 (use_kernels=False)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    model.eval()
    layers = wrap_model(model, rank=16, alpha=32)
    pristine = snapshot_weights(layers)

    base_facts = score_facts_batched(model, tokenizer, facts, batch_size=25)
    base_gsm = eval_gsm40(model, tokenizer, gsm_items)
    print(f"[Base] Facts acc={base_facts['acc']*100:.1f}% (margin={base_facts['mean_margin']:+.2f}) | GSM40={base_gsm*100:.1f}%", flush=True)

    xhat_generic = compute_generic_xhat(model, tokenizer, layers, gsm_items)

    out = json.loads(args.output.read_text()) if args.output.exists() else dict(
        model=args.model,
        steps=args.steps,
        lr=args.lr,
        base=dict(facts_acc=base_facts["acc"], facts_margin=base_facts["mean_margin"], gsm40_acc=base_gsm),
        runs=[],
    )
    done = {(r["regime"], r["arm"], r["seed"]) for r in out["runs"]}

    plan = []
    for seed in args.varied_seeds:
        for arm in ("standard", "full_a_proj_k16", "da_olora_k16", "proj_inputs_k16", "proj_random_k16"):
            plan.append(("varied", arm, seed, seed in (0, 1)))
    for seed in args.repeated_seeds:
        for arm in ("standard", "proj_xbar_k1", "full_a_proj_k16", "da_olora_k16"):
            plan.append(("repeated", arm, seed, seed == 0))

    for regime, arm, seed, eval_gsm in plan:
        if (regime, arm, seed) in done:
            continue
        res = run_arm_seed(
            arm, seed, regime, model, tokenizer, layers, pristine, facts,
            xhat_generic, gsm_items, steps=args.steps, lr=args.lr, eval_gsm=eval_gsm,
        )
        out["runs"].append(res)
        args.output.write_text(json.dumps(out, indent=2) + "\n")

    print(f"\nALL DONE -> {args.output}")


if __name__ == "__main__":
    main()
