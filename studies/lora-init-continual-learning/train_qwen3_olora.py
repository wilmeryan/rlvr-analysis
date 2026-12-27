#!/usr/bin/env python3
"""Post 3: O-LoRA penalty arm on the 20-fact Qwen3-4B stream.

Paired with qwen3_clean_results.json: same facts, fact order, seeds, init, steps, lr, rank,
scoring and per-fact merge as the `standard` arm. The only change is the training loss:

    loss = CE + lam * sum_layers sum_{i<k} || A_i A_k^T ||_F^2

This is the squared-Frobenius form in arXiv:2607.11020 App. D. (The official O-LoRA code,
cmnfriend/O-LoRA src/uie_trainer_lora.py:96, sums absolute values of the same products.)
Unlike both papers' O-LoRA runs, LoRA and the penalty cover all 7 projections, and earlier
adapters are merged; their A_i are kept only for the penalty.

Plan (fixed before running):
  1. tune lam in {0.005, 0.05, 0.5} on seed 99, which is never reported in the figure;
     keep the lam with the highest earlier-19 accuracy (the choice most favorable to O-LoRA).
  2. run O-LoRA with that lam on seeds 0..4.
  3. rerun `standard` on seed 0 as a check that this machine matches the earlier results.

Amendment, made after seeing only the step-3 check and no O-LoRA result: `standard` seed 0 gave
67.4% here vs 53.7% on the earlier machine, so the paired baseline is rerun on this machine for
all five seeds, and seed 0 is run twice (`standard_repeat`) to measure same-machine noise.
"""

import argparse
import gc
import json
import random
import time
from pathlib import Path
from statistics import fmean

import torch
import train_qwen3_clean as base

LAMBDAS = (0.005, 0.05, 0.5)
TUNE_SEED = 99


def olora_penalty(layers, prev_a: dict[str, torch.Tensor]) -> torch.Tensor:
    """sum_layers || S A_new^T ||_F^2, S = rows of every earlier full A stacked (= sum over i<k)."""
    return torch.stack([(prev_a[k] @ layer.a.T).square().sum() for k, layer in layers.items()]).sum()


def train_one_fact(model, tokenizer, layers, rows, *, seed_base, data_seed, prev_a, lam, steps, lr):
    """base.train_one_fact with an added penalty; identical to it when lam == 0."""
    device = next(model.parameters()).device
    params = []
    for idx, layer in enumerate(layers.values()):
        params.extend(layer.attach(seed=seed_base + idx, proj_v=None))
    a0 = {k: layer.a.detach().clone() for k, layer in layers.items()}
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

    encoded = []
    for row in rows:
        p_ids = tokenizer.encode(base.format_prompt(tokenizer, row["prompt"]), add_special_tokens=False)
        c_ids = tokenizer.encode(row["completion"], add_special_tokens=False) + [tokenizer.eos_token_id]
        encoded.append(
            (
                torch.tensor([p_ids + c_ids], device=device),
                torch.tensor([[-100] * len(p_ids) + c_ids], device=device),
            )
        )
    rng = random.Random(data_seed)
    order: list[int] = []
    while len(order) < steps:
        idxs = list(range(len(encoded)))
        rng.shuffle(idxs)
        order.extend(idxs)

    model.train()
    pen_first = pen_last = 0.0
    for step, idx in enumerate(order[:steps]):
        input_ids, labels = encoded[idx]
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=input_ids, labels=labels).loss
        if lam > 0 and prev_a:
            pen = olora_penalty(layers, prev_a)
            loss = loss + lam * pen
            if step == 0:
                pen_first = float(pen.detach())
            pen_last = float(pen.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
    model.eval()

    a = {k: layer.a.detach().clone() for k, layer in layers.items()}
    b = {k: layer.b.detach().clone() for k, layer in layers.items()}
    for layer in layers.values():
        layer.merge_and_clear()
    return a, a0, b, (pen_first, pen_last)


@torch.no_grad()
def overlap_by_type(mats: list[dict[str, torch.Tensor]]) -> dict[str, dict[str, float]]:
    """Mean pairwise ||Q_i^T Q_j||_F^2 / r per projection type, beside its r/d chance level."""
    n = len(mats)
    acc: dict[str, list[tuple[float, float]]] = {}
    for k in mats[0]:
        q = torch.linalg.qr(torch.stack([m[k].float() for m in mats]).transpose(1, 2)).Q  # n, d, r
        d, r = q.shape[1:]
        flat = q.permute(1, 0, 2).reshape(d, n * r)
        g = (flat.T @ flat).square().reshape(n, r, n, r).sum(dim=(1, 3)) / r
        off = float((g.sum() - g.diagonal().sum()) / (n * (n - 1)))
        acc.setdefault(k.rsplit(".", 1)[1], []).append((off, r / d))
    return {t: dict(overlap=fmean(x[0] for x in v), chance=fmean(x[1] for x in v)) for t, v in acc.items()}


def run_seed(arm, lam, seed, model, tokenizer, layers, pristine, facts, gsm_items, steps, lr, save_dir=None):
    t0 = time.time()
    base.restore_weights(layers, pristine)
    ordered = list(facts)
    if seed > 0:
        random.Random(1000 + seed).shuffle(ordered)

    hist_a, hist_da, prev_a = [], [], {}
    imm, pens, rel = [], [], []
    for stage, fact in enumerate(ordered, 1):
        a, a0, b, pen = train_one_fact(
            model, tokenizer, layers, fact["train_varied"],
            seed_base=(seed + 1) * 1_000_000 + stage * 10_000,
            data_seed=(seed + 1) * 2_000_000 + stage * 10_000,
            prev_a=prev_a, lam=lam, steps=steps, lr=lr,
        )  # fmt: skip
        da = {k: a[k] - a0[k] for k in a}
        hist_a.append(a)
        hist_da.append(da)
        pens.append(pen)
        rel.append(fmean(float(da[k].norm() / a0[k].norm()) for k in a))
        if lam > 0:
            prev_a = {k: torch.cat([prev_a[k], a[k]]) if prev_a else a[k] for k in a}
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            blob = {"fact_id": fact["id"], "seed": seed, "lam": lam}
            for name, t in (("a", a), ("da", da), ("b", b)):
                blob[name] = {k: v.half().cpu() for k, v in t.items()}
            torch.save(blob, save_dir / f"stage_{stage:02d}.pt")
        imm.append(base.score_facts_batched(model, tokenizer, [fact], batch_size=5)["acc"])

    final = base.score_facts_batched(model, tokenizer, ordered, batch_size=25)
    earlier = [r for r in final["rows"] if r["fact_id"] != ordered[-1]["id"]]
    res = dict(
        arm=arm, lam=lam, seed=seed, regime="varied",
        immediate_acc=fmean(imm),
        final_all20_acc=final["acc"],
        final_earlier19_acc=fmean(float(r["hit"]) for r in earlier),
        final_earlier19_tok_logp=fmean(r["mean_tok_logp"] for r in earlier),
        gsm40_acc=base.eval_gsm40(model, tokenizer, gsm_items),
        overlap_full_a=overlap_by_type(hist_a),
        overlap_da=overlap_by_type(hist_da),
        rel_da_norm=fmean(rel),
        penalty_first_last=pens,
        final_rows=final["rows"],
    )  # fmt: skip
    res["elapsed_sec"] = time.time() - t0
    q = res["overlap_full_a"]["q_proj"], res["overlap_da"]["q_proj"]
    print(
        f"[{arm} lam={lam} s={seed}] {res['elapsed_sec']:.0f}s imm={res['immediate_acc']:.3f} "
        f"ear19={res['final_earlier19_acc']:.3f} gsm={res['gsm40_acc']:.3f} |dA|/|A0|={res['rel_da_norm']:.3f} "
        f"q_proj overlap/chance A={q[0]['overlap'] / q[0]['chance']:.2f} dA={q[1]['overlap'] / q[1]['chance']:.2f}",
        flush=True,
    )
    del hist_a, hist_da, prev_a
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--facts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--save-adapters", type=Path, help="save A, dA, B for seed 0 under this directory")
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--lr", type=float, default=2e-4)
    args = p.parse_args()

    blob = json.loads(args.facts.read_text())
    facts, gsm = blob["facts"], blob["gsm40"]
    tokenizer = base.AutoTokenizer.from_pretrained(args.model)
    model = base.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    model.eval()
    layers = base.wrap_model(model, rank=16, alpha=32)
    pristine = base.snapshot_weights(layers)

    out = json.loads(args.output.read_text()) if args.output.exists() else dict(
        model=args.model, steps=args.steps, lr=args.lr, gpu=torch.cuda.get_device_name(), torch=torch.__version__, runs=[]
    )  # fmt: skip

    def do(arm, lam, seed):
        for r in out["runs"]:
            if (r["arm"], r["lam"], r["seed"]) == (arm, lam, seed):
                return r
        save = args.save_adapters / arm if args.save_adapters and seed == 0 else None
        r = run_seed(arm, lam, seed, model, tokenizer, layers, pristine, facts, gsm, args.steps, args.lr, save)
        out["runs"].append(r)
        args.output.write_text(json.dumps(out, indent=2) + "\n")
        return r

    do("standard", 0.0, 0)
    tuned = [do("olora", lam, TUNE_SEED) for lam in LAMBDAS]
    best = max(tuned, key=lambda r: r["final_earlier19_acc"])["lam"]
    out["chosen_lam"] = best
    print(f"[tune] chosen lam={best}", flush=True)
    for seed in range(5):
        do("olora", best, seed)
    for seed in range(1, 5):
        do("standard", 0.0, seed)
    do("standard_repeat", 0.0, 0)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
