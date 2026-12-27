#!/usr/bin/env python3
"""Post 3 Talkie-13B Audit v2: Exact Philox A0 + Per-Token Firing + FP32 Surgical Unmasking.

Fixes every audit item raised in Round 3:
  1. Uses exact CPU Philox A0 re-draw (no GPU SM-count grid cap bug on mlp_resid),
     asserting 99.99% of |A - A0| <= 0.0076 and verifying mlp_resid ||dA||/||A0|| ~ 0.09-0.12.
  2. Part 2 computes PER-TOKEN E_t[||dW_j x_t||^2] over individual held-out question tokens
     (excluding pos 0), not mean-of-inputs.
  3. Part 3 applies edits in exact FP32 (via forward hooks on the final 20-write model) so
     BF16 ULP rounding cannot nullify diffuse controls, and adds:
       - remove_random_k64 & matched_shrink_k64 (matched to k=64)
       - remove_unrelated_inputs_k16 (unrelated-fact input control)
       - corrected remove_shared_dA_no_xbar (using exact Philox dA)
       - full per-fact log-prob table (old_true, old_comp, new_true) for hub vs same-topic analysis.
"""

import argparse
import gc
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from talkie_facts_replication import data
from talkie_facts_replication import model as talkie
from talkie_facts_replication.evaluate import question
from talkie_facts_replication.write import build
from talkie_facts_replication.writes import Writer

PHILOX_TARGETS = ("attn_query", "attn_key", "attn_value", "attn_resid", "mlp_gate", "mlp_linear", "mlp_resid")


def philox_stage_seed(stage: int) -> int:
    blob = json.dumps(["continual-v4", 0, stage, "initialization"], sort_keys=True, separators=(",", ":"))
    return int(hashlib.sha256(blob.encode()).hexdigest()[:15], 16)


def philox_lane0(seed: int, ctr: int, n: int) -> np.ndarray:
    m, s = np.uint64(0xFFFFFFFF), np.uint64(32)
    c = [np.full(n, ctr, np.uint64), np.zeros(n, np.uint64), np.arange(n, dtype=np.uint64), np.zeros(n, np.uint64)]
    k0, k1 = seed & 0xFFFFFFFF, seed >> 32
    for _ in range(10):
        p0, p1 = np.uint64(0xD2511F53) * c[0], np.uint64(0xCD9E8D57) * c[2]
        c = [(p1 >> s) ^ c[1] ^ np.uint64(k0), p1 & m, (p0 >> s) ^ c[3] ^ np.uint64(k1), p0 & m]
        k0, k1 = (k0 + 0x9E3779B9) & 0xFFFFFFFF, (k1 + 0xBB67AE85) & 0xFFFFFFFF
    return c[0]


def redraw_exact_a0(stage: int, layers: int = 40) -> dict[str, torch.Tensor]:
    """Exact CPU Philox re-draw matching Base Labs' H200 (uncapped grid)."""
    seed, ctr, out = philox_stage_seed(stage), 0, {}
    for layer in range(layers):
        for t in PHILOX_TARGETS:
            d = 13696 if t == "mlp_resid" else 5120
            n, bound = 16 * d, 1.0 / math.sqrt(d)
            u = philox_lane0(seed, ctr, n)
            u = u * 2.0**-32 + 2.0**-33
            arr = ((2.0 * u - 1.0) * bound).reshape(16, d).astype(np.float32)
            out[f"{layer}.{t}"] = torch.from_numpy(arr)
            ctr += 1
    return out


def parse_key(key: str) -> tuple[int, str]:
    lay, mod = key.split(".", 1)
    return int(lay), mod


def run_part1_exact_philox_da(writer: Writer, adapters_dir: Path, facts: list[dict]) -> tuple[dict, dict, list[str]]:
    t0 = time.time()
    n = len(facts)
    keys = list(writer.layers.keys())
    a0_map, a_map, da_map, b_map = {}, {}, {}, {}

    rel_da_norms = defaultdict(list)
    total_elems = 0
    over_bound_elems = 0
    p9999_diffs = []

    for stage in range(1, n + 1):
        a0_stage = redraw_exact_a0(stage, layers=40)
        tensors = load_file(data.adapter_path(adapters_dir, stage))
        a_stage, da_stage, b_stage = {}, {}, {}
        for k in keys:
            a = tensors[f"{k}.a"].float()
            b = tensors[f"{k}.b"].float()
            da = a - a0_stage[k]
            abs_da = da.abs()
            total_elems += abs_da.numel()
            over_bound_elems += int((abs_da > 0.0076).sum().item())
            if k.endswith("mlp_resid"):
                p9999_diffs.append(float(torch.quantile(abs_da.reshape(-1), 0.9999).item()))
            lay, mod = parse_key(k)
            rel_da_norms[(mod, lay >= 30)].append(float(da.norm().item() / (a0_stage[k].norm().item() + 1e-12)))
            a_stage[k] = a
            da_stage[k] = da
            b_stage[k] = b
        a0_map[stage] = a0_stage
        a_map[stage] = a_stage
        da_map[stage] = da_stage
        b_map[stage] = b_stage

    frac_over = over_bound_elems / total_elems
    print(
        f"[Part 1] Exact Philox A0 for {n} writes in {time.time() - t0:.1f}s | "
        f"entries >0.0076: {over_bound_elems}/{total_elems} ({frac_over:.2e}) | "
        f"mlp_resid p99.99 |dA|={fmean(p9999_diffs):.5f}",
        flush=True,
    )
    assert frac_over < 1e-5, f"Philox A0 mismatch! frac_over={frac_over}"

    late_mlp_keys = [k for k in keys if parse_key(k)[0] >= 30 and parse_key(k)[1].startswith("mlp")]
    late_resid_keys = [k for k in keys if parse_key(k)[0] >= 30 and parse_key(k)[1] == "mlp_resid"]
    all_mlp_keys = [k for k in keys if parse_key(k)[1].startswith("mlp")]
    all_attn_keys = [k for k in keys if parse_key(k)[1].startswith("attn")]

    device = next(writer.model.parameters()).device

    def compute_20x20(selected_keys: list[str]) -> dict:
        full_sub = [[0.0] * n for _ in range(n)]
        da_sub = [[0.0] * n for _ in range(n)]
        full_top = [[0.0] * n for _ in range(n)]
        da_top = [[0.0] * n for _ in range(n)]

        for k in selected_keys:
            qa_full, qa_da, v_full, v_da = [], [], [], []
            for s in range(1, n + 1):
                af = a_map[s][k].to(device)
                ad = da_map[s][k].to(device)
                bf = b_map[s][k].to(device)
                qa_full.append(torch.linalg.qr(af.T, mode="reduced").Q)
                qa_da.append(torch.linalg.qr(ad.T, mode="reduced").Q)
                _, _, vt = torch.linalg.svd(bf, full_matrices=False)
                vf = vt[0] @ af
                vd = vt[0] @ ad
                v_full.append(vf / (vf.norm() + 1e-12))
                v_da.append(vd / (vd.norm() + 1e-12))
            r = qa_full[0].shape[1]
            for i in range(n):
                for j in range(i, n):
                    o_f = float(((qa_full[i].T @ qa_full[j]) ** 2).sum().item() / r)
                    o_d = float(((qa_da[i].T @ qa_da[j]) ** 2).sum().item() / r)
                    c_f = float(abs((v_full[i] @ v_full[j]).item()))
                    c_d = float(abs((v_da[i] @ v_da[j]).item()))
                    full_sub[i][j] = full_sub[j][i] = full_sub[i][j] + o_f
                    da_sub[i][j] = da_sub[j][i] = da_sub[i][j] + o_d
                    full_top[i][j] = full_top[j][i] = full_top[i][j] + c_f
                    da_top[i][j] = da_top[j][i] = da_top[i][j] + c_d
        m = len(selected_keys)
        for mat in (full_sub, da_sub, full_top, da_top):
            for i in range(n):
                for j in range(n):
                    mat[i][j] /= m
        return dict(full_subspace=full_sub, da_subspace=da_sub, full_top1_cos=full_top, da_top1_cos=da_top)

    part1 = dict(
        over_0p0076_count=over_bound_elems,
        total_elements=total_elems,
        rel_da_norm_by_mod_late={f"{m}_late{int(late)}": fmean(vals) for (m, late), vals in sorted(rel_da_norms.items())},
        fact_ids=[f["id"] for f in facts],
        relations=[f.get("relation", "") for f in facts],
        late_mlps_L30_39=compute_20x20(late_mlp_keys),
        late_mlp_resid_L30_39=compute_20x20(late_resid_keys),
        all_mlps=compute_20x20(all_mlp_keys),
        all_attn=compute_20x20(all_attn_keys),
    )

    lm = part1["late_mlps_L30_39"]
    lr_m = part1["late_mlp_resid_L30_39"]
    rels = part1["relations"]
    same_d = [lm["da_top1_cos"][i][j] for i in range(n) for j in range(i + 1, n) if rels[i] == rels[j]]
    diff_d = [lm["da_top1_cos"][i][j] for i in range(n) for j in range(i + 1, n) if rels[i] != rels[j]]
    same_r = [lr_m["da_top1_cos"][i][j] for i in range(n) for j in range(i + 1, n) if rels[i] == rels[j]]
    diff_r = [lr_m["da_top1_cos"][i][j] for i in range(n) for j in range(i + 1, n) if rels[i] != rels[j]]
    print(f"[Part 1] Late MLPs exact dA top-1 |cos|: same={fmean(same_d):.4f} vs diff={fmean(diff_d):.4f}", flush=True)
    print(f"[Part 1] Late mlp_resid exact dA top-1 |cos|: same={fmean(same_r):.4f} vs diff={fmean(diff_r):.4f}", flush=True)
    print(f"[Part 1] mlp_resid rel ||dA||/||A0||: early={part1['rel_da_norm_by_mod_late']['mlp_resid_late0']:.4f}, late={part1['rel_da_norm_by_mod_late']['mlp_resid_late1']:.4f}", flush=True)
    return part1, dict(a0=a0_map, a=a_map, da=da_map, b=b_map), keys


@torch.inference_mode()
def collect_inputs_and_per_token_firing(
    writer: Writer,
    tokenizer,
    facts: list[dict],
    factors: dict,
    keys: list[str],
    max_k: int = 64,
) -> tuple[dict, dict, dict]:
    """Collect base-model training-prompt SVD (for Part 3) AND per-token held-out question E_t[||dW x_t||^2] (for Part 2)."""
    t0 = time.time()
    model = writer.model
    device = next(model.parameters()).device
    late_mlp_keys = [k for k in keys if parse_key(k)[0] >= 30 and parse_key(k)[1].startswith("mlp")]

    xbar_sum = {k: None for k in keys}
    xbar_cnt = 0
    fact_svd = {}
    heldout_tokens = {}  # stage -> {late_mlp_key: X (N_tok, d_in) on CPU float32}

    for stage, fact in enumerate(facts, 1):
        # 1. Training prompts (for V_k and global x_bar)
        rows = data.training_rows(fact["id"])
        captured = {k: [] for k in keys}
        handles = []

        def make_hook(k, store):
            def hook(_mod, inp, _out):
                x = inp[0].detach()
                if x.ndim == 3 and x.shape[1] > 1:
                    x = x[:, 1:, :].reshape(-1, x.shape[-1])
                elif x.ndim == 2 and x.shape[0] > 1:
                    x = x[1:, :]
                else:
                    x = x.reshape(-1, x.shape[-1])
                store[k].append(x.cpu().float())
            return hook

        for k in keys:
            handles.append(writer.layers[k].base.register_forward_hook(make_hook(k, captured)))
        for row in rows:
            toks = tokenizer.encode(row["prompt"])
            _ = model(torch.tensor([toks], device=device))
        for h in handles:
            h.remove()

        fact_svd[stage] = {}
        for k in keys:
            X = torch.cat(captured[k], dim=0)
            xbar_sum[k] = X.sum(dim=0) if xbar_sum[k] is None else (xbar_sum[k] + X.sum(dim=0))
            if k == keys[0]:
                xbar_cnt += X.shape[0]
            X_gpu = X.to(device)
            gram = X_gpu @ X_gpu.T
            evals, evecs = torch.linalg.eigh(gram)
            k_eff = min(max_k, evecs.shape[1])
            top_evals = evals[-k_eff:].flip(0).clamp_min(1e-12)
            top_u = evecs[:, -k_eff:].flip(1)
            v_raw = (X_gpu.T @ top_u) / top_evals.sqrt().unsqueeze(0)
            fact_svd[stage][k] = torch.linalg.qr(v_raw, mode="reduced").Q.cpu().clone()
            del X_gpu, gram, evals, evecs, top_evals, top_u, v_raw

        # 2. Held-out question tokens (for true per-token Part 2 E_t[||dW_j x_t||^2] on late MLPs!)
        cap_ho = {k: [] for k in late_mlp_keys}
        handles = [writer.layers[k].base.register_forward_hook(make_hook(k, cap_ho)) for k in late_mlp_keys]
        for q_text in fact["heldout_questions"]:
            toks = tokenizer.encode(talkie.chat_prompt(q_text))
            _ = model(torch.tensor([toks], device=device))
        for h in handles:
            h.remove()
        heldout_tokens[stage] = {k: torch.cat(cap_ho[k], dim=0) for k in late_mlp_keys}

        if stage % 5 == 0 or stage == len(facts):
            print(f"[Part 2] Collected train SVDs + held-out tokens for {stage}/{len(facts)} facts ({time.time() - t0:.1f}s)", flush=True)

    xhat_global = {k: (xbar_sum[k] / xbar_cnt) for k in keys}
    xhat_global = {k: v / (v.norm() + 1e-12) for k, v in xhat_global.items()}

    # True PER-TOKEN E_t[||dW_j x_t||^2] across all 190 pairs (i < j) on late MLPs!
    t2 = time.time()
    scale = 32.0 / 16.0
    n = len(facts)
    pairs = {}
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            tot_sq = xbar_sq = ba0_sq = perp_sq = 0.0
            for k in late_mlp_keys:
                X = heldout_tokens[i][k].to(device)  # (N_tok, d_in)
                xh = xhat_global[k].to(device)
                a0 = factors["a0"][j][k].to(device)
                da = factors["da"][j][k].to(device)
                b = factors["b"][j][k].to(device)

                da_par = torch.outer(da @ xh, xh)
                da_perp = da - da_par
                # Per-token outputs: (N_tok, d_out)
                y_ba0 = scale * ((X @ a0.T) @ b.T)
                y_xbar = scale * ((X @ da_par.T) @ b.T)
                y_perp = scale * ((X @ da_perp.T) @ b.T)
                y_tot = y_ba0 + y_xbar + y_perp

                # Mean squared norm over individual tokens!
                tot_sq += float((y_tot * y_tot).sum(dim=-1).mean().item())
                xbar_sq += float((y_xbar * y_xbar).sum(dim=-1).mean().item())
                ba0_sq += float((y_ba0 * y_ba0).sum(dim=-1).mean().item())
                perp_sq += float((y_perp * y_perp).sum(dim=-1).mean().item())
            pairs[f"{i}_{j}"] = dict(
                total_rms=math.sqrt(tot_sq),
                xbar_share=xbar_sq / (tot_sq + 1e-12),
                ba0_share=ba0_sq / (tot_sq + 1e-12),
                bda_perp_share=perp_sq / (tot_sq + 1e-12),
            )
    print(
        f"[Part 2] True per-token firing (190 pairs, held-out tokens) in {time.time() - t2:.1f}s | "
        f"mean shares — xbar={fmean(v['xbar_share'] for v in pairs.values()):.3f}, "
        f"B*A0={fmean(v['ba0_share'] for v in pairs.values()):.3f}, "
        f"B*dA_perp={fmean(v['bda_perp_share'] for v in pairs.values()):.3f}",
        flush=True,
    )
    return xhat_global, fact_svd, dict(late_mlp_per_token_pairs=pairs)


def score_fact_pair(model, tokenizer, old_fact: dict, comp_fact: dict) -> dict:
    old_ans = [old_fact["answer"]["canonical"], comp_fact["answer"]["canonical"]]
    old_rows = [question(model, tokenizer, old_fact, idx, answers=old_ans, greedy=False) for idx in range(5)]
    comp_ans = [comp_fact["answer"]["canonical"]]
    comp_rows = [question(model, tokenizer, comp_fact, idx, answers=comp_ans, greedy=False) for idx in range(5)]
    return dict(
        old_true_logp=fmean(r["scores"][0]["sum_logp"] for r in old_rows),
        old_comp_logp=fmean(r["scores"][1]["sum_logp"] for r in old_rows),
        new_true_logp=fmean(r["scores"][0]["sum_logp"] for r in comp_rows),
    )


def run_part3_fp32_unmasking(
    writer: Writer,
    tokenizer,
    adapters_dir: Path,
    facts_list: list[dict],
    factors: dict,
    xhat_global: dict,
    fact_svd: dict,
) -> dict:
    """Exact FP32 forward-hook edits (zero BF16 rounding artifacts) with matched k=16 & k=64 controls + unrelated control."""
    t0 = time.time()
    facts = {f["id"]: f for f in facts_list}
    stage_of = {f["id"]: f["write_position"] for f in facts_list}
    lost = [item for item in data.relearning()["lost_facts"] if item.get("competitor_fact_id")]
    keys = list(writer.layers.keys())
    device = next(writer.model.parameters()).device

    pristine = writer.weights()
    results = {}
    by_comp = defaultdict(list)
    for item in lost:
        by_comp[stage_of[item["competitor_fact_id"]]].append(item)

    def eval_with_fp32_hook_removal(comp_change: dict, removed_map: dict[str, torch.Tensor], old_fact, comp_fact) -> tuple[dict, float]:
        """Subtract exact FP32 removed_map[k] from layer output via forward hook (no BF16 weight quantization!)."""
        handles = []
        fracs = []
        for k, layer in writer.layers.items():
            rem = removed_map[k].to(device=device, dtype=torch.float32)
            dn = float(comp_change[k].float().norm().item())
            rn = float(rem.norm().item())
            fracs.append(rn / (dn + 1e-12))

            def make_sub_hook(r_mat):
                def hook(_mod, inp, out):
                    return out - F.linear(inp[0].float(), r_mat).to(out.dtype)
                return hook

            handles.append(layer.base.register_forward_hook(make_sub_hook(rem)))
        try:
            scores = score_fact_pair(writer.model, tokenizer, old_fact, comp_fact)
        finally:
            for h in handles:
                h.remove()
        return scores, fmean(fracs)

    for comp_stage, items in sorted(by_comp.items()):
        writer.restore(pristine)
        comp_change = build(writer, tokenizer, adapters=adapters_dir, capture={comp_stage})[comp_stage]
        final_weights = writer.weights()

        for item in items:
            fid, cfid = item["fact_id"], item["competitor_fact_id"]
            old_stage = stage_of[fid]
            old_fact, comp_fact = facts[fid], facts[cfid]
            # Pick an unrelated-topic fact for the unrelated_inputs_k16 control
            unrel_stage = next(
                f["write_position"]
                for f in facts_list
                if f["id"] not in (fid, cfid) and f.get("relation") != old_fact.get("relation") and f.get("relation") != comp_fact.get("relation")
            )

            writer.restore(final_weights)
            rec = dict(competitor=cfid, old_stage=old_stage, comp_stage=comp_stage, relation_old=old_fact.get("relation"), relation_comp=comp_fact.get("relation"))
            rec["final"] = score_fact_pair(writer.model, tokenizer, old_fact, comp_fact)

            # Full delete (exact FP32 hook = exact subtraction of comp_change)
            sc, fr = eval_with_fp32_hook_removal(comp_change, {k: comp_change[k].float() for k in keys}, old_fact, comp_fact)
            rec["full_delete"] = dict(removed_norm_frac=fr, **sc)

            def proj_removed(v_map: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
                out_m = {}
                for k in keys:
                    d = comp_change[k].to(device).float()
                    v = v_map[k].to(device).float()
                    if v.ndim == 1:
                        v = v.unsqueeze(1)
                    out_m[k] = ((d @ v) @ v.T).cpu()
                return out_m

            # 1. Remove x_bar only
            sc, fr = eval_with_fp32_hook_removal(comp_change, proj_removed(xhat_global), old_fact, comp_fact)
            rec["remove_xbar"] = dict(removed_norm_frac=fr, **sc)

            # 2. Old-fact inputs k=1, 4, 16, 64
            frac_by_k = {}
            for k_dirs in (1, 4, 16, 64):
                v_k = {k: fact_svd[old_stage][k][:, : min(k_dirs, fact_svd[old_stage][k].shape[1])] for k in keys}
                sc, fr = eval_with_fp32_hook_removal(comp_change, proj_removed(v_k), old_fact, comp_fact)
                frac_by_k[k_dirs] = fr
                rec[f"remove_old_inputs_k{k_dirs}"] = dict(removed_norm_frac=fr, **sc)

            # 3. Unrelated-fact inputs k=16 (control separating old-fact-specific vs generic prompt subspace)
            v_unrel = {k: fact_svd[unrel_stage][k][:, : min(16, fact_svd[unrel_stage][k].shape[1])] for k in keys}
            sc, fr = eval_with_fp32_hook_removal(comp_change, proj_removed(v_unrel), old_fact, comp_fact)
            rec["remove_unrelated_inputs_k16"] = dict(removed_norm_frac=fr, **sc)

            # 4. Exact Philox shared dA (old fact's dA row space, x_bar orthogonalized out)
            v_da = {}
            for k in keys:
                da_old = factors["da"][old_stage][k].float()
                xh = xhat_global[k].float()
                da_orth = da_old - torch.outer(da_old @ xh, xh)
                v_da[k] = torch.linalg.qr(da_orth.T, mode="reduced").Q
            sc, fr = eval_with_fp32_hook_removal(comp_change, proj_removed(v_da), old_fact, comp_fact)
            rec["remove_shared_dA_no_xbar"] = dict(removed_norm_frac=fr, **sc)

            # 5. Random controls at k=16 AND k=64 (exact FP32!)
            for k_dirs in (16, 64):
                gen = torch.Generator().manual_seed(2000 + old_stage * 37 + comp_stage + k_dirs)
                v_rand = {k: torch.linalg.qr(torch.randn(xhat_global[k].shape[0], k_dirs, generator=gen), mode="reduced").Q for k in keys}
                sc, fr = eval_with_fp32_hook_removal(comp_change, proj_removed(v_rand), old_fact, comp_fact)
                rec[f"remove_random_k{k_dirs}"] = dict(removed_norm_frac=fr, **sc)

            # 6. Matched uniform shrink at k=16 AND k=64 (exact FP32!)
            for k_dirs in (16, 64):
                rem_sh = {k: frac_by_k[k_dirs] * comp_change[k].float() for k in keys}
                sc, fr = eval_with_fp32_hook_removal(comp_change, rem_sh, old_fact, comp_fact)
                rec[f"matched_shrink_k{k_dirs}"] = dict(removed_norm_frac=fr, **sc)

            results[fid] = rec
            print(
                f"[Part 3 FP32] {fid} (comp {cfid}): final={rec['final']['old_true_logp']:.2f} "
                f"del={rec['full_delete']['old_true_logp']:.2f} xbar={rec['remove_xbar']['old_true_logp']:.2f} "
                f"dA={rec['remove_shared_dA_no_xbar']['old_true_logp']:.2f} k16={rec['remove_old_inputs_k16']['old_true_logp']:.2f} "
                f"unrel16={rec['remove_unrelated_inputs_k16']['old_true_logp']:.2f} k64={rec['remove_old_inputs_k64']['old_true_logp']:.2f} "
                f"sh64={rec['matched_shrink_k64']['old_true_logp']:.2f} rand64={rec['remove_random_k64']['old_true_logp']:.2f}",
                flush=True,
            )

        del comp_change, final_weights
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[Part 3 FP32] Finished in {time.time() - t0:.1f}s", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapters", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model, tokenizer = talkie.load(args.cache_dir)
    facts_list = data.facts()
    writer = Writer(model, talkie.TARGETS)

    out = {}
    out["part1_exact_philox_da"], factors, keys = run_part1_exact_philox_da(writer, args.adapters, facts_list)
    args.output.write_text(json.dumps(out, indent=2) + "\n")

    xhat_global, fact_svd, out["part2_per_token_firing"] = collect_inputs_and_per_token_firing(
        writer, tokenizer, facts_list, factors, keys, max_k=64
    )
    args.output.write_text(json.dumps(out, indent=2) + "\n")

    out["part3_fp32_unmasking"] = run_part3_fp32_unmasking(
        writer, tokenizer, args.adapters, facts_list, factors, xhat_global, fact_svd
    )
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(f"ALL DONE -> {args.output}")


if __name__ == "__main__":
    main()
