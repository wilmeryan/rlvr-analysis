#!/usr/bin/env python3
"""Fable Critique vLLM Evaluation Suite (Part B of Box 1 — single vLLM engine).

Runs two suites back-to-back inside one persistent vLLM Qwen/Qwen3-8B-Base engine:

  Suite B1 — Experiment #4a (r=1 collapse 2x2 swap + scaled healthy Step-200 baseline):
    Dataset: kk_val_200 (N=200), avg@8 (1,600 rollouts/eval), T=0.6, max_tokens=2048.
    Adapters constructed from post1_kk_r1_s1 (step_0, step_200, step_250):
      - r1_swap_B200_A250   : B_200 (A_0 + Delta_A_250)
      - r1_swap_B250_A200   : B_250 (A_0 + Delta_A_200)
      - r1_swap_B200_dA250  : B_200 Delta_A_250
      - r1_swap_B250_dA200  : B_250 Delta_A_200
      - r1_st200_scale_0p5  : 0.5 * B_200 A_200
      - r1_st200_scale_0p7  : 0.7 * B_200 A_200
      - r1_st200_scale_1p5  : 1.5 * B_200 A_200

  Suite B2 — Pre-saturation Weight Surgery (Fable's catch):
    Dataset: kk_val_200 (N=200), avg@4 (800 rollouts/eval), T=0.6, max_tokens=2048.
    Tests whether B Delta_A vs B A_0 separation already exists at 48-85% reward
    (before saturation):
      - post1_kk_r1_s1  @ steps 50, 100, 150 : full, a0_only, da_only (9 evals)
      - post1_kk_r32_s1 @ steps 50, 100      : full, a0_only, da_only (6 evals)

Logs exact overall and per-difficulty accuracy, truncated-wrong (stop_reason=='length'),
clean-stop-wrong (stop_reason=='stop' & wrong), median correct length, and failure modes.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file, save_file

from rlvr_analysis.constants import PromptTemplate, TaskName
from rlvr_analysis.data.templates import stop_policy_for_template
from rlvr_analysis.data.verifiers import verify_completion
from rlvr_analysis.eval.failure_modes import tag_failure_mode
from rlvr_analysis.eval.sampling import build_sampling_params, resolve_stop_token_ids
from rlvr_analysis.schemas import load_dataset_rows

HF_REPO = "wilyan/rlvr-analysis-artifacts"
BASE_MODEL = "Qwen/Qwen3-8B-Base"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch_checkpoint_dir(run: str, step: int, cache_root: Path) -> Path:
    dst = cache_root / run / f"step_{step}"
    dst.mkdir(parents=True, exist_ok=True)
    for fname in ("adapter_config.json", "adapter_model.safetensors"):
        p = hf_hub_download(HF_REPO, f"runs/{run}/checkpoints/step_{step}/{fname}", repo_type="dataset")
        out_f = dst / fname
        if not out_f.exists():
            shutil.copy2(p, out_f)
    return dst


def write_synthetic_adapter(
    dst_dir: Path,
    cfg_src: Path,
    tensors_fp32: dict[str, torch.Tensor],
) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cfg_src, dst_dir / "adapter_config.json")
    bf16_sd = {k: v.to(torch.bfloat16).contiguous() for k, v in tensors_fp32.items()}
    save_file(bf16_sd, str(dst_dir / "adapter_model.safetensors"))
    return dst_dir


def build_surgery_adapter(
    src_dir: Path,
    step0_dir: Path,
    mode: str,
    dst_dir: Path,
) -> Path:
    if mode == "full":
        return src_dir
    sd_t = {k: v.float() for k, v in load_file(str(src_dir / "adapter_model.safetensors")).items()}
    sd_0 = {k: v.float() for k, v in load_file(str(step0_dir / "adapter_model.safetensors")).items()}
    out: dict[str, torch.Tensor] = {}
    for k, v in sd_t.items():
        if ".lora_A." in k:
            a0 = sd_0[k]
            out[k] = a0.clone() if mode == "a0_only" else (v - a0)
        else:
            out[k] = v.clone()
    return write_synthetic_adapter(dst_dir, src_dir / "adapter_config.json", out)


def build_scale_adapter(src_dir: Path, gamma: float, dst_dir: Path) -> Path:
    sd = {k: v.float() for k, v in load_file(str(src_dir / "adapter_model.safetensors")).items()}
    out = {k: (v * gamma if ".lora_B." in k else v.clone()) for k, v in sd.items()}
    return write_synthetic_adapter(dst_dir, src_dir / "adapter_config.json", out)


def build_swap_adapter(
    step0_dir: Path,
    b_src_dir: Path,
    a_src_dir: Path,
    da_only: bool,
    dst_dir: Path,
) -> Path:
    sd_0 = {k: v.float() for k, v in load_file(str(step0_dir / "adapter_model.safetensors")).items()}
    sd_b = {k: v.float() for k, v in load_file(str(b_src_dir / "adapter_model.safetensors")).items()}
    sd_a = {k: v.float() for k, v in load_file(str(a_src_dir / "adapter_model.safetensors")).items()}
    out: dict[str, torch.Tensor] = {}
    for k in sd_a:
        if ".lora_A." in k:
            out[k] = (sd_a[k] - sd_0[k]) if da_only else sd_a[k].clone()
        elif ".lora_B." in k:
            out[k] = sd_b[k].clone()
        else:
            out[k] = sd_a[k].clone()
    return write_synthetic_adapter(dst_dir, b_src_dir / "adapter_config.json", out)


def run_one_eval(
    llm: Any,
    tokenizer: Any,
    stop_ids: list[int],
    dataset: list[Any],
    adapter_dir: Path,
    lora_id: int,
    eval_name: str,
    n_samples: int,
    rollout_dir: Path,
) -> dict[str, Any]:
    from vllm.lora.request import LoRARequest

    t0 = time.time()
    prompts = [row.prompt_text for row in dataset]
    sp = build_sampling_params(
        tokenizer,
        PromptTemplate.QWEN_MATH,
        n=n_samples,
        temperature=0.6,
        top_p=0.95,
        max_tokens=2048,
        seed=42,
        stop_token_ids=stop_ids,
    )
    req = LoRARequest(eval_name, lora_id, str(adapter_dir))
    outputs = llm.generate(prompts, sp, lora_request=req)

    by_bucket: dict[str, Counter[str]] = defaultdict(Counter)
    lens_ok: dict[str, list[int]] = defaultdict(list)
    fm_overall: Counter[str] = Counter()
    rollout_records: list[dict[str, Any]] = []

    for row, out in zip(dataset, outputs, strict=True):
        diff = str(row.extra_info.difficulty)
        gt = row.reward_model.ground_truth
        pid = row.extra_info.prompt_id
        for s_idx, cand in enumerate(out.outputs):
            res = verify_completion(TaskName.KK.value, cand.text, gt)
            reward = float(res.score)
            parse_ok = bool(res.parse_ok)
            clen = len(cand.token_ids)
            stop_reason = str(cand.finish_reason or "stop")
            fm = tag_failure_mode(
                cand.text,
                reward=reward,
                stop_reason=stop_reason,
                completion_len=clen,
                max_tokens=2048,
            ).value
            fm_overall[fm] += 1
            is_ok = reward >= 0.5
            is_trunc = (stop_reason == "length") or (clen >= 2048)

            for bk in (diff, "overall"):
                c = by_bucket[bk]
                c["n"] += 1
                if is_ok:
                    c["ok"] += 1
                    lens_ok[bk].append(clen)
                elif is_trunc:
                    c["trunc_wrong"] += 1
                else:
                    c["stop_wrong"] += 1
                    if parse_ok:
                        c["stop_wrong_parsed"] += 1

            rollout_records.append({
                "prompt_id": pid,
                "difficulty": diff,
                "sample_idx": s_idx,
                "reward": reward,
                "parse_ok": parse_ok,
                "completion_len": clen,
                "stop_reason": stop_reason,
                "failure_mode": fm,
                "completion": cand.text,
            })

    # Save rollouts jsonl
    rpath = rollout_dir / eval_name / "rollouts.jsonl"
    rpath.parent.mkdir(parents=True, exist_ok=True)
    with open(rpath, "w", encoding="utf-8") as f:
        for rec in rollout_records:
            f.write(json.dumps(rec) + "\n")

    buckets_summary: dict[str, dict[str, Any]] = {}
    for bk, c in sorted(by_bucket.items()):
        n = max(c["n"], 1)
        buckets_summary[bk] = {
            "n": c["n"],
            "acc": round(c["ok"] / n, 4),
            "trunc_wrong": round(c["trunc_wrong"] / n, 4),
            "stop_wrong": round(c["stop_wrong"] / n, 4),
            "stop_wrong_parsed": round(c["stop_wrong_parsed"] / n, 4),
            "med_len_ok": int(statistics.median(lens_ok[bk])) if lens_ok[bk] else 0,
        }

    ov = buckets_summary["overall"]
    elapsed = round(time.time() - t0, 1)
    log(
        f"[{eval_name:28s}] n={n_samples} | acc={ov['acc']*100:5.1f}% | "
        f"truncW={ov['trunc_wrong']*100:5.1f}% | stopW={ov['stop_wrong']*100:5.1f}% | "
        f"medOk={ov['med_len_ok']:4d} | {elapsed:.1f}s"
    )
    return {
        "eval_name": eval_name,
        "n_samples": n_samples,
        "elapsed_sec": elapsed,
        "overall": ov,
        "by_bucket": buckets_summary,
        "failure_modes": dict(fm_overall),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="artifacts/fable_vllm_evals.json")
    parser.add_argument("--work-dir", default="runs/fable_evals")
    parser.add_argument("--upload-hf", action="store_true")
    args = parser.parse_args()

    load_dotenv(".env")
    t_start = time.time()
    work_dir = Path(args.work_dir)
    ckpt_cache = work_dir / "ckpts"
    synth_root = work_dir / "synth_adapters"
    rollout_dir = work_dir / "rollouts"

    # Fetch all required checkpoints
    log("Fetching checkpoints from HF Hub...")
    r1_st0 = fetch_checkpoint_dir("post1_kk_r1_s1", 0, ckpt_cache)
    r1_st50 = fetch_checkpoint_dir("post1_kk_r1_s1", 50, ckpt_cache)
    r1_st100 = fetch_checkpoint_dir("post1_kk_r1_s1", 100, ckpt_cache)
    r1_st150 = fetch_checkpoint_dir("post1_kk_r1_s1", 150, ckpt_cache)
    r1_st200 = fetch_checkpoint_dir("post1_kk_r1_s1", 200, ckpt_cache)
    r1_st250 = fetch_checkpoint_dir("post1_kk_r1_s1", 250, ckpt_cache)

    r32_st0 = fetch_checkpoint_dir("post1_kk_r32_s1", 0, ckpt_cache)
    r32_st50 = fetch_checkpoint_dir("post1_kk_r32_s1", 50, ckpt_cache)
    r32_st100 = fetch_checkpoint_dir("post1_kk_r32_s1", 100, ckpt_cache)

    # Build all synthetic adapters upfront
    eval_jobs: list[tuple[str, str, Path, int]] = []  # (suite, name, adapter_dir, n_samples)

    # Suite B1: r=1 2x2 collapse swap + scaled Step-200 baseline (avg@4 = 800 rollouts for core 5; avg@2 for bonus da_only swaps)
    eval_jobs.extend([
        ("swap_and_scale", "r1_swap_B200_A250", build_swap_adapter(r1_st0, r1_st200, r1_st250, False, synth_root / "r1_swap_B200_A250"), 4),
        ("swap_and_scale", "r1_swap_B250_A200", build_swap_adapter(r1_st0, r1_st250, r1_st200, False, synth_root / "r1_swap_B250_A200"), 4),
        ("swap_and_scale", "r1_st200_scale_0p5", build_scale_adapter(r1_st200, 0.5, synth_root / "r1_st200_scale_0p5"), 4),
        ("swap_and_scale", "r1_st200_scale_0p7", build_scale_adapter(r1_st200, 0.7, synth_root / "r1_st200_scale_0p7"), 4),
        ("swap_and_scale", "r1_st200_scale_1p5", build_scale_adapter(r1_st200, 1.5, synth_root / "r1_st200_scale_1p5"), 4),
        ("swap_and_scale", "r1_swap_B200_dA250", build_swap_adapter(r1_st0, r1_st200, r1_st250, True, synth_root / "r1_swap_B200_dA250"), 2),
        ("swap_and_scale", "r1_swap_B250_dA200", build_swap_adapter(r1_st0, r1_st250, r1_st200, True, synth_root / "r1_swap_B250_dA200"), 2),
    ])

    # Suite B2: Pre-saturation weight surgery (avg@2 = 400 rollouts/bar, SE ~2 pp)
    for step_label, src_dir in [("st50", r1_st50), ("st100", r1_st100), ("st150", r1_st150)]:
        for mode in ("full", "a0_only", "da_only"):
            name = f"r1_{step_label}_{mode}"
            ad = build_surgery_adapter(src_dir, r1_st0, mode, synth_root / name)
            eval_jobs.append(("presat_surgery", name, ad, 2))

    for step_label, src_dir in [("st50", r32_st50), ("st100", r32_st100)]:
        for mode in ("full", "a0_only", "da_only"):
            name = f"r32_{step_label}_{mode}"
            ad = build_surgery_adapter(src_dir, r32_st0, mode, synth_root / name)
            eval_jobs.append(("presat_surgery", name, ad, 2))

    log(f"Prepared {len(eval_jobs)} vLLM LoRA evaluations. Starting vLLM engine...")
    dataset = load_dataset_rows(Path("data/processed/kk_val_200.parquet"))

    from vllm import LLM

    llm = LLM(
        model=BASE_MODEL,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=32,
        max_model_len=2560,
        gpu_memory_utilization=0.92,
    )
    tokenizer = llm.get_tokenizer()
    stop_ids = resolve_stop_token_ids(tokenizer, stop_policy_for_template(PromptTemplate.QWEN_MATH))

    results: dict[str, dict[str, Any]] = {"swap_and_scale": {}, "presat_surgery": {}}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for idx, (suite, name, ad_dir, n_samp) in enumerate(eval_jobs, start=1):
        res = run_one_eval(llm, tokenizer, stop_ids, dataset, ad_dir, idx, name, n_samp, rollout_dir)
        results[suite][name] = res
        # Incremental checkpoint save after every eval
        payload = {
            "meta": {
                "base_model": BASE_MODEL,
                "dataset": "data/processed/kk_val_200.parquet",
                "temperature": 0.6,
                "top_p": 0.95,
                "max_tokens": 2048,
                "seed": 42,
                "elapsed_sec": round(time.time() - t_start, 1),
            },
            **results,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if args.upload_hf and (idx == 7 or idx == len(eval_jobs)):
            HfApi().upload_file(
                path_or_fileobj=str(out_path),
                path_in_repo=f"artifacts/{out_path.name}",
                repo_id=HF_REPO,
                repo_type="dataset",
                commit_message=f"Update {out_path.name} ({idx}/{len(eval_jobs)} evals)",
            )
            log(f"Uploaded artifacts/{out_path.name} ({idx}/{len(eval_jobs)}) to HF Hub.")

    log(f"Finished all {len(eval_jobs)} evals in {time.time() - t_start:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
