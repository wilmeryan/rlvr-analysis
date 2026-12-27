#!/usr/bin/env python3
"""Adapter-scale check before collapse: does the best LoRA scale move before accuracy does?

Post 2 shows collapsed K&K adapters recover when scaled down (r=1 Step 250: 6.3% at 1.0x,
81.1% at 0.5x), but that edit was only tried after accuracy had dropped. This script scores
saved checkpoints from *before* each collapse at three scales (B multiplied by gamma):

    W = acc(0.7x) - acc(1.0x)   "already past the best scale"
    H = acc(1.3x) - acc(1.0x)   "headroom left before the cliff"

Free baseline it has to beat (training logs, no GPU): the 5-step mean gradient norm roughly
doubles 5-15 steps before reward falls in every collapse run below. "Quiet" checkpoints are
the ones saved before that rise.

Pass/fail rule, fixed before running (kk_val_200, T=0.6, 2048 tokens, avg@2 = 400 rollouts,
so one accuracy has SE ~2 points and a difference ~3):
  PASS  at >= 3 of the 5 quiet pre-collapse checkpoints, W >= +6 points, or H is at least
        10 points below the lowest H among the healthy controls; and no healthy control
        shows W >= +6.
  FAIL  quiet checkpoints look like the controls. Then collapse is a cliff with no functional
        warning ahead of the gradient norm, and only the after-the-fact rescue stands.
Tier 3 (already falling) is descriptive only: it tests whether scaling down rescues runs
other than post1 r=1 / r=32.

Run order is tier 1 -> 2 -> 3 so a time limit still leaves the decisive part. Results are
saved (and optionally uploaded) after every eval; rerunning skips finished evals.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fable_pass_c_vllm import (
    BASE_MODEL,
    destroy_llm,
    fetch_checkpoint_dir,
    log,
    run_one_eval,
    save_and_upload,
    write_synthetic_adapter,
)

from rlvr_analysis.constants import PromptTemplate, TaskName
from rlvr_analysis.data.templates import stop_policy_for_template
from rlvr_analysis.eval.sampling import resolve_stop_token_ids
from rlvr_analysis.schemas import load_dataset_rows

PATHDECAY = "post2_kk_r32_pathdecay_s1"  # train reward 0.87 -> 0.10 over steps 206-215
CONT250 = "post2_kk_r32_pglora0p1_cont250_s1"  # reward 0.92 -> 0.35 over steps 21-45
SPECCAP = "post2_kk_r32_speccap_s1"  # reward 0.90 -> 0.71 at step 181, dips to 0.32, recovers
GEORA = "post2_kk_r32_geora_s1"  # val 81.5% at 225 -> 55.0% at 250
HEALTHY_REV = "post2_kk_r32_pglora1p0_revloraplus_adamw_s1"  # 93.0% at 250, >= 90% for 150 more
HEALTHY_PG = "post2_kk_r32_pglora0p1_s1"  # 93.5% at 250; its continuation is CONT250

# (tier, role, run, step). "quiet" = saved before the gradient norm starts rising.
CHECKPOINTS: list[tuple[int, str, str, int]] = [
    (1, "quiet", PATHDECAY, 200),
    (1, "quiet", CONT250, 10),
    (1, "quiet", SPECCAP, 170),
    (1, "quiet", PATHDECAY, 180),
    (1, "quiet", CONT250, 0),
    (1, "grad_rising", CONT250, 20),
    (2, "healthy", HEALTHY_REV, 250),
    (2, "healthy", HEALTHY_REV, 200),
    (2, "healthy", HEALTHY_PG, 200),
    (3, "falling", PATHDECAY, 220),
    (3, "falling", CONT250, 40),
    (3, "falling", SPECCAP, 220),
    (3, "falling", GEORA, 250),
]
SCALES_BY_ROLE = {"falling": (0.5, 0.7, 1.0)}
W_THRESHOLD = 0.06
H_MARGIN = 0.10


def scale_tag(gamma: float) -> str:
    return f"{gamma:.2f}".rstrip("0").rstrip(".").replace(".", "p")


def eval_name(run: str, step: int, gamma: float) -> str:
    return f"{run}__st{step}__x{scale_tag(gamma)}"


def build_scale_adapter(src_dir: Path, gamma: float, dst_dir: Path) -> Path:
    """Scale the whole adapter by multiplying every lora_B by gamma (lora_A untouched)."""
    if gamma == 1.0:
        return src_dir
    sd = {k: v.float() for k, v in load_file(str(src_dir / "adapter_model.safetensors")).items()}
    if not any(".lora_B." in k for k in sd):
        raise ValueError(f"No lora_B tensors in {src_dir}")
    out = {k: (v * gamma if ".lora_B." in k else v.clone()) for k, v in sd.items()}
    return write_synthetic_adapter(dst_dir, src_dir / "adapter_config.json", out)


def build_plan(tiers: set[int], scales: tuple[float, ...]) -> list[dict[str, Any]]:
    plan = []
    for tier, role, run, step in CHECKPOINTS:
        if tier not in tiers:
            continue
        for gamma in SCALES_BY_ROLE.get(role, scales):
            plan.append(
                {
                    "tier": tier,
                    "role": role,
                    "run": run,
                    "step": step,
                    "gamma": gamma,
                    "name": eval_name(run, step, gamma),
                }
            )
    return plan


def summarize(results: dict[str, Any]) -> dict[str, Any]:
    """Per-checkpoint W and H, then the pre-registered verdict (None until enough data)."""
    by_ckpt: dict[tuple[str, int], dict[str, Any]] = {}
    for ev in results["evals"].values():
        entry = by_ckpt.setdefault((ev["run"], ev["step"]), {"role": ev["role"], "acc": {}})
        entry["acc"][ev["gamma"]] = ev["overall"]["acc"]
    rows = []
    for (run, step), entry in sorted(by_ckpt.items(), key=lambda kv: (kv[1]["role"], kv[0])):
        acc = entry["acc"]
        base = acc.get(1.0)
        rows.append(
            {
                "run": run,
                "step": step,
                "role": entry["role"],
                "acc": {scale_tag(g): a for g, a in sorted(acc.items())},
                "W": round(acc[0.7] - base, 4) if base is not None and 0.7 in acc else None,
                "H": round(acc[1.3] - base, 4) if base is not None and 1.3 in acc else None,
            }
        )
    quiet = [r for r in rows if r["role"] == "quiet" and r["W"] is not None and r["H"] is not None]
    healthy = [
        r for r in rows if r["role"] == "healthy" and r["W"] is not None and r["H"] is not None
    ]
    verdict = None
    if len(quiet) == 5 and len(healthy) == 3:
        h_floor = min(r["H"] for r in healthy)
        hits = sum(1 for r in quiet if r["W"] >= W_THRESHOLD or r["H"] <= h_floor - H_MARGIN)
        false_alarms = sum(1 for r in healthy if r["W"] >= W_THRESHOLD)
        verdict = {
            "quiet_hits": hits,
            "healthy_false_alarms": false_alarms,
            "healthy_H_floor": h_floor,
            "pass": hits >= 3 and false_alarms == 0,
        }
    return {"rows": rows, "verdict": verdict}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="artifacts/scale_headroom_vllm.json")
    parser.add_argument("--work-dir", default="runs/scale_headroom")
    parser.add_argument("--rollout-dir", default="artifacts/scale_headroom_rollouts")
    parser.add_argument("--tiers", default="1,2,3")
    parser.add_argument("--scales", default="1.0,0.7,1.3")
    parser.add_argument("--n-samples", type=int, default=2)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and exit (no GPU).")
    args = parser.parse_args()

    tiers = {int(t) for t in args.tiers.split(",")}
    scales = tuple(float(s) for s in args.scales.split(","))
    plan = build_plan(tiers, scales)

    out_path = Path(args.out)
    results: dict[str, Any] = {"meta": {}, "evals": {}, "summary": {}}
    if out_path.is_file():
        results = json.loads(out_path.read_text(encoding="utf-8"))
    todo = [p for p in plan if p["name"] not in results["evals"]]

    if args.dry_run:
        for p in plan:
            done = "done" if p["name"] in results["evals"] else "todo"
            print(f"tier {p['tier']} {p['role']:11s} {p['name']}  [{done}]")
        print(f"{len(todo)} of {len(plan)} evals to run, avg@{args.n_samples}")
        return

    load_dotenv(".env")
    t_all = time.time()
    work_dir = Path(args.work_dir)
    rollout_dir = Path(args.rollout_dir)
    rollout_dir.mkdir(parents=True, exist_ok=True)
    results["meta"] = {
        "base_model": BASE_MODEL,
        "dataset": "data/processed/kk_val_200.parquet",
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": 2048,
        "seed": 42,
        "n_samples": args.n_samples,
        "scale_rule": "lora_B *= gamma",
    }
    if not todo:
        results["summary"] = summarize(results)
        save_and_upload(out_path, results, args.upload)
        log("Nothing to run; summary refreshed.")
        return

    log(f"Fetching checkpoints and building {len(todo)} scaled adapters...")
    for p in todo:
        src = fetch_checkpoint_dir(p["run"], p["step"], work_dir / "ckpts")
        p["adapter_dir"] = build_scale_adapter(src, p["gamma"], work_dir / "synth" / p["name"])

    from vllm import LLM

    kk_val = load_dataset_rows(Path("data/processed/kk_val_200.parquet"))
    llm = LLM(
        model=BASE_MODEL,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=32,
        max_model_len=2560,
        gpu_memory_utilization=0.92,
        trust_remote_code=False,
    )
    tokenizer = llm.get_tokenizer()
    stop_ids = resolve_stop_token_ids(tokenizer, stop_policy_for_template(PromptTemplate.QWEN_MATH))

    for idx, p in enumerate(todo, 1):
        res = run_one_eval(
            llm,
            tokenizer,
            stop_ids,
            kk_val,
            TaskName.KK,
            p["adapter_dir"],
            idx,
            p["name"],
            args.n_samples,
            2048,
            rollout_dir,
        )
        res.update({k: p[k] for k in ("tier", "role", "run", "step", "gamma")})
        results["evals"][p["name"]] = res
        results["summary"] = summarize(results)
        results["meta"]["elapsed_sec"] = round(time.time() - t_all, 1)
        save_and_upload(out_path, results, args.upload)
    destroy_llm(llm)

    for row in results["summary"]["rows"]:
        log(
            f"{row['role']:11s} {row['run']} st{row['step']}: acc={row['acc']} W={row['W']} H={row['H']}"
        )
    log(f"Verdict: {results['summary']['verdict']}")
    log(f"=== scale_headroom COMPLETE in {time.time() - t_all:.1f}s ===")


if __name__ == "__main__":
    main()
