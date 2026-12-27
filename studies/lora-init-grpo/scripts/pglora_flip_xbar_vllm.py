#!/usr/bin/env python3
"""PG-LoRA follow-up evals (eval-only, one GPU). Matched decoupled-LR r=32 pair, kk_val_200, n=2.

T1  Does the skill in PG-LoRA's B A0 run through the mean input x_bar?
      a0_noxbar    B_t A0 (I - xh xh^T)
      a0_xbaronly  B_t A0 xh xh^T
      a0_ctrl      B_t A0 (I - u u^T), u = random unit vector in rowspace(A0), orthogonal to x_bar
      full_noxbar  B_t A_t (I - xh xh^T)
T2  When does the flip appear? a0_only / da_only at Steps 50..250 for both inits.

Reading fixed before running: x_bar matters specifically if a0_noxbar falls at least 10 pp further
below a0_only than a0_ctrl does. Otherwise T1 does not support "the skill runs through x_bar".
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
from dotenv import load_dotenv
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fable_pass_c_vllm import (
    BASE_MODEL,
    LORA_KEY_RE,
    STREAM_REP,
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

PG = "post2_kk_r32_pglora1p0_revloraplus_adamw_s1"
PG500 = "post2_kk_r32_pglora1p0_revloraplus_adamw_cont400_s1"  # local step 100 = global 500
RND = "post2_kk_r32_kaiming_revloraplus_adamw_s1"

# (name, run, local step, step-0 run, mode), in priority order
PLAN: list[tuple[str, str, int, str, str]] = [
    ("pg_st200_a0_only", PG, 200, PG, "a0_only"),
    ("pg_st200_a0_noxbar", PG, 200, PG, "a0_noxbar"),
    ("pg_st200_a0_ctrl", PG, 200, PG, "a0_ctrl"),
    ("pg_st200_a0_xbaronly", PG, 200, PG, "a0_xbaronly"),
    ("pg_st200_full", PG, 200, PG, "full"),
    ("pg_st200_full_noxbar", PG, 200, PG, "full_noxbar"),
    ("pg_st100_a0_only", PG, 100, PG, "a0_only"),
    ("pg_st100_da_only", PG, 100, PG, "da_only"),
    ("rnd_st100_a0_only", RND, 100, RND, "a0_only"),
    ("rnd_st100_da_only", RND, 100, RND, "da_only"),
    ("pg_st250_a0_only", PG, 250, PG, "a0_only"),
    ("pg_st250_da_only", PG, 250, PG, "da_only"),
    ("rnd_st250_a0_only", RND, 250, RND, "a0_only"),
    ("rnd_st250_da_only", RND, 250, RND, "da_only"),
    ("pg_st150_a0_only", PG, 150, PG, "a0_only"),
    ("pg_st150_da_only", PG, 150, PG, "da_only"),
    ("rnd_st150_a0_only", RND, 150, RND, "a0_only"),
    ("rnd_st150_da_only", RND, 150, RND, "da_only"),
    ("pg_st200_da_only", PG, 200, PG, "da_only"),
    ("rnd_st200_a0_only", RND, 200, RND, "a0_only"),
    ("rnd_st200_da_only", RND, 200, RND, "da_only"),
    ("pg_st500_a0_noxbar", PG500, 100, PG, "a0_noxbar"),
    ("pg_st500_a0_ctrl", PG500, 100, PG, "a0_ctrl"),
    ("pg_st50_a0_only", PG, 50, PG, "a0_only"),
    ("pg_st50_da_only", PG, 50, PG, "da_only"),
    ("rnd_st50_a0_only", RND, 50, RND, "a0_only"),
    ("rnd_st50_da_only", RND, 50, RND, "da_only"),
]


def load_fp32(d: Path) -> dict[str, torch.Tensor]:
    return {k: v.float() for k, v in load_file(str(d / "adapter_model.safetensors")).items()}


def build(
    src: Path, step0: Path, mode: str, xbar: dict[str, torch.Tensor], dst: Path
) -> tuple[Path, dict[str, float]]:
    """Write the edited adapter; return its directory and geometry stats (medians over matrices)."""
    sd_t, sd_0 = load_fp32(src), load_fp32(step0)
    out: dict[str, torch.Tensor] = {}
    stats: dict[str, list[float]] = {"cos_A_A0": [], "xbar_capture": [], "removed_frac_A0": []}
    gen = torch.Generator().manual_seed(42)
    n_a = 0
    for k in sorted(sd_t):
        v = sd_t[k]
        m = LORA_KEY_RE.search(k)
        if m is None:
            raise ValueError(f"unexpected adapter key {k}")
        if m.group(3) == "B":
            if float(sd_0[k].abs().max()) != 0.0:
                raise ValueError(f"B_0 != 0 for {k}: wrong Step-0 checkpoint")
            out[k] = v.clone()
            continue
        n_a += 1
        a0 = sd_0[k]
        xb = xbar[f"L{int(m.group(1))}.{STREAM_REP[m.group(2)]}"].float()
        xh = xb / xb.norm()
        q, _ = torch.linalg.qr(a0.T)  # (d_in, r) orthonormal basis of rowspace(A0)
        px = q.T @ xh
        z = torch.randn(px.shape[0], generator=gen)
        z -= (z @ px) / (px @ px) * px  # u = q z lies in rowspace(A0) and is orthogonal to x_bar
        u = q @ (z / z.norm())
        stats["cos_A_A0"].append(float((v * a0).sum() / (v.norm() * a0.norm())))
        stats["xbar_capture"].append(float(px.norm()))
        d = u if mode == "a0_ctrl" else xh
        stats["removed_frac_A0"].append(float((a0 @ d).square().sum() / a0.square().sum()))
        if mode == "full":
            out[k] = v.clone()
        elif mode == "a0_only":
            out[k] = a0.clone()
        elif mode == "da_only":
            out[k] = v - a0
        elif mode in ("a0_noxbar", "a0_ctrl"):
            out[k] = a0 - torch.outer(a0 @ d, d)
        elif mode == "a0_xbaronly":
            out[k] = torch.outer(a0 @ xh, xh)
        elif mode == "full_noxbar":
            out[k] = v - torch.outer(v @ xh, xh)
        else:
            raise ValueError(mode)
    if n_a != 252:
        raise ValueError(f"expected 252 A matrices, got {n_a}")
    geo = {f"{s}_median": round(statistics.median(x), 4) for s, x in stats.items()}
    geo |= {f"{s}_min": round(min(x), 4) for s, x in stats.items()}
    return write_synthetic_adapter(dst, src / "adapter_config.json", out), geo


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tensors", default="artifacts/fable_pass_c_tensors.pt")
    p.add_argument("--out", default="artifacts/pglora_flip_xbar_vllm.json")
    p.add_argument("--rollout-dir", default="artifacts/pglora_flip_xbar_rollouts")
    p.add_argument("--cache", default="/tmp/pgx_ckpts")
    p.add_argument("--work", default="/tmp/pgx_synth")
    p.add_argument("--build-only", nargs="*", default=None, help="build these evals on CPU, then exit")
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--upload", action="store_true")
    args = p.parse_args()
    load_dotenv()

    out_path = Path(args.out)
    results: dict[str, Any] = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if out_path.is_file()
        else {"meta": {"base_model": BASE_MODEL, "seed": 42, "reading": __doc__}, "evals": {}, "geometry": {}}
    )
    xbar = torch.load(args.tensors, map_location="cpu", weights_only=True)["xbar_all36"]
    names = args.build_only
    todo = [x for x in PLAN if (x[0] in names if names is not None else x[0] not in results["evals"])]
    dirs: dict[str, Path] = {}
    for name, run, step, run0, mode in todo:
        src = fetch_checkpoint_dir(run, step, Path(args.cache))
        s0 = fetch_checkpoint_dir(run0, 0, Path(args.cache))
        dirs[name], geo = build(src, s0, mode, xbar, Path(args.work) / name)
        results["geometry"][name] = geo
        log(f"built {name}: {geo}")
    if names is not None or not todo:
        return

    from transformers import AutoTokenizer
    from vllm import LLM

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    stop_ids = resolve_stop_token_ids(tok, stop_policy_for_template(PromptTemplate.QWEN_MATH))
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
    t0 = time.time()
    for idx, (name, *_rest) in enumerate(todo, 1):
        results["evals"][name] = run_one_eval(
            llm, tok, stop_ids, kk_val, TaskName.KK, dirs[name], idx, name, args.n, 2048, Path(args.rollout_dir)
        )
        save_and_upload(out_path, results, args.upload)
    log(f"=== DONE in {time.time() - t0:.0f}s ===")


if __name__ == "__main__":
    main()
