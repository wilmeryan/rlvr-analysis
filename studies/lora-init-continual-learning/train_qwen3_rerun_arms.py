#!/usr/bin/env python3
"""Rerun the direction-blocking arms unchanged (train_qwen3_clean.run_arm_seed) on the O-LoRA machine,
so every arm in the Section 3 figure comes from one GPU. Decided after seeing O-LoRA seeds 0-3 but
before any same-machine baseline beyond seed 0; all five seeds are kept whatever they show."""

import argparse
import json
from pathlib import Path

import torch
import train_qwen3_clean as base

ARMS = ("proj_random_k16", "full_a_proj_k16", "da_olora_k16", "proj_inputs_k16")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--facts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    args = p.parse_args()
    blob = json.loads(args.facts.read_text())
    tokenizer = base.AutoTokenizer.from_pretrained(args.model)
    model = base.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    model.eval()
    layers = base.wrap_model(model, rank=16, alpha=32)
    pristine = base.snapshot_weights(layers)
    out = json.loads(args.output.read_text()) if args.output.exists() else dict(
        model=args.model, steps=48, lr=2e-4, gpu=torch.cuda.get_device_name(), torch=torch.__version__, runs=[]
    )  # fmt: skip
    done = {(r["arm"], r["seed"]) for r in out["runs"]}
    for seed in args.seeds:
        for arm in args.arms:
            if (arm, seed) in done:
                continue
            out["runs"].append(
                base.run_arm_seed(
                    arm, seed, "varied", model, tokenizer, layers, pristine, blob["facts"], {}, blob["gsm40"],
                    steps=48, lr=2e-4, eval_gsm=True,
                )
            )  # fmt: skip
            args.output.write_text(json.dumps(out, indent=2) + "\n")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
