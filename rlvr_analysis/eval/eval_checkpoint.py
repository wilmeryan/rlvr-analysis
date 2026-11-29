"""Evaluate Base or any PEFT LoRA checkpoint on fixed 200-prompt val (or full MATH-500).

Logs per-prompt JSONL with `failure_mode`, `len_correct`, `len_incorrect`, and bucketed pass@1 / pass@k.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig

from rlvr_analysis.data.verifiers import compute_score
from rlvr_analysis.eval.failure_modes import tag_failure_mode
from rlvr_analysis.eval.step0_audit import pass_at_k


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    from vllm import LLM, SamplingParams  # ty: ignore[import-not-found]
    from vllm.lora.request import LoRARequest  # ty: ignore[import-not-found]

    task = str(cfg.task.name)
    eval_path = (
        Path(cfg.task.full_val_file)
        if (task == "math" and bool(cfg.eval.full_math500))
        else Path(cfg.task.val_file)
    )
    df = pd.read_parquet(eval_path)
    prompts = df["prompt_text"].tolist()

    adapter_path = cfg.eval.adapter_path
    use_lora = adapter_path is not None and str(adapter_path).lower() != "none"

    llm = LLM(
        model=str(cfg.model.hf_path),
        dtype=str(cfg.model.dtype),
        enable_lora=use_lora,
        max_lora_rank=32 if use_lora else 1,
        gpu_memory_utilization=0.85,
        max_model_len=int(cfg.model.max_prompt_tokens) + int(cfg.model.max_response_tokens),
    )
    lora_req = LoRARequest("eval_adapter", 1, str(adapter_path)) if use_lora else None

    k = int(cfg.eval.pass_k) if int(cfg.eval.n_samples) > 1 else 1
    sp = SamplingParams(
        n=int(cfg.eval.n_samples),
        temperature=float(cfg.eval.pass_k_temperature if k > 1 else cfg.eval.temperature),
        top_p=1.0 if k > 1 else float(cfg.eval.top_p),
        max_tokens=int(cfg.model.max_response_tokens),
    )

    outputs = llm.generate(prompts, sp, lora_request=lora_req)

    tag = Path(adapter_path).parent.name + "_" + Path(adapter_path).name if use_lora else "base"
    out_dir = Path(cfg.runs_root) / "evals" / f"{task}_{tag}_n{cfg.eval.n_samples}"
    out_dir.mkdir(parents=True, exist_ok=True)

    bucket_scores: dict[str, list[float]] = defaultdict(list)
    len_correct, len_incorrect = [], []
    mode_counts: dict[str, int] = defaultdict(int)
    rows_out: list[dict] = []

    for (_, row), out in zip(df.iterrows(), outputs, strict=True):
        info = row["extra_info"]
        gt = row["reward_model"]["ground_truth"]
        correct_n = 0
        for s_idx, cand in enumerate(out.outputs):
            res = compute_score(task, cand.text, gt)
            score = res["score"]
            tok_len = len(cand.token_ids)
            mode = tag_failure_mode(
                cand.text,
                score,
                stop_reason=str(cand.finish_reason),
                completion_len=tok_len,
                max_tokens=int(cfg.model.max_response_tokens),
            )
            if score >= 0.5:
                correct_n += 1
                len_correct.append(tok_len)
            else:
                len_incorrect.append(tok_len)
            if s_idx == 0:
                mode_counts[mode] += 1
            rows_out.append(
                {
                    "prompt_id": info["prompt_id"],
                    "difficulty": info["difficulty"],
                    "sample_idx": s_idx,
                    "completion": cand.text,
                    "reward": score,
                    "parse_ok": bool(res["parse_ok"]),
                    "completion_len": tok_len,
                    "stop_reason": str(cand.finish_reason),
                    "failure_mode": mode,
                }
            )
        pk = pass_at_k(len(out.outputs), correct_n, min(k, len(out.outputs)))
        bucket_scores[info["difficulty"]].append(pk)
        bucket_scores["overall"].append(pk)

    summary = {
        "task": task,
        "adapter": str(adapter_path),
        "n_samples": int(cfg.eval.n_samples),
        "pass_k": k,
        "accuracy_by_bucket": {
            b: round(sum(v) / len(v), 4) for b, v in sorted(bucket_scores.items())
        },
        "len_correct": round(sum(len_correct) / len(len_correct), 1) if len_correct else None,
        "len_incorrect": (
            round(sum(len_incorrect) / len(len_incorrect), 1) if len_incorrect else None
        ),
        "failure_modes": dict(mode_counts),
    }

    with (out_dir / "rollouts.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows_out:
            fh.write(json.dumps(r) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[eval_checkpoint] {json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
