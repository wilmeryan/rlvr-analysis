"""Evaluate Base or any PEFT LoRA checkpoint on fixed 200-prompt val, full test, or perturbed K&K sets.

Supports:
- Full unbiased `pass@{1,2,4,8,16,32,64}` curves (`<= n_samples`) from a single vLLM run.
- Exact `prompt_token_ids` + `token_ids` saving on `sample_idx == 0` so Post 2 teacher-forced
  LoRA log-prob & activation probes never suffer BPE re-tokenization drift.
- Optional `eval.val_file` (e.g. `kk_val_perturbed.parquet`), `eval.max_tokens` (e.g. 4096 truncation
  check), and `eval.lora_mask` (`drop_attn`, `drop_mlp`, `drop_layers:L1-L2`, `keep_layers:L1-L2`)
  for zero-retraining surgical LoRA knockouts at full vLLM speed.
"""

from __future__ import annotations

import json
import tempfile
from collections import defaultdict
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig

from rlvr_analysis.data.templates import stop_strings_for_template
from rlvr_analysis.data.verifiers import compute_score
from rlvr_analysis.eval.failure_modes import tag_failure_mode
from rlvr_analysis.eval.step0_audit import pass_at_k
from rlvr_analysis.train.telemetry import create_masked_lora_adapter

PASS_K_GRID: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)


def compute_pass_at_k_curve(
    counts: list[tuple[int, int]],
    ks: tuple[int, ...] = PASS_K_GRID,
) -> dict[str, float]:
    """Compute mean unbiased `pass@k` across `(n_total, n_correct)` pairs for all valid `k <= n`."""
    if not counts:
        return {}
    min_n = min(n for n, _ in counts)
    curve: dict[str, float] = {}
    for k_val in ks:
        if k_val <= min_n:
            vals = [pass_at_k(n, c, k_val) for n, c in counts]
            curve[str(k_val)] = round(sum(vals) / len(vals), 4)
    return curve


def _resolve_eval_path(cfg: DictConfig) -> tuple[Path, str]:
    custom_val = cfg.eval.get("val_file")
    if custom_val is not None and str(custom_val).lower() != "none":
        p = Path(str(custom_val))
        return p, f"_{p.stem}"
    task = str(cfg.task.name)
    if bool(cfg.eval.get("full_math500", False)) or bool(cfg.eval.get("full_test", False)):
        full_file = cfg.task.get("full_val_file")
        if full_file is not None and str(full_file).lower() != "none":
            suffix = "_math500" if task == "math" else "_kk_full"
            return Path(str(full_file)), suffix
    return Path(cfg.task.val_file), ""


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    task = str(cfg.task.name)
    eval_path, split_suffix = _resolve_eval_path(cfg)
    df = pd.read_parquet(eval_path)
    prompts = df["prompt_text"].tolist()

    adapter_path = cfg.eval.adapter_path
    use_lora = adapter_path is not None and str(adapter_path).lower() != "none"
    lora_mask = cfg.eval.get("lora_mask")
    has_mask = use_lora and lora_mask is not None and str(lora_mask).lower() != "none"

    max_resp_tokens = (
        int(cfg.eval.max_tokens)
        if cfg.eval.get("max_tokens") is not None and str(cfg.eval.max_tokens).lower() != "none"
        else int(cfg.model.max_response_tokens)
    )
    tok_suffix = (
        f"_tok{max_resp_tokens}" if max_resp_tokens != int(cfg.model.max_response_tokens) else ""
    )
    mask_suffix = "_" + str(lora_mask).replace(":", "_").replace("-", "_") if has_mask else ""

    tmp_mask_ctx = tempfile.TemporaryDirectory(prefix="rlvr_lora_mask_") if has_mask else None
    try:
        effective_adapter_path = str(adapter_path) if use_lora else None
        mask_info = None
        if has_mask and tmp_mask_ctx is not None:
            masked_dir = Path(tmp_mask_ctx.name) / "masked_adapter"
            mask_info = create_masked_lora_adapter(
                Path(str(adapter_path)), masked_dir, str(lora_mask)
            )
            effective_adapter_path = str(masked_dir)

        llm = LLM(
            model=str(cfg.model.hf_path),
            dtype=str(cfg.model.dtype),
            enable_lora=use_lora,
            max_lora_rank=32 if use_lora else 1,
            gpu_memory_utilization=0.85,
            max_model_len=int(cfg.model.max_prompt_tokens) + max_resp_tokens,
        )
        lora_req = LoRARequest("eval_adapter", 1, str(effective_adapter_path)) if use_lora else None

        n_samples = int(cfg.eval.n_samples)
        k = min(int(cfg.eval.pass_k), n_samples) if n_samples > 1 else 1
        stop_strs, include_stop = stop_strings_for_template(str(cfg.task.template))
        sp = SamplingParams(
            n=n_samples,
            temperature=float(
                cfg.eval.pass_k_temperature if n_samples > 1 else cfg.eval.temperature
            ),
            top_p=1.0 if n_samples > 1 else float(cfg.eval.top_p),
            max_tokens=max_resp_tokens,
            stop=stop_strs,
            include_stop_str_in_output=include_stop,
        )

        outputs = llm.generate(prompts, sp, lora_request=lora_req)
    finally:
        if tmp_mask_ctx is not None:
            tmp_mask_ctx.cleanup()

    tag = (
        Path(str(adapter_path)).parent.name + "_" + Path(str(adapter_path)).name
        if use_lora
        else "base"
    )
    out_dir = (
        Path(cfg.runs_root)
        / "evals"
        / f"{task}_{tag}{mask_suffix}{split_suffix}{tok_suffix}_n{n_samples}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    bucket_scores: dict[str, list[float]] = defaultdict(list)
    bucket_counts: dict[str, list[tuple[int, int]]] = defaultdict(list)
    len_correct, len_incorrect = [], []
    mode_counts: dict[str, int] = defaultdict(int)
    rows_out: list[dict] = []
    save_token_ids = bool(cfg.eval.get("save_token_ids", True))

    for (_, row), out in zip(df.iterrows(), outputs, strict=True):
        info = row["extra_info"]
        gt = row["reward_model"]["ground_truth"]
        correct_n = 0
        prompt_tok_ids = list(getattr(out, "prompt_token_ids", []) or [])

        for s_idx, cand in enumerate(out.outputs):
            res = compute_score(task, cand.text, gt)
            score = res["score"]
            tok_len = len(cand.token_ids)
            mode = tag_failure_mode(
                cand.text,
                score,
                stop_reason=str(cand.finish_reason),
                completion_len=tok_len,
                max_tokens=max_resp_tokens,
            )
            if score >= 0.5:
                correct_n += 1
                len_correct.append(tok_len)
            else:
                len_incorrect.append(tok_len)
            if s_idx == 0:
                mode_counts[mode] += 1

            rec_out = {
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
            if save_token_ids and s_idx == 0:
                rec_out["prompt_token_ids"] = prompt_tok_ids
                rec_out["token_ids"] = list(cand.token_ids)
            rows_out.append(rec_out)

        n_gen = len(out.outputs)
        pk = pass_at_k(n_gen, correct_n, min(k, n_gen))
        diff_key = str(info["difficulty"])
        bucket_scores[diff_key].append(pk)
        bucket_scores["overall"].append(pk)
        bucket_counts[diff_key].append((n_gen, correct_n))
        bucket_counts["overall"].append((n_gen, correct_n))

    summary = {
        "task": task,
        "val_file": str(eval_path),
        "adapter": str(adapter_path),
        "lora_mask": str(lora_mask) if has_mask else None,
        "lora_mask_info": mask_info,
        "max_response_tokens": max_resp_tokens,
        "n_samples": n_samples,
        "pass_k": k,
        "accuracy_by_bucket": {
            b: round(sum(v) / len(v), 4) for b, v in sorted(bucket_scores.items())
        },
        "pass_at_k_curve": {
            b: compute_pass_at_k_curve(c_list) for b, c_list in sorted(bucket_counts.items())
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
