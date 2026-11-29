"""10-minute Step-0 Template Audit on Qwen3-8B-Base before any RL training.

Tests `no_template`, `qwen_math`, and `r1_think` on 200 MATH + 200 K&K prompts
(pass@1, pass@8, parse_failure_rate, avg_len) and dumps 15 sampled rollouts/task
into `runs/step0_audit/manual_check.md` for Gate 1 manual grading inspection.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict

import hydra
import pandas as pd
from omegaconf import DictConfig

from rlvr_analysis.config import (
    CONFIGS_DIR,
    HF_KK_REPO,
    HF_MATH500_REPO,
    EnvSettings,
    PromptTemplate,
    TaskName,
    WorkspacePaths,
    get_logger,
)
from rlvr_analysis.data.templates import VALID_TEMPLATES, render_prompt, stop_strings_for_template
from rlvr_analysis.data.verifiers import compute_score
from rlvr_analysis.eval.failure_modes import tag_failure_mode

logger = get_logger(__name__)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _load_eval_questions(task: TaskName, ws: WorkspacePaths) -> list[dict]:
    def _df_items(df: pd.DataFrame) -> list[dict]:
        return [
            {
                "prompt_id": row["extra_info"]["prompt_id"],
                "question": row["extra_info"]["question"],
                "difficulty": row["extra_info"]["difficulty"],
                "ground_truth": row["reward_model"]["ground_truth"],
            }
            for _, row in df.iterrows()
        ]

    if task is TaskName.MATH:
        if ws.math_val_200_file.exists():
            return _df_items(pd.read_parquet(ws.math_val_200_file))
        from datasets import load_dataset

        from rlvr_analysis.data.build_math import level_to_bucket, stratify_math_500
        from rlvr_analysis.data.verifiers import extract_last_boxed

        ds = list(load_dataset(HF_MATH500_REPO, split="test"))
        sampled = stratify_math_500(ds, {"easy_l1_2": 50, "med_l3_4": 75, "hard_l5": 75}, seed=42)
        return [
            {
                "prompt_id": f"math_audit_{i:04d}",
                "question": str(r["problem"]).strip(),
                "difficulty": level_to_bucket(r.get("level", 3)),
                "ground_truth": str(
                    r.get("answer") or extract_last_boxed(str(r.get("solution", ""))) or ""
                ),
            }
            for i, r in enumerate(sampled)
        ]

    if ws.kk_val_200_file.exists():
        items = _df_items(pd.read_parquet(ws.kk_val_200_file))
        if ws.kk_test_full_file.exists():
            full_df = pd.read_parquet(ws.kk_test_full_file)
            n8_df = full_df[full_df["extra_info"].apply(lambda x: x.get("difficulty") == "n=8_ood")]
            items.extend(_df_items(n8_df.head(25)))
        return items

    from rlvr_analysis.data.build_kk import build_kk_split, format_hf_kk_rows, sample_hf_kk_by_n

    audit_counts = {3: 50, 4: 50, 5: 25, 6: 25, 7: 50, 8: 25}
    try:
        from datasets import load_dataset

        test_ds = load_dataset(HF_KK_REPO, "test")
        recs = sample_hf_kk_by_n(test_ds, counts_by_n=audit_counts, seed=9000)
        df = format_hf_kk_rows(
            recs, template=PromptTemplate.NO_TEMPLATE, use_one_shot_n2=False, split="audit"
        )
    except Exception:
        df, _ = build_kk_split(
            counts_by_n=audit_counts,
            seed=9000,
            template=PromptTemplate.NO_TEMPLATE,
            use_one_shot_n2=False,
            split="audit",
        )
    return _df_items(df)


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name="config")
def main(cfg: DictConfig) -> None:
    EnvSettings().apply_runtime_env(create_cache_dirs=True)
    from vllm import LLM, SamplingParams

    ws = WorkspacePaths.from_config(cfg)
    out_dir = ws.step0_audit_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    llm = LLM(
        model=str(cfg.model.hf_path),
        dtype=str(cfg.model.dtype),
        gpu_memory_utilization=0.85,
        max_model_len=int(cfg.model.max_prompt_tokens) + int(cfg.model.max_response_tokens),
    )

    summary_rows: list[dict] = []
    manual_md = ["# Gate 1 Manual Verifier Audit (15 Rollouts / Task)\n"]

    for task in (TaskName.MATH, TaskName.KK):
        items = _load_eval_questions(task, ws)
        variants: list[tuple[PromptTemplate, bool]] = [(tpl, False) for tpl in VALID_TEMPLATES]
        if task is TaskName.KK:
            variants.extend(
                [(tpl, True) for tpl in (PromptTemplate.NO_TEMPLATE, PromptTemplate.QWEN_MATH)]
            )

        best_variant: dict | None = None
        best_rollouts: list[dict] = []

        for template, one_shot in variants:
            stop_strs, include_stop = stop_strings_for_template(template)
            sp_p1 = SamplingParams(
                n=1,
                temperature=0.6,
                top_p=0.95,
                max_tokens=int(cfg.model.max_response_tokens),
                stop=stop_strs,
                include_stop_str_in_output=include_stop,
            )
            sp_p8 = SamplingParams(
                n=8,
                temperature=1.0,
                top_p=1.0,
                max_tokens=int(cfg.model.max_response_tokens),
                stop=stop_strs,
                include_stop_str_in_output=include_stop,
            )
            prompts = [
                render_prompt(
                    it["question"], task=task, template=template, use_one_shot_n2=one_shot
                )
                for it in items
            ]
            out_p1 = llm.generate(prompts, sp_p1)
            out_p8 = llm.generate(prompts, sp_p8)

            p1_core, parse_fails_core, lens_core, p8_core = [], [], [], []
            bucket_p1: dict[str, list[float]] = defaultdict(list)
            bucket_p8: dict[str, list[float]] = defaultdict(list)
            logged: list[dict] = []
            for item, o1, o8 in zip(items, out_p1, out_p8, strict=True):
                cand1 = o1.outputs[0]
                res1 = compute_score(task.value, cand1.text, item["ground_truth"])
                c8 = sum(
                    1
                    for cand in o8.outputs
                    if compute_score(task.value, cand.text, item["ground_truth"])["score"] >= 0.5
                )
                p8_val = pass_at_k(len(o8.outputs), c8, 8)
                diff = str(item["difficulty"])
                bucket_p1[diff].append(res1["score"])
                bucket_p8[diff].append(p8_val)

                if diff != "n=8_ood":
                    p1_core.append(res1["score"])
                    parse_fails_core.append(0.0 if res1["parse_ok"] else 1.0)
                    lens_core.append(len(cand1.token_ids))
                    p8_core.append(p8_val)

                logged.append(
                    {
                        "prompt_id": item["prompt_id"],
                        "difficulty": diff,
                        "ground_truth": item["ground_truth"],
                        "completion": cand1.text,
                        "score": res1["score"],
                        "parse_ok": bool(res1["parse_ok"]),
                        "len": len(cand1.token_ids),
                        "failure_mode": tag_failure_mode(
                            cand1.text,
                            res1["score"],
                            stop_reason=str(cand1.finish_reason),
                            completion_len=len(cand1.token_ids),
                            max_tokens=int(cfg.model.max_response_tokens),
                        ),
                    }
                )

            row = {
                "task": task.value,
                "template": template.value,
                "one_shot_n2": one_shot,
                "pass@1": round(sum(p1_core) / len(p1_core), 4),
                "pass@8": round(sum(p8_core) / len(p8_core), 4),
                "parse_fail_rate": round(sum(parse_fails_core) / len(parse_fails_core), 4),
                "avg_len": round(sum(lens_core) / len(lens_core), 1),
                "pass@1_by_bucket": {
                    b: round(sum(v) / len(v), 4) for b, v in sorted(bucket_p1.items())
                },
                "pass@8_by_bucket": {
                    b: round(sum(v) / len(v), 4) for b, v in sorted(bucket_p8.items())
                },
            }
            summary_rows.append(row)
            logger.info("Variant summary: %s", row)

            if row["parse_fail_rate"] < 0.15 and (
                best_variant is None or row["pass@8"] > best_variant["pass@8"]
            ):
                best_variant = row
                best_rollouts = logged

        manual_md.append(f"\n## Task: `{task}` (Best eligible: {best_variant})\n")
        for sample in best_rollouts[:15]:
            manual_md.append(
                f"### {sample['prompt_id']} ({sample['difficulty']}) | "
                f"score={sample['score']} | parse_ok={sample['parse_ok']} | mode={sample['failure_mode']}\n"
                f"- **Ground truth:** `{sample['ground_truth']}`\n"
                f"```text\n{sample['completion'][:1200]}\n```\n"
            )

    (out_dir / "summary.json").write_text(
        json.dumps(summary_rows, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "manual_check.md").write_text("\n".join(manual_md), encoding="utf-8")
    logger.info("Saved summary & manual check -> %s", out_dir)


if __name__ == "__main__":
    main()
