"""10-minute Step-0 Template Audit on Qwen3-8B-Base before any RL training.

Tests `no_template`, `qwen_math`, and `r1_think` on 200 MATH + 200 K&K prompts
(pass@1, pass@8, parse_failure_rate, avg_len) and dumps 15 sampled rollouts/task
into `runs/step0_audit/manual_check.md` for Gate 1 manual grading inspection.
"""

from __future__ import annotations

import math
from collections import defaultdict

import hydra
from omegaconf import DictConfig

from rlvr_analysis.config import EnvSettings, WorkspacePaths, get_logger
from rlvr_analysis.constants import (
    CONFIGS_DIR,
    DEFAULT_MATH_LEVEL,
    HF_KK_REPO,
    HF_MATH500_REPO,
    HF_TEST_SPLIT,
    HYDRA_CONFIG_NAME,
    KK_AUDIT_COUNTS_BY_N,
    KK_AUDIT_HELD_OUT_COUNT,
    KK_AUDIT_HELD_OUT_N,
    KK_AUDIT_SEED,
    MATH_AUDIT_STRATA,
    MATH_VAL_SEED,
    TEXT_ENCODING,
    DataSplit,
    PromptTemplate,
    TaskName,
    kk_difficulty_label,
)
from rlvr_analysis.data.templates import VALID_TEMPLATES, render_prompt, stop_policy_for_template
from rlvr_analysis.data.verifiers import verify_completion
from rlvr_analysis.eval.failure_modes import tag_failure_mode
from rlvr_analysis.eval.sampling import (
    assert_no_mid_sequence_stop_tokens,
    build_sampling_params,
    resolve_stop_token_ids,
)
from rlvr_analysis.io_utils import write_json
from rlvr_analysis.schemas import (
    AuditRollout,
    AuditVariantSummary,
    EvalQuestion,
    dataset_rows_from_frame,
    load_dataset_rows,
)

logger = get_logger(__name__)

# The n=8 bucket is reported per-bucket but excluded from the headline (core) audit averages.
_HELD_OUT_DIFFICULTY = kk_difficulty_label(KK_AUDIT_HELD_OUT_N)
_MAX_PARSE_FAIL_RATE = 0.15
_MANUAL_CHECK_ROLLOUTS = 15
_MANUAL_CHECK_PREVIEW_CHARS = 1200
_PASS_K = 8
_VLLM_GPU_MEMORY_UTILIZATION = 0.85


def _mean(values: list[float] | list[int]) -> float:
    return sum(values) / len(values)


def _bucket_means(by_bucket: dict[str, list[float]]) -> dict[str, float]:
    return {bucket: _mean(vals) for bucket, vals in sorted(by_bucket.items())}


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _load_eval_questions(task: TaskName, ws: WorkspacePaths) -> list[EvalQuestion]:
    if task is TaskName.MATH:
        if ws.math_val_200_file.exists():
            rows = load_dataset_rows(ws.math_val_200_file)
            return [EvalQuestion.from_dataset_row(row) for row in rows]
        from datasets import load_dataset

        from rlvr_analysis.data.build_math import (
            MathRecordKey,
            level_to_bucket,
            stratify_math_500,
        )
        from rlvr_analysis.data.verifiers import extract_last_boxed

        ds = list(load_dataset(HF_MATH500_REPO, split=HF_TEST_SPLIT))
        sampled = stratify_math_500(ds, MATH_AUDIT_STRATA, seed=MATH_VAL_SEED)
        return [
            EvalQuestion(
                prompt_id=f"math_audit_{i:04d}",
                question=str(r[MathRecordKey.PROBLEM]).strip(),
                difficulty=level_to_bucket(r.get(MathRecordKey.LEVEL, DEFAULT_MATH_LEVEL)).value,
                ground_truth=str(
                    r.get(MathRecordKey.ANSWER)
                    or extract_last_boxed(str(r.get(MathRecordKey.SOLUTION, "")))
                    or ""
                ),
            )
            for i, r in enumerate(sampled)
        ]

    if ws.kk_val_200_file.exists():
        rows = load_dataset_rows(ws.kk_val_200_file)
        if ws.kk_test_full_file.exists():
            held_out = [
                row
                for row in load_dataset_rows(ws.kk_test_full_file)
                if row.extra_info.difficulty == _HELD_OUT_DIFFICULTY
            ]
            rows.extend(held_out[:KK_AUDIT_HELD_OUT_COUNT])
        return [EvalQuestion.from_dataset_row(row) for row in rows]

    from datasets import load_dataset

    from rlvr_analysis.data.build_kk import format_hf_kk_rows, sample_hf_kk_by_n

    try:
        test_ds = load_dataset(HF_KK_REPO, HF_TEST_SPLIT)
        recs = sample_hf_kk_by_n(test_ds, counts_by_n=KK_AUDIT_COUNTS_BY_N, seed=KK_AUDIT_SEED)
        df = format_hf_kk_rows(
            recs,
            template=PromptTemplate.NO_TEMPLATE,
            use_one_shot_n2=False,
            split=DataSplit.AUDIT,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load official K&K dataset '{HF_KK_REPO}' for step0_audit "
            f"(refusing to silently fall back to synthetic puzzles). "
            f"Run `make data` first or verify HF Hub connectivity/token."
        ) from exc
    return [EvalQuestion.from_dataset_row(row) for row in dataset_rows_from_frame(df)]


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name=HYDRA_CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    EnvSettings().apply_runtime_env(create_cache_dirs=True)
    from vllm import LLM

    ws = WorkspacePaths.from_config(cfg)
    ws.step0_audit_dir.mkdir(parents=True, exist_ok=True)
    max_resp_tokens = int(cfg.model.max_response_tokens)

    llm = LLM(
        model=str(cfg.model.hf_path),
        dtype=str(cfg.model.dtype),
        gpu_memory_utilization=_VLLM_GPU_MEMORY_UTILIZATION,
        max_model_len=int(cfg.model.max_prompt_tokens) + max_resp_tokens,
    )
    tokenizer = llm.get_tokenizer()

    summary_rows: list[AuditVariantSummary] = []
    manual_md = [f"# Gate 1 Manual Verifier Audit ({_MANUAL_CHECK_ROLLOUTS} Rollouts / Task)\n"]

    for task in (TaskName.MATH, TaskName.KK):
        items = _load_eval_questions(task, ws)
        variants: list[tuple[PromptTemplate, bool]] = [(tpl, False) for tpl in VALID_TEMPLATES]
        if task is TaskName.KK:
            variants.extend(
                [(tpl, True) for tpl in (PromptTemplate.NO_TEMPLATE, PromptTemplate.QWEN_MATH)]
            )

        best_variant: AuditVariantSummary | None = None
        best_rollouts: list[AuditRollout] = []

        for template, one_shot in variants:
            stop_token_ids = resolve_stop_token_ids(tokenizer, stop_policy_for_template(template))
            sp_p1 = build_sampling_params(
                tokenizer,
                template,
                n=1,
                temperature=0.6,
                top_p=0.95,
                max_tokens=max_resp_tokens,
                stop_token_ids=stop_token_ids,
            )
            sp_pk = build_sampling_params(
                tokenizer,
                template,
                n=_PASS_K,
                temperature=1.0,
                top_p=1.0,
                max_tokens=max_resp_tokens,
                stop_token_ids=stop_token_ids,
            )
            prompts = [
                render_prompt(it.question, task=task, template=template, use_one_shot_n2=one_shot)
                for it in items
            ]
            out_p1 = llm.generate(prompts, sp_p1)
            out_pk = llm.generate(prompts, sp_pk)

            p1_core: list[float] = []
            parse_fails_core: list[float] = []
            lens_core: list[int] = []
            pk_core: list[float] = []
            bucket_p1: dict[str, list[float]] = defaultdict(list)
            bucket_pk: dict[str, list[float]] = defaultdict(list)
            logged: list[AuditRollout] = []
            for item, o1, o_k in zip(items, out_p1, out_pk, strict=True):
                cand1 = o1.outputs[0]
                assert_no_mid_sequence_stop_tokens(
                    cand1.token_ids,
                    stop_token_ids,
                    context=f"{task}/{template}/{item.prompt_id}/p1",
                )
                res1 = verify_completion(task.value, cand1.text, item.ground_truth)
                n_correct = 0
                for s_idx, cand in enumerate(o_k.outputs):
                    assert_no_mid_sequence_stop_tokens(
                        cand.token_ids,
                        stop_token_ids,
                        context=f"{task}/{template}/{item.prompt_id}/pk[{s_idx}]",
                    )
                    if verify_completion(task.value, cand.text, item.ground_truth).passed:
                        n_correct += 1
                pk_val = pass_at_k(len(o_k.outputs), n_correct, _PASS_K)
                tok_len = len(cand1.token_ids)
                bucket_p1[item.difficulty].append(res1.score)
                bucket_pk[item.difficulty].append(pk_val)

                if item.difficulty != _HELD_OUT_DIFFICULTY:
                    p1_core.append(res1.score)
                    parse_fails_core.append(0.0 if res1.parse_ok else 1.0)
                    lens_core.append(tok_len)
                    pk_core.append(pk_val)

                logged.append(
                    AuditRollout(
                        prompt_id=item.prompt_id,
                        difficulty=item.difficulty,
                        ground_truth=item.ground_truth,
                        completion=cand1.text,
                        score=res1.score,
                        parse_ok=res1.parse_ok,
                        completion_len=tok_len,
                        failure_mode=tag_failure_mode(
                            cand1.text,
                            res1.score,
                            stop_reason=str(cand1.finish_reason),
                            completion_len=tok_len,
                            max_tokens=max_resp_tokens,
                        ),
                    )
                )

            row = AuditVariantSummary(
                task=task.value,
                template=template.value,
                one_shot_n2=one_shot,
                pass_at_1=_mean(p1_core),
                pass_at_8=_mean(pk_core),
                parse_fail_rate=_mean(parse_fails_core),
                avg_len=_mean(lens_core),
                pass_at_1_by_bucket=_bucket_means(bucket_p1),
                pass_at_8_by_bucket=_bucket_means(bucket_pk),
            )
            summary_rows.append(row)
            logger.info("Variant summary: %s", row.to_row())

            if row.parse_fail_rate < _MAX_PARSE_FAIL_RATE and (
                best_variant is None or row.pass_at_8 > best_variant.pass_at_8
            ):
                best_variant = row
                best_rollouts = logged

        best_desc = best_variant.to_row() if best_variant is not None else None
        manual_md.append(f"\n## Task: `{task}` (Best eligible: {best_desc})\n")
        for sample in best_rollouts[:_MANUAL_CHECK_ROLLOUTS]:
            manual_md.append(
                f"### {sample.prompt_id} ({sample.difficulty}) | "
                f"score={sample.score} | parse_ok={sample.parse_ok} | mode={sample.failure_mode}\n"
                f"- **Ground truth:** `{sample.ground_truth}`\n"
                f"```text\n{sample.completion[:_MANUAL_CHECK_PREVIEW_CHARS]}\n```\n"
            )

    write_json(ws.step0_audit_summary_file, [row.to_row() for row in summary_rows])
    ws.step0_audit_manual_check_file.write_text("\n".join(manual_md), encoding=TEXT_ENCODING)
    logger.info("Saved summary & manual check -> %s", ws.step0_audit_dir)


if __name__ == "__main__":
    main()
