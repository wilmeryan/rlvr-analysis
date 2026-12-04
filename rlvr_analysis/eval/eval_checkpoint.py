"""Evaluate Base or any PEFT LoRA checkpoint on fixed 200-prompt val, full test, or perturbed K&K sets."""

from __future__ import annotations

import contextlib
import tempfile
from collections import defaultdict
from pathlib import Path

import hydra
from omegaconf import DictConfig

from rlvr_analysis.config import (
    EnvSettings,
    EvalRunPaths,
    WorkspacePaths,
    get_logger,
    is_null_like,
    optional_path,
)
from rlvr_analysis.constants import (
    BASE_EVAL_TAG,
    CONFIGS_DIR,
    EVAL_LORA_NAME,
    HYDRA_CONFIG_NAME,
    OVERALL_BUCKET,
    PASS_K_GRID,
    WANDB_EVAL_METRIC_PREFIX,
    WANDB_TAG_EVAL_CHECKPOINT,
    PromptTemplate,
    TaskName,
)
from rlvr_analysis.data.templates import stop_policy_for_template
from rlvr_analysis.data.verifiers import verify_completion
from rlvr_analysis.eval.failure_modes import tag_failure_mode
from rlvr_analysis.eval.sampling import (
    assert_no_mid_sequence_stop_tokens,
    build_sampling_params,
    resolve_stop_token_ids,
)
from rlvr_analysis.eval.step0_audit import pass_at_k
from rlvr_analysis.io_utils import dumps_pretty, write_json, write_jsonl
from rlvr_analysis.schemas import (
    EvalRolloutRecord,
    EvalSummary,
    LoraMaskSummary,
    load_dataset_rows,
)
from rlvr_analysis.train.telemetry import (
    create_masked_lora_adapter,
    log_eval_table_to_wandb,
    sample_eval_rollout_table_rows,
)

logger = get_logger(__name__)

_FULL_SPLIT_SUFFIX: dict[TaskName, str] = {TaskName.MATH: "_math500", TaskName.KK: "_kk_full"}
_VLLM_GPU_MEMORY_UTILIZATION = 0.85
_MAX_LORA_RANK = 32
_MASKED_ADAPTER_DIRNAME = "masked_adapter"
_MASK_TMP_PREFIX = "rlvr_lora_mask_"


def _mean(values: list[int]) -> float | None:
    return sum(values) / len(values) if values else None


def eval_adapter_tag(adapter_path: str | Path | None) -> str:
    """Build a collision-free eval tag (including the run name for `runs/<run>/checkpoints/<ckpt>`)."""
    if is_null_like(adapter_path):
        return BASE_EVAL_TAG
    path = Path(str(adapter_path))
    if path.parent.name == "checkpoints" and path.parent.parent.name:
        return f"{path.parent.parent.name}_{path.name}"
    if path.parent.name:
        return f"{path.parent.name}_{path.name}"
    return path.name


def compute_pass_at_k_curve(
    counts: list[tuple[int, int]],
    ks: tuple[int, ...] = PASS_K_GRID,
) -> dict[str, float]:
    """Compute mean unbiased `pass@k` across `(n_total, n_correct)` pairs for all valid `k <= n`."""
    if not counts:
        return {}
    min_n = min(n for n, _ in counts)
    return {
        str(k_val): round(sum(pass_at_k(n, c, k_val) for n, c in counts) / len(counts), 4)
        for k_val in ks
        if k_val <= min_n
    }


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name=HYDRA_CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    EnvSettings().apply_runtime_env(create_cache_dirs=True)
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    ws = WorkspacePaths.from_config(cfg)
    task = TaskName(cfg.task.name)
    tpl = PromptTemplate(cfg.task.template)

    def _resolve_eval_file() -> tuple[Path, str]:
        custom_val = optional_path(cfg.eval.get("val_file"))
        if custom_val is not None:
            return custom_val, f"_{custom_val.stem}"
        if bool(cfg.eval.get("full_math500", False)) or bool(cfg.eval.get("full_test", False)):
            full_file = optional_path(cfg.task.get("full_val_file"))
            if full_file is not None:
                return full_file, _FULL_SPLIT_SUFFIX[task]
        return Path(str(cfg.task.val_file)), ""

    eval_path, split_suffix = _resolve_eval_file()
    dataset = load_dataset_rows(eval_path)
    prompts = [row.prompt_text for row in dataset]

    adapter_path = cfg.eval.adapter_path
    use_lora = not is_null_like(adapter_path)
    lora_mask = cfg.eval.get("lora_mask")
    has_mask = use_lora and not is_null_like(lora_mask)

    default_resp_tokens = int(cfg.model.max_response_tokens)
    max_tokens_override = cfg.eval.get("max_tokens")
    max_resp_tokens = (
        default_resp_tokens if is_null_like(max_tokens_override) else int(max_tokens_override)
    )
    tok_suffix = f"_tok{max_resp_tokens}" if max_resp_tokens != default_resp_tokens else ""
    mask_suffix = "_" + str(lora_mask).replace(":", "_").replace("-", "_") if has_mask else ""

    tmp_mask_ctx = tempfile.TemporaryDirectory(prefix=_MASK_TMP_PREFIX) if has_mask else None
    try:
        effective_adapter_path = str(adapter_path) if use_lora else None
        mask_info: LoraMaskSummary | None = None
        if has_mask and tmp_mask_ctx is not None:
            masked_dir = Path(tmp_mask_ctx.name) / _MASKED_ADAPTER_DIRNAME
            mask_info = create_masked_lora_adapter(
                Path(str(adapter_path)), masked_dir, str(lora_mask)
            )
            effective_adapter_path = str(masked_dir)

        llm = LLM(
            model=str(cfg.model.hf_path),
            dtype=str(cfg.model.dtype),
            enable_lora=use_lora,
            max_lora_rank=_MAX_LORA_RANK if use_lora else 1,
            gpu_memory_utilization=_VLLM_GPU_MEMORY_UTILIZATION,
            max_model_len=int(cfg.model.max_prompt_tokens) + max_resp_tokens,
        )
        lora_req = LoRARequest(EVAL_LORA_NAME, 1, str(effective_adapter_path)) if use_lora else None

        n_samples = int(cfg.eval.n_samples)
        k = min(int(cfg.eval.pass_k), n_samples) if n_samples > 1 else 1
        tokenizer = llm.get_tokenizer()
        stop_token_ids = resolve_stop_token_ids(tokenizer, stop_policy_for_template(tpl))
        sp = build_sampling_params(
            tokenizer,
            tpl,
            n=n_samples,
            temperature=float(
                cfg.eval.pass_k_temperature if n_samples > 1 else cfg.eval.temperature
            ),
            top_p=1.0 if n_samples > 1 else float(cfg.eval.top_p),
            max_tokens=max_resp_tokens,
            stop_token_ids=stop_token_ids,
        )

        outputs = llm.generate(prompts, sp, lora_request=lora_req)
    finally:
        if tmp_mask_ctx is not None:
            tmp_mask_ctx.cleanup()

    tag_override = cfg.eval.get("tag")
    tag = str(tag_override) if not is_null_like(tag_override) else eval_adapter_tag(adapter_path)
    out_paths = EvalRunPaths(
        root=ws.eval_run_dir(
            task=task,
            tag=tag,
            n_samples=n_samples,
            mask_suffix=mask_suffix,
            split_suffix=split_suffix,
            tok_suffix=tok_suffix,
        )
    )
    out_paths.root.mkdir(parents=True, exist_ok=True)

    bucket_scores: dict[str, list[float]] = defaultdict(list)
    bucket_counts: dict[str, list[tuple[int, int]]] = defaultdict(list)
    len_correct: list[int] = []
    len_incorrect: list[int] = []
    mode_counts: dict[str, int] = defaultdict(int)
    rows_out: list[EvalRolloutRecord] = []
    save_token_ids = bool(cfg.eval.get("save_token_ids", True))

    for row, out in zip(dataset, outputs, strict=True):
        info = row.extra_info
        correct_n = 0
        prompt_tok_ids = list(getattr(out, "prompt_token_ids", []) or [])

        for s_idx, cand in enumerate(out.outputs):
            assert_no_mid_sequence_stop_tokens(
                cand.token_ids,
                stop_token_ids,
                context=f"{task}/{info.prompt_id}/sample={s_idx}",
            )
            res = verify_completion(task.value, cand.text, row.reward_model.ground_truth)
            tok_len = len(cand.token_ids)
            stop_reason = str(cand.finish_reason)
            mode = tag_failure_mode(
                cand.text,
                res.score,
                stop_reason=stop_reason,
                completion_len=tok_len,
                max_tokens=max_resp_tokens,
            )
            if res.passed:
                correct_n += 1
                len_correct.append(tok_len)
            else:
                len_incorrect.append(tok_len)
            if s_idx == 0:
                mode_counts[mode.value] += 1

            # Exact token IDs are kept on the first sample only (zero-drift Post 2 probes).
            token_fields: dict[str, list[int]] = {}
            if save_token_ids and s_idx == 0:
                token_fields = {
                    "prompt_token_ids": prompt_tok_ids,
                    "token_ids": list(cand.token_ids),
                }
            rows_out.append(
                EvalRolloutRecord(
                    prompt_id=info.prompt_id,
                    difficulty=info.difficulty,
                    sample_idx=s_idx,
                    completion=cand.text,
                    reward=res.score,
                    parse_ok=res.parse_ok,
                    completion_len=tok_len,
                    stop_reason=stop_reason,
                    failure_mode=mode,
                    **token_fields,
                )
            )

        n_gen = len(out.outputs)
        pk = pass_at_k(n_gen, correct_n, min(k, n_gen))
        for bucket in (info.difficulty, OVERALL_BUCKET):
            bucket_scores[bucket].append(pk)
            bucket_counts[bucket].append((n_gen, correct_n))

    summary = EvalSummary(
        task=task.value,
        val_file=str(eval_path),
        adapter=str(adapter_path),
        lora_mask=str(lora_mask) if has_mask else None,
        lora_mask_info=mask_info,
        max_response_tokens=max_resp_tokens,
        n_samples=n_samples,
        pass_k=k,
        accuracy_by_bucket={b: sum(v) / len(v) for b, v in sorted(bucket_scores.items())},
        pass_at_k_curve={
            b: compute_pass_at_k_curve(c_list) for b, c_list in sorted(bucket_counts.items())
        },
        len_correct=_mean(len_correct),
        len_incorrect=_mean(len_incorrect),
        failure_modes=dict(mode_counts),
    )

    write_jsonl(out_paths.rollouts_file, rows_out)
    write_json(out_paths.summary_file, summary.to_row())
    logger.info("Eval summary:\n%s", dumps_pretty(summary.to_row()))

    if bool(cfg.logging.get("use_wandb", False)) and bool(cfg.eval.get("log_wandb_table", True)):
        settings = EnvSettings()
        max_tbl_rows = int(cfg.eval.get("wandb_table_samples", 24))
        tbl_rows = sample_eval_rollout_table_rows(
            [r.to_row() for r in rows_out], max_rows=max_tbl_rows
        )
        scalar_metrics = {
            f"{WANDB_EVAL_METRIC_PREFIX}{b}": v for b, v in summary.accuracy_by_bucket.items()
        }
        wandb_project, wandb_entity = settings.resolve_wandb_target(cfg.logging)
        with contextlib.suppress(Exception):
            log_eval_table_to_wandb(
                tbl_rows,
                project=wandb_project,
                entity=wandb_entity,
                name=out_paths.root.name,
                group=f"{cfg.post}_eval_{task}",
                tags=[*[str(t) for t in cfg.logging.tags], WANDB_TAG_EVAL_CHECKPOINT],
                summary_metrics=scalar_metrics,
            )


if __name__ == "__main__":
    main()
