"""Hendrycks MATH train (7.5k L1-5) + stratified 200-prompt MATH-500 val builder.

Writes verl-compatible Parquet files with difficulty metadata (`easy_l1_2`, `med_l3_4`, `hard_l5`).
"""

from __future__ import annotations

import random
import re
from collections.abc import Mapping
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig

from rlvr_analysis.config import EnvSettings, get_logger
from rlvr_analysis.constants import (
    ABILITY_MATH,
    BOXED_COMMAND,
    BOXED_PREFIX,
    CONFIGS_DIR,
    DEFAULT_MATH_LEVEL,
    HF_MATH500_REPO,
    HF_MATH_PRIMARY_REPO,
    HF_TEST_SPLIT,
    HF_TRAIN_SPLIT,
    HYDRA_CONFIG_NAME,
    MATH_VAL_SEED,
    UNKNOWN_LABEL,
    DataSplit,
    MathBucket,
    PromptTemplate,
    TaskName,
)
from rlvr_analysis.data.templates import build_prompt_messages, render_prompt
from rlvr_analysis.data.verifiers import extract_last_boxed
from rlvr_analysis.schemas import DatasetRow, MathExtraInfo, RewardModelSpec, dataset_frame

logger = get_logger(__name__)

# A handful of official MATH solutions box their answer without braces (`$\\boxed 2$`).
_BRACELESS_BOXED_RE = re.compile(re.escape(BOXED_COMMAND) + r"\s+([^\s${}]+)")


class MathRecordKey:
    """Field names of raw Hendrycks MATH / MATH-500 HuggingFace records."""

    PROBLEM = "problem"
    ANSWER = "answer"
    SOLUTION = "solution"
    LEVEL = "level"
    SUBJECT = "subject"
    TYPE = "type"


def level_to_bucket(level: str | int) -> MathBucket:
    """Map MATH level (1..5 or 'Level 1'..'Level 5') to 3-way difficulty bucket."""
    digits = [int(ch) for ch in str(level).strip() if ch.isdigit()]
    lvl_num = digits[-1] if digits else DEFAULT_MATH_LEVEL
    if lvl_num <= 2:
        return MathBucket.EASY_L1_2
    if lvl_num <= 4:
        return MathBucket.MED_L3_4
    return MathBucket.HARD_L5


def math_record_answer(rec: dict) -> str:
    """Gold answer of a raw MATH record (falls back to the last `\\boxed{}` of its solution).

    Returns `""` when the record has no recoverable answer (e.g. an empty `\\boxed{}`).
    """
    answer = rec.get(MathRecordKey.ANSWER)
    if answer is None:
        solution = str(rec.get(MathRecordKey.SOLUTION, ""))
        braceless = list(_BRACELESS_BOXED_RE.finditer(solution))
        # Whichever box comes last in the solution is the final answer
        if braceless and braceless[-1].start() > solution.rfind(BOXED_PREFIX):
            answer = braceless[-1].group(1)
        else:
            answer = extract_last_boxed(solution) or ""
    return str(answer).strip()


def format_math_rows(
    records: list[dict],
    template: PromptTemplate | str,
    split: DataSplit | str,
) -> pd.DataFrame:
    """Convert raw MATH records into verl-compatible DataFrame rows.

    Records without a recoverable gold answer are dropped: they could never earn reward, so they
    would only add all-zero rollout groups. `prompt_id` keeps the record's source index.
    """
    tpl = PromptTemplate(template)
    rows: list[DatasetRow] = []
    unanswerable: list[int] = []
    for idx, rec in enumerate(records):
        answer = math_record_answer(rec)
        if not answer:
            unanswerable.append(idx)
            continue
        problem = str(rec[MathRecordKey.PROBLEM]).strip()
        level = rec.get(MathRecordKey.LEVEL, f"Level {DEFAULT_MATH_LEVEL}")
        subject = rec.get(MathRecordKey.SUBJECT, rec.get(MathRecordKey.TYPE, UNKNOWN_LABEL))

        rows.append(
            DatasetRow(
                data_source=TaskName.MATH.value,
                prompt=build_prompt_messages(problem, task=TaskName.MATH, template=tpl),
                prompt_text=render_prompt(problem, task=TaskName.MATH, template=tpl),
                ability=ABILITY_MATH,
                reward_model=RewardModelSpec(ground_truth=answer),
                extra_info=MathExtraInfo(
                    prompt_id=f"math_{split}_{idx:05d}",
                    split=str(split),
                    difficulty=level_to_bucket(level).value,
                    level=str(level),
                    subject=str(subject),
                    question=problem,
                ),
            )
        )
    if unanswerable:
        logger.warning(
            "Dropped %d/%d '%s' MATH record(s) with no recoverable gold answer (source indices %s).",
            len(unanswerable),
            len(records),
            split,
            unanswerable,
        )
    return dataset_frame(rows)


def stratify_math_500(
    records: list[dict],
    strata_counts: Mapping[str, int],
    seed: int = MATH_VAL_SEED,
) -> list[dict]:
    """Deterministically sample a fixed stratified 200-prompt eval subset from MATH-500."""
    rng = random.Random(seed)
    by_bucket: dict[str, list[dict]] = {bucket.value: [] for bucket in MathBucket}
    for rec in records:
        bucket = level_to_bucket(rec.get(MathRecordKey.LEVEL, DEFAULT_MATH_LEVEL))
        by_bucket[bucket.value].append(rec)

    selected: list[dict] = []
    for bucket_name, target_n in strata_counts.items():
        pool = list(by_bucket[str(bucket_name)])
        if len(pool) < target_n:
            raise ValueError(
                f"Requested {target_n} examples for bucket '{bucket_name}', only {len(pool)} available."
            )
        rng.shuffle(pool)
        selected.extend(pool[:target_n])
    return selected


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name=HYDRA_CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    """Download Hendrycks MATH train + MATH-500 and write verl Parquets."""
    EnvSettings().apply_runtime_env(create_cache_dirs=True)
    from datasets import load_dataset

    tpl = PromptTemplate(cfg.task.template)
    out_train = Path(str(cfg.task.train_file))
    out_val = Path(str(cfg.task.val_file))
    out_full = Path(str(cfg.task.full_val_file))
    out_train.parent.mkdir(parents=True, exist_ok=True)

    train_ds = load_dataset(HF_MATH_PRIMARY_REPO, split=HF_TRAIN_SPLIT)

    math500_records = list(load_dataset(HF_MATH500_REPO, split=HF_TEST_SPLIT))
    strata = {k: int(v) for k, v in cfg.task.val_strata.items()}
    val200_records = stratify_math_500(math500_records, strata_counts=strata, seed=MATH_VAL_SEED)

    train_df = format_math_rows(list(train_ds), template=tpl, split=DataSplit.TRAIN)
    val200_df = format_math_rows(val200_records, template=tpl, split=DataSplit.VAL_200)
    full500_df = format_math_rows(math500_records, template=tpl, split=DataSplit.MATH_500)

    train_df.to_parquet(out_train, index=False)
    val200_df.to_parquet(out_val, index=False)
    full500_df.to_parquet(out_full, index=False)

    logger.info("Wrote %d train prompts -> %s", len(train_df), out_train)
    logger.info("Wrote %d val_200 prompts -> %s", len(val200_df), out_val)
    logger.info("Wrote %d math_500 prompts -> %s", len(full500_df), out_full)


if __name__ == "__main__":
    main()
