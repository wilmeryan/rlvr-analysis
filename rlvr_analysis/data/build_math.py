"""Hendrycks MATH train (7.5k L1-5) + stratified 200-prompt MATH-500 val builder.

Writes verl-compatible Parquet files with difficulty metadata (`easy_l1_2`, `med_l3_4`, `hard_l5`).
"""

from __future__ import annotations

import random
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig

from rlvr_analysis.config import (
    CONFIGS_DIR,
    HF_MATH500_REPO,
    HF_MATH_FALLBACK_REPO,
    HF_MATH_PRIMARY_REPO,
    EnvSettings,
    PromptTemplate,
    TaskName,
    get_logger,
)
from rlvr_analysis.data.templates import build_prompt_messages, render_prompt
from rlvr_analysis.data.verifiers import extract_last_boxed

logger = get_logger(__name__)


def level_to_bucket(level: str | int) -> str:
    """Map MATH level (1..5 or 'Level 1'..'Level 5') to 3-way difficulty bucket."""
    digits = [int(ch) for ch in str(level).strip() if ch.isdigit()]
    lvl_num = digits[-1] if digits else 3
    if lvl_num <= 2:
        return "easy_l1_2"
    if lvl_num <= 4:
        return "med_l3_4"
    return "hard_l5"


def format_math_rows(
    records: list[dict],
    template: PromptTemplate | str,
    split: str,
) -> pd.DataFrame:
    """Convert raw MATH records into verl-compatible DataFrame rows."""
    tpl = PromptTemplate(template)
    rows: list[dict] = []
    for idx, rec in enumerate(records):
        problem = str(rec["problem"]).strip()
        answer = rec.get("answer")
        if answer is None:
            answer = extract_last_boxed(str(rec.get("solution", ""))) or ""
        answer = str(answer).strip()
        level = rec.get("level", "Level 3")
        bucket = level_to_bucket(level)

        rows.append(
            {
                "data_source": TaskName.MATH.value,
                "prompt": build_prompt_messages(problem, task=TaskName.MATH, template=tpl),
                "prompt_text": render_prompt(problem, task=TaskName.MATH, template=tpl),
                "ability": "math",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": answer,
                },
                "extra_info": {
                    "prompt_id": f"math_{split}_{idx:05d}",
                    "split": split,
                    "difficulty": bucket,
                    "level": str(level),
                    "subject": str(rec.get("subject", rec.get("type", "unknown"))),
                    "question": problem,
                },
            }
        )
    return pd.DataFrame(rows)


def stratify_math_500(
    records: list[dict],
    strata_counts: dict[str, int],
    seed: int = 42,
) -> list[dict]:
    """Deterministically sample a fixed stratified 200-prompt eval subset from MATH-500."""
    rng = random.Random(seed)
    by_bucket: dict[str, list[dict]] = {"easy_l1_2": [], "med_l3_4": [], "hard_l5": []}
    for rec in records:
        by_bucket[level_to_bucket(rec.get("level", 3))].append(rec)

    selected: list[dict] = []
    for bucket, target_n in strata_counts.items():
        pool = list(by_bucket[bucket])
        if len(pool) < target_n:
            raise ValueError(
                f"Requested {target_n} examples for bucket '{bucket}', only {len(pool)} available."
            )
        rng.shuffle(pool)
        selected.extend(pool[:target_n])
    return selected


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name="config")
def main(cfg: DictConfig) -> None:
    """Download Hendrycks MATH train + MATH-500 and write verl Parquets."""
    EnvSettings().apply_runtime_env(create_cache_dirs=True)
    from datasets import load_dataset

    tpl = PromptTemplate(cfg.task.template)
    out_train = Path(str(cfg.task.train_file))
    out_val = Path(str(cfg.task.val_file))
    out_full = Path(str(cfg.task.full_val_file))
    out_train.parent.mkdir(parents=True, exist_ok=True)

    try:
        train_ds = load_dataset(HF_MATH_PRIMARY_REPO, "all", split="train")
    except Exception:
        train_ds = load_dataset(HF_MATH_FALLBACK_REPO, split="train")

    math500_records = list(load_dataset(HF_MATH500_REPO, split="test"))
    strata = {k: int(v) for k, v in cfg.task.val_strata.items()}
    val200_records = stratify_math_500(math500_records, strata_counts=strata, seed=42)

    train_df = format_math_rows(list(train_ds), template=tpl, split="train")
    val200_df = format_math_rows(val200_records, template=tpl, split="val_200")
    full500_df = format_math_rows(math500_records, template=tpl, split="math_500")

    train_df.to_parquet(out_train, index=False)
    val200_df.to_parquet(out_val, index=False)
    full500_df.to_parquet(out_full, index=False)

    logger.info("Wrote %d train prompts -> %s", len(train_df), out_train)
    logger.info("Wrote %d val_200 prompts -> %s", len(val200_df), out_val)
    logger.info("Wrote %d math_500 prompts -> %s", len(full500_df), out_full)


if __name__ == "__main__":
    main()
