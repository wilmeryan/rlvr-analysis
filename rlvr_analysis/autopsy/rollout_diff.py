"""Post 1 Rollout Autopsy: flip tables (0->1, 1->0), failure-mode shifts, and annotated transcripts."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import hydra
from omegaconf import DictConfig

from rlvr_analysis.config import EvalRunPaths, WorkspacePaths, get_logger
from rlvr_analysis.constants import (
    BASE_EVAL_TAG,
    CONFIGS_DIR,
    HYDRA_CONFIG_NAME,
    UNKNOWN_LABEL,
    TaskName,
    is_pass,
)
from rlvr_analysis.io_utils import JsonRow, iter_jsonl, write_json
from rlvr_analysis.schemas import (
    FlippedExample,
    FlipReport,
    RolloutKey,
    rollout_failure_mode,
    rollout_score,
)

logger = get_logger(__name__)

_AUTOPSY_N_SAMPLES = 1


def load_eval_jsonl(path: Path) -> dict[str, JsonRow]:
    """Load a fixed-200 eval rollout JSONL keyed by prompt_id (sample_idx==0)."""
    records: dict[str, JsonRow] = {}
    for rec in iter_jsonl(path):
        if rec.get(RolloutKey.SAMPLE_IDX, 0) != 0:
            continue
        pid = str(rec.get(RolloutKey.PROMPT_ID, len(records)))
        records[pid] = rec
    return records


def compute_flip_matrix(
    base_records: dict[str, JsonRow],
    rl_records: dict[str, JsonRow],
) -> FlipReport:
    """Compute exact 2x2 flip counts and failure-mode transitions between Base and RL."""
    shared_ids = sorted(set(base_records) & set(rl_records))
    flips: Counter[str] = Counter()
    transitions: Counter[str] = Counter()
    flipped_examples: list[FlippedExample] = []

    for pid in shared_ids:
        b = base_records[pid]
        r = rl_records[pid]
        b_ok = int(is_pass(rollout_score(b)))
        r_ok = int(is_pass(rollout_score(r)))
        key = f"{b_ok}->{r_ok}"
        flips[key] += 1
        transitions[f"{rollout_failure_mode(b)} -> {rollout_failure_mode(r)}"] += 1
        if b_ok != r_ok:
            flipped_examples.append(
                FlippedExample(
                    prompt_id=pid,
                    difficulty=b.get(RolloutKey.DIFFICULTY, UNKNOWN_LABEL),
                    flip=key,
                    base_mode=b.get(RolloutKey.FAILURE_MODE),
                    rl_mode=r.get(RolloutKey.FAILURE_MODE),
                    base_len=b.get(RolloutKey.COMPLETION_LEN),
                    rl_len=r.get(RolloutKey.COMPLETION_LEN),
                    base_completion=b.get(RolloutKey.COMPLETION, ""),
                    rl_completion=r.get(RolloutKey.COMPLETION, ""),
                )
            )

    return FlipReport(
        n_prompts=len(shared_ids),
        flips=dict(flips),
        transitions=dict(transitions),
        flipped_examples=flipped_examples,
    )


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name=HYDRA_CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    """Compare Base vs. RL eval JSONLs across runs/evals/ and write autopsy report."""
    ws = WorkspacePaths.from_config(cfg)
    ws.autopsy_dir.mkdir(parents=True, exist_ok=True)

    task = TaskName(cfg.task.name)
    base_eval = EvalRunPaths(
        root=ws.eval_run_dir(task=task, tag=BASE_EVAL_TAG, n_samples=_AUTOPSY_N_SAMPLES)
    )
    if not base_eval.rollouts_file.exists():
        logger.warning("Base eval not found at %s; run `make eval` first.", base_eval.rollouts_file)
        return

    base_recs = load_eval_jsonl(base_eval.rollouts_file)
    summary: dict[str, JsonRow] = {}
    for run_eval_dir in ws.eval_run_dirs(task=task, n_samples=_AUTOPSY_N_SAMPLES):
        if run_eval_dir.name == base_eval.root.name:
            continue
        rl_path = EvalRunPaths(root=run_eval_dir).rollouts_file
        if not rl_path.exists():
            continue
        report = compute_flip_matrix(base_recs, load_eval_jsonl(rl_path))
        if report.n_prompts == 0:
            continue
        summary[run_eval_dir.name] = report.summary().to_row()
        write_json(ws.autopsy_flips_file(run_eval_dir.name), report.to_row())

    write_json(ws.autopsy_summary_file(task), summary)
    logger.info("Wrote autopsy summaries -> %s", ws.autopsy_dir)


if __name__ == "__main__":
    main()
