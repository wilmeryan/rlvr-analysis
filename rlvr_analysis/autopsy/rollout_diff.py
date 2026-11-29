"""Post 1 Rollout Autopsy: flip tables (0->1, 1->0), failure-mode shifts, and annotated transcripts."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import hydra
from omegaconf import DictConfig

from rlvr_analysis.config import CONFIGS_DIR, TaskName, WorkspacePaths, get_logger

logger = get_logger(__name__)


def load_eval_jsonl(path: Path) -> dict[str, dict]:
    """Load a fixed-200 eval rollout JSONL keyed by prompt_id (sample_idx==0)."""
    records: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("sample_idx", 0) != 0:
                continue
            pid = str(rec.get("prompt_id", len(records)))
            records[pid] = rec
    return records


def compute_flip_matrix(
    base_records: dict[str, dict],
    rl_records: dict[str, dict],
) -> dict:
    """Compute exact 2x2 flip counts and failure-mode transitions between Base and RL."""
    shared_ids = sorted(set(base_records) & set(rl_records))
    flips: Counter[str] = Counter()
    transitions: Counter[str] = Counter()
    flipped_examples: list[dict] = []

    for pid in shared_ids:
        b = base_records[pid]
        r = rl_records[pid]
        b_ok = int(float(b.get("reward", b.get("score", 0.0))) >= 0.5)
        r_ok = int(float(r.get("reward", r.get("score", 0.0))) >= 0.5)
        key = f"{b_ok}->{r_ok}"
        flips[key] += 1
        transitions[
            f"{b.get('failure_mode', 'unknown')} -> {r.get('failure_mode', 'unknown')}"
        ] += 1
        if b_ok != r_ok:
            flipped_examples.append(
                {
                    "prompt_id": pid,
                    "difficulty": b.get("difficulty", "unknown"),
                    "flip": key,
                    "base_mode": b.get("failure_mode"),
                    "rl_mode": r.get("failure_mode"),
                    "base_len": b.get("completion_len"),
                    "rl_len": r.get("completion_len"),
                    "base_completion": b.get("completion", ""),
                    "rl_completion": r.get("completion", ""),
                }
            )

    return {
        "n_prompts": len(shared_ids),
        "flips": dict(flips),
        "transitions": dict(transitions),
        "flipped_examples": flipped_examples,
    }


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name="config")
def main(cfg: DictConfig) -> None:
    """Compare Base vs. RL eval JSONLs across runs/evals/ and write autopsy report."""
    ws = WorkspacePaths.from_config(cfg)
    ws.autopsy_dir.mkdir(parents=True, exist_ok=True)

    task = TaskName(cfg.task.name)
    base_eval_dir = ws.eval_run_dir(task=task, tag="base", n_samples=1)
    base_path = base_eval_dir / "rollouts.jsonl"
    if not base_path.exists():
        logger.warning("Base eval not found at %s; run `make eval` first.", base_path)
        return

    base_recs = load_eval_jsonl(base_path)
    summary: dict[str, dict] = {}
    for run_eval in sorted(ws.evals_dir.glob(f"{task}_*_n1")):
        if run_eval.name == base_eval_dir.name:
            continue
        rl_path = run_eval / "rollouts.jsonl"
        if not rl_path.exists():
            continue
        diff = compute_flip_matrix(base_recs, load_eval_jsonl(rl_path))
        if diff["n_prompts"] == 0:
            continue
        summary[run_eval.name] = {
            "n_prompts": diff["n_prompts"],
            "flips": diff["flips"],
            "transitions": diff["transitions"],
        }
        ws.autopsy_flips_file(run_eval.name).write_text(
            json.dumps(diff, indent=2) + "\n", encoding="utf-8"
        )

    ws.autopsy_summary_file(task).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote autopsy summaries -> %s", ws.autopsy_dir)


if __name__ == "__main__":
    main()
