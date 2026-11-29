"""Official Knights & Knaves dataset builder (`K-and-K/knights-and-knaves` + `perturbed-knights-and-knaves`)
plus a lightweight deterministic SAT generator for offline CPU unit tests and `smoke_e2e`.

Official Benchmark (Xie et al., arXiv:2410.23123; used by Logic-RL & ProRL):
- Train (`data/processed/kk_train.parquet`): 4,000 official puzzles (`1,000` each for `3ppl..6ppl`).
- Core Val (`data/processed/kk_val_200.parquet`): 200 stratified test puzzles (`50 3ppl`, `50 4ppl`,
  `25 5ppl`, `25 6ppl`, `50 OOD 7ppl`), zero overlap with train.
- Full Test (`data/processed/kk_test_full.parquet`): all 600 official test puzzles (`3ppl..8ppl`).
- Perturbed Stress (`data/processed/kk_val_perturbed.parquet`): 150 official Xie et al. perturbed
  test puzzles (`random_pair`, `flip_role`, `perturbed_leaf` across `6ppl` & `7ppl`, 25 each).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
import pandas as pd
from omegaconf import DictConfig

from rlvr_analysis.data.templates import build_prompt_messages, render_prompt

# Disjoint from KK_ONE_SHOT_N2 names ("Zoe", "Bram") for offline synthetic smoke/unit tests
NAME_POOL = [
    "Alice",
    "Bob",
    "Chloe",
    "David",
    "Emma",
    "Frank",
    "Grace",
    "Henry",
    "Iris",
    "Jack",
    "Kate",
    "Lucas",
    "Maya",
    "Noah",
    "Olivia",
    "Peter",
    "Quinn",
    "Ryan",
    "Sophia",
    "Thomas",
]

StatementFn = Callable[[tuple[bool, ...]], bool]


@dataclass(frozen=True)
class Statement:
    text: str
    eval_fn: StatementFn


def extract_hf_kk_solution(rec: dict[str, Any]) -> dict[str, str]:
    """Map official K-and-K `names`, `solution` booleans, and `knight_knave` role map to `{name: role}`."""
    names = [str(x) for x in rec["names"]]
    sol_bools = [bool(x) for x in rec["solution"]]
    kk_map = rec["knight_knave"]
    role_true = str(kk_map["knight"]).strip().lower()
    role_false = str(kk_map["knave"]).strip().lower()
    return {
        name: (role_true if is_true else role_false)
        for name, is_true in zip(names, sol_bools, strict=True)
    }


def format_hf_kk_rows(
    records: list[dict[str, Any]],
    template: str,
    use_one_shot_n2: bool,
    split: str,
    perturbation: str | None = None,
) -> pd.DataFrame:
    """Convert official HuggingFace `K-and-K` records into `verl`-compatible Parquet rows."""
    rows: list[dict[str, Any]] = []
    # Never prepend a knight/knave 1-shot example when roles are flipped or renamed
    effective_one_shot = (
        False if perturbation in ("random_pair", "flip_role") else bool(use_one_shot_n2)
    )

    for idx, rec in enumerate(records):
        quiz = str(rec["quiz"]).strip()
        names = [str(x) for x in rec["names"]]
        n = len(names)
        sol = extract_hf_kk_solution(rec)
        sig = hashlib.sha256(quiz.encode("utf-8")).hexdigest()[:16]
        src_idx = int(rec.get("index", idx))

        if perturbation:
            difficulty = f"n={n}_{perturbation}"
            prompt_id = f"kk_{perturbation}_n{n}_{src_idx:04d}"
        else:
            difficulty = f"n={n}" if n <= 6 else f"n={n}_ood"
            prompt_id = f"kk_{split}_n{n}_{src_idx:04d}"

        rendered = render_prompt(
            quiz,
            task="kk",
            template=template,
            use_one_shot_n2=effective_one_shot,
        )
        messages = build_prompt_messages(
            quiz,
            task="kk",
            template=template,
            use_one_shot_n2=effective_one_shot,
        )

        rows.append(
            {
                "data_source": "kk",
                "prompt": messages,
                "prompt_text": rendered,
                "ability": "logic",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": json.dumps(sol, sort_keys=True),
                },
                "extra_info": {
                    "prompt_id": prompt_id,
                    "split": split,
                    "difficulty": difficulty,
                    "n_people": n,
                    "perturbation": perturbation or "none",
                    "signature": sig,
                    "question": quiz,
                },
            }
        )
    return pd.DataFrame(rows)


def sample_hf_kk_by_n(
    ds_by_split: Any,
    counts_by_n: dict[int, int],
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically sample `count` puzzles per `n` from official `K-and-K` `{n}ppl` splits."""
    selected: list[dict[str, Any]] = []
    for n, count in sorted(counts_by_n.items()):
        if count <= 0:
            continue
        split_key = f"{int(n)}ppl"
        pool = [dict(r) for r in ds_by_split[split_key]]
        if count > len(pool):
            raise ValueError(
                f"Requested {count} puzzles from '{split_key}', but only {len(pool)} exist in official K-and-K."
            )
        if count < len(pool):
            rng = random.Random(seed + int(n))
            rng.shuffle(pool)
            pool = pool[:count]
        selected.extend(pool)
    return selected


def sample_hf_perturbed_kk(
    pert_ds: Any,
    perturbation: str,
    counts_by_n: dict[int, int],
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically sample `count` puzzles per `n` from `K-and-K/perturbed-knights-and-knaves`."""
    by_n: dict[int, list[dict[str, Any]]] = {}
    for rec in pert_ds[perturbation]:
        row = dict(rec)
        by_n.setdefault(len(row["names"]), []).append(row)

    selected: list[dict[str, Any]] = []
    for n, count in sorted(counts_by_n.items()):
        if count <= 0:
            continue
        pool = list(by_n.get(int(n), []))
        if count > len(pool):
            raise ValueError(
                f"Requested {count} puzzles for ({perturbation}, n={n}), only {len(pool)} available."
            )
        rng = random.Random(seed + int(n))
        rng.shuffle(pool)
        selected.extend(pool[:count])
    return selected


# ---------------------------------------------------------------------------
# Lightweight Offline SAT Generator (strictly for offline CPU tests & smoke_e2e)
# ---------------------------------------------------------------------------
def _role_word(is_knight: bool) -> str:
    return "knight" if is_knight else "knave"


def _make_unary(a: int, claim_a: bool) -> StatementFn:
    def _eval(assign: tuple[bool, ...]) -> bool:
        return assign[a] == claim_a

    return _eval


def _make_and(a: int, b: int, claim_a: bool, claim_b: bool) -> StatementFn:
    def _eval(assign: tuple[bool, ...]) -> bool:
        return assign[a] == claim_a and assign[b] == claim_b

    return _eval


def _make_or(a: int, b: int, claim_a: bool, claim_b: bool) -> StatementFn:
    def _eval(assign: tuple[bool, ...]) -> bool:
        return assign[a] == claim_a or assign[b] == claim_b

    return _eval


def _make_implies(a: int, b: int, claim_a: bool, claim_b: bool) -> StatementFn:
    def _eval(assign: tuple[bool, ...]) -> bool:
        return (assign[a] != claim_a) or (assign[b] == claim_b)

    return _eval


def _make_iff(a: int, b: int) -> StatementFn:
    def _eval(assign: tuple[bool, ...]) -> bool:
        return assign[a] == assign[b]

    return _eval


def _make_xor(a: int, b: int) -> StatementFn:
    def _eval(assign: tuple[bool, ...]) -> bool:
        return assign[a] != assign[b]

    return _eval


def _sample_statement(
    rng: random.Random,
    names: list[str],
    speaker_idx: int,
    truth: tuple[bool, ...],
) -> Statement:
    """Sample a propositional statement whose truth value matches truth[speaker_idx]."""
    n = len(names)
    target_val = truth[speaker_idx]
    others = [i for i in range(n) if i != speaker_idx]

    for _ in range(32):
        kind = rng.choice(["unary", "and", "or", "implies", "iff", "xor"])
        if kind == "unary":
            a = rng.choice(others)
            claim_a = rng.choice([True, False])
            fn = _make_unary(a, claim_a)
            if fn(truth) == target_val:
                return Statement(f"{names[a]} is a {_role_word(claim_a)}.", fn)
        else:
            if len(others) >= 2 and rng.random() < 0.75:
                a, b = rng.sample(others, 2)
            else:
                a = rng.choice(others)
                b = speaker_idx
            claim_a = rng.choice([True, False])
            claim_b = rng.choice([True, False])

            if kind == "and":
                fn = _make_and(a, b, claim_a, claim_b)
                text = (
                    f"{names[a]} is a {_role_word(claim_a)} and "
                    f"{names[b]} is a {_role_word(claim_b)}."
                )
            elif kind == "or":
                fn = _make_or(a, b, claim_a, claim_b)
                text = (
                    f"Either {names[a]} is a {_role_word(claim_a)} or "
                    f"{names[b]} is a {_role_word(claim_b)} (or both)."
                )
            elif kind == "implies":
                fn = _make_implies(a, b, claim_a, claim_b)
                text = (
                    f"If {names[a]} is a {_role_word(claim_a)}, then "
                    f"{names[b]} is a {_role_word(claim_b)}."
                )
            elif kind == "iff":
                fn = _make_iff(a, b)
                text = f"{names[a]} and {names[b]} are of the same type."
            else:
                fn = _make_xor(a, b)
                text = f"{names[a]} and {names[b]} are of different types."

            if fn(truth) == target_val:
                return Statement(text, fn)

    a = rng.choice(others)
    claim_a = truth[a] if target_val else (not truth[a])
    fn = _make_unary(a, claim_a)
    return Statement(f"{names[a]} is a {_role_word(claim_a)}.", fn)


def count_solutions(statements: list[Statement], n: int) -> list[tuple[bool, ...]]:
    """Exhaustively find all satisfying truth-table assignments in O(n * 2^n)."""
    solutions: list[tuple[bool, ...]] = []
    for mask in range(1 << n):
        assign = tuple(bool((mask >> i) & 1) for i in range(n))
        if all(statements[i].eval_fn(assign) == assign[i] for i in range(n)):
            solutions.append(assign)
            if len(solutions) > 1:
                return solutions
    return solutions


def generate_unique_puzzle(n: int, rng: random.Random) -> dict[str, Any]:
    """Generate a single synthetic K&K puzzle with strictly unique SAT solution (offline smoke/tests)."""
    if n < 2 or n > len(NAME_POOL):
        raise ValueError(f"n={n} out of supported range [2, {len(NAME_POOL)}].")

    for _ in range(2000):
        names = rng.sample(NAME_POOL, n)
        truth = tuple(rng.choice([True, False]) for _ in range(n))
        statements = [_sample_statement(rng, names, i, truth) for i in range(n)]
        sols = count_solutions(statements, n)
        if len(sols) == 1 and sols[0] == truth:
            lines = [
                "A very special island is inhabited only by knights and knaves. "
                "Knights always tell the truth, and knaves always lie.",
                f"You meet {n} inhabitants: {', '.join(names[:-1])}, and {names[-1]}.",
                *[
                    f'- {name} said: "{stmt.text}"'
                    for name, stmt in zip(names, statements, strict=True)
                ],
                "So who is a knight and who is a knave?",
            ]
            question = "\n".join(lines)
            solution = {name: _role_word(val) for name, val in zip(names, truth, strict=True)}
            sig = hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]
            return {
                "n_people": n,
                "question": question,
                "solution": solution,
                "signature": sig,
            }
    raise RuntimeError(f"Failed to sample a unique SAT K&K puzzle for n={n}.")


def build_kk_split(
    counts_by_n: dict[int, int],
    seed: int,
    template: str,
    use_one_shot_n2: bool,
    split: str,
    forbidden_signatures: set[str] | None = None,
) -> tuple[pd.DataFrame, set[str]]:
    """Generate an offline synthetic K&K split in verl Parquet schema (used by smoke_e2e & CPU tests)."""
    rng = random.Random(seed)
    seen = set(forbidden_signatures or set())
    new_sigs: set[str] = set()
    rows: list[dict[str, Any]] = []

    for n, count in sorted(counts_by_n.items()):
        generated = 0
        while generated < count:
            puzzle = generate_unique_puzzle(int(n), rng)
            sig = puzzle["signature"]
            if sig in seen:
                continue
            seen.add(sig)
            new_sigs.add(sig)
            generated += 1

            prompt_id = f"kk_{split}_n{n}_{generated:05d}"
            rendered = render_prompt(
                puzzle["question"],
                task="kk",
                template=template,
                use_one_shot_n2=use_one_shot_n2,
            )
            messages = build_prompt_messages(
                puzzle["question"],
                task="kk",
                template=template,
                use_one_shot_n2=use_one_shot_n2,
            )
            difficulty = f"n={n}" if int(n) <= 6 else f"n={n}_ood"
            rows.append(
                {
                    "data_source": "kk",
                    "prompt": messages,
                    "prompt_text": rendered,
                    "ability": "logic",
                    "reward_model": {
                        "style": "rule",
                        "ground_truth": json.dumps(puzzle["solution"], sort_keys=True),
                    },
                    "extra_info": {
                        "prompt_id": prompt_id,
                        "split": split,
                        "difficulty": difficulty,
                        "n_people": int(n),
                        "perturbation": "none",
                        "signature": sig,
                        "question": puzzle["question"],
                    },
                }
            )

    if split == "train":
        rng.shuffle(rows)

    return pd.DataFrame(rows), new_sigs


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Build official K-and-K train/val/full/perturbed Parquets (or synthetic smoke Parquets)."""
    template = str(cfg.task.template)
    use_one_shot = bool(cfg.task.use_one_shot_n2)
    out_train = Path(cfg.task.train_file)
    out_val = Path(cfg.task.val_file)
    out_train.parent.mkdir(parents=True, exist_ok=True)
    out_val.parent.mkdir(parents=True, exist_ok=True)

    val_counts = {int(k): int(v) for k, v in cfg.task.val_counts_by_n.items()}
    train_counts = {int(n): int(cfg.task.train_per_n) for n in cfg.task.train_n_counts}

    if not bool(cfg.task.get("use_hf_dataset", True)):
        val_df, val_sigs = build_kk_split(
            counts_by_n=val_counts,
            seed=int(cfg.task.val_seed),
            template=template,
            use_one_shot_n2=use_one_shot,
            split="val",
        )
        train_df, _ = build_kk_split(
            counts_by_n=train_counts,
            seed=int(cfg.task.train_seed),
            template=template,
            use_one_shot_n2=use_one_shot,
            split="train",
            forbidden_signatures=val_sigs,
        )
        val_df.to_parquet(out_val, index=False)
        train_df.to_parquet(out_train, index=False)
        print(f"[build_kk] Wrote {len(train_df)} synthetic smoke train puzzles -> {out_train}")
        print(f"[build_kk] Wrote {len(val_df)} synthetic smoke val puzzles   -> {out_val}")
        return

    from datasets import load_dataset

    hf_repo = str(cfg.task.get("hf_repo", "K-and-K/knights-and-knaves"))
    train_ds = load_dataset(hf_repo, "train")
    test_ds = load_dataset(hf_repo, "test")

    train_records = sample_hf_kk_by_n(train_ds, train_counts, seed=int(cfg.task.train_seed))
    rng = random.Random(int(cfg.task.train_seed))
    rng.shuffle(train_records)
    train_df = format_hf_kk_rows(
        train_records,
        template=template,
        use_one_shot_n2=use_one_shot,
        split="train",
    )

    val_records = sample_hf_kk_by_n(test_ds, val_counts, seed=int(cfg.task.val_seed))
    val_df = format_hf_kk_rows(
        val_records,
        template=template,
        use_one_shot_n2=use_one_shot,
        split="val_200",
    )

    train_df.to_parquet(out_train, index=False)
    val_df.to_parquet(out_val, index=False)
    print(f"[build_kk] Wrote {len(train_df)} official K-and-K train puzzles -> {out_train}")
    print(f"[build_kk] Wrote {len(val_df)} official K-and-K val_200 puzzles -> {out_val}")

    full_val = cfg.task.get("full_val_file")
    if full_val is not None and str(full_val).lower() != "none":
        full_counts = {n: len(test_ds[f"{n}ppl"]) for n in (3, 4, 5, 6, 7, 8)}
        full_records = sample_hf_kk_by_n(test_ds, full_counts, seed=int(cfg.task.val_seed))
        full_df = format_hf_kk_rows(
            full_records,
            template=template,
            use_one_shot_n2=use_one_shot,
            split="test_full",
        )
        out_full = Path(str(full_val))
        out_full.parent.mkdir(parents=True, exist_ok=True)
        full_df.to_parquet(out_full, index=False)
        print(f"[build_kk] Wrote {len(full_df)} official K-and-K test_full puzzles -> {out_full}")

    pert_file = cfg.task.get("perturbed_val_file")
    if pert_file is not None and str(pert_file).lower() != "none":
        pert_repo = str(cfg.task.get("hf_perturbed_repo", "K-and-K/perturbed-knights-and-knaves"))
        pert_ds = load_dataset(pert_repo, "test")
        pert_splits = [
            str(s)
            for s in cfg.task.get(
                "perturbed_splits", ["random_pair", "flip_role", "perturbed_leaf"]
            )
        ]
        pert_counts = {
            int(k): int(v) for k, v in cfg.task.get("perturbed_counts_by_n", {6: 25, 7: 25}).items()
        }
        pert_dfs: list[pd.DataFrame] = []
        for idx, p_split in enumerate(pert_splits):
            p_recs = sample_hf_perturbed_kk(
                pert_ds,
                perturbation=p_split,
                counts_by_n=pert_counts,
                seed=int(cfg.task.val_seed) + 100 * (idx + 1),
            )
            pert_dfs.append(
                format_hf_kk_rows(
                    p_recs,
                    template=template,
                    use_one_shot_n2=use_one_shot,
                    split="perturbed",
                    perturbation=p_split,
                )
            )
        pert_df = pd.concat(pert_dfs, ignore_index=True)
        out_pert = Path(str(pert_file))
        out_pert.parent.mkdir(parents=True, exist_ok=True)
        pert_df.to_parquet(out_pert, index=False)
        print(
            f"[build_kk] Wrote {len(pert_df)} official perturbed K-and-K puzzles "
            f"({', '.join(pert_splits)}) -> {out_pert}"
        )


if __name__ == "__main__":
    main()
