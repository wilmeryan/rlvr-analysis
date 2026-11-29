"""Deterministic procedural Knights & Knaves SAT puzzle generator (Logic-RL / Xie et al. style).

Guarantees:
- Every generated puzzle has a strictly unique satisfying truth-table assignment (verified by exact
  exhaustive search over all 2^n assignments).
- Zero overlap between training (16,000 puzzles across n∈{3,4,5,6}) and validation (200 puzzles
  across n∈{3,4,5,6} + OOD n=7).
- Names are strictly disjoint from the n=2 1-shot example names (Zoe, Liam).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig

from rlvr_analysis.data.templates import render_prompt

# Disjoint from KK_ONE_SHOT_N2 names ("Zoe", "Liam")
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


def _role_word(is_knight: bool, role_pair: tuple[str, str] = ("knight", "knave")) -> str:
    return role_pair[0] if is_knight else role_pair[1]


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
    role_pair: tuple[str, str] = ("knight", "knave"),
) -> Statement:
    """Sample a propositional statement whose truth value matches truth[speaker_idx]."""
    n = len(names)
    target_val = truth[speaker_idx]

    # Pick 1 or 2 targets (prefer mentioning other inhabitants to couple the truth table)
    others = [i for i in range(n) if i != speaker_idx]
    for _ in range(32):
        kind = rng.choice(["unary", "and", "or", "implies", "iff", "xor"])
        if kind == "unary":
            a = rng.choice(others)
            claim_a = rng.choice([True, False])
            fn = _make_unary(a, claim_a)
            if fn(truth) == target_val:
                return Statement(f"{names[a]} is a {_role_word(claim_a, role_pair)}.", fn)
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
                    f"{names[a]} is a {_role_word(claim_a, role_pair)} and "
                    f"{names[b]} is a {_role_word(claim_b, role_pair)}."
                )
            elif kind == "or":
                fn = _make_or(a, b, claim_a, claim_b)
                text = (
                    f"Either {names[a]} is a {_role_word(claim_a, role_pair)} or "
                    f"{names[b]} is a {_role_word(claim_b, role_pair)} (or both)."
                )
            elif kind == "implies":
                fn = _make_implies(a, b, claim_a, claim_b)
                text = (
                    f"If {names[a]} is a {_role_word(claim_a, role_pair)}, then "
                    f"{names[b]} is a {_role_word(claim_b, role_pair)}."
                )
            elif kind == "iff":
                fn = _make_iff(a, b)
                text = f"{names[a]} and {names[b]} are of the same type."
            else:  # xor
                fn = _make_xor(a, b)
                text = f"{names[a]} and {names[b]} are of different types."

            if fn(truth) == target_val:
                return Statement(text, fn)

    # Guaranteed fallback unary statement
    a = rng.choice(others)
    claim_a = truth[a] if target_val else (not truth[a])
    fn = _make_unary(a, claim_a)
    return Statement(f"{names[a]} is a {_role_word(claim_a, role_pair)}.", fn)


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


def generate_unique_puzzle(
    n: int,
    rng: random.Random,
    role_pair: tuple[str, str] = ("knight", "knave"),
) -> dict:
    """Generate a single K&K puzzle with n characters and a strictly unique SAT solution."""
    if n < 2 or n > len(NAME_POOL):
        raise ValueError(f"n={n} out of supported range [2, {len(NAME_POOL)}].")

    role_true, role_false = role_pair
    is_custom_roles = (role_true.lower(), role_false.lower()) != ("knight", "knave")

    for _ in range(2000):
        names = rng.sample(NAME_POOL, n)
        truth = tuple(rng.choice([True, False]) for _ in range(n))
        statements = [
            _sample_statement(rng, names, i, truth, role_pair=role_pair) for i in range(n)
        ]
        sols = count_solutions(statements, n)
        if len(sols) == 1 and sols[0] == truth:
            lines: list[str] = []
            if is_custom_roles:
                lines.append(
                    f"On this island, every inhabitant is either a {role_true} "
                    f"({role_true}s always tell the truth) or a {role_false} "
                    f"({role_false}s always lie)."
                )
            lines.append(f"You meet {n} inhabitants: {', '.join(names[:-1])}, and {names[-1]}.")
            for name, stmt in zip(names, statements, strict=True):
                lines.append(f'- {name} said: "{stmt.text}"')
            lines.append(f"Determine whether each inhabitant is a {role_true} or a {role_false}.")
            question = "\n".join(lines)
            solution = {
                name: _role_word(val, role_pair) for name, val in zip(names, truth, strict=True)
            }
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
    role_pair: tuple[str, str] = ("knight", "knave"),
) -> tuple[pd.DataFrame, set[str]]:
    """Generate a deduplicated, verified K&K dataset split in verl Parquet schema."""
    rng = random.Random(seed)
    seen = set(forbidden_signatures or set())
    new_sigs: set[str] = set()
    rows: list[dict] = []
    is_custom_roles = (role_pair[0].lower(), role_pair[1].lower()) != ("knight", "knave")

    for n, count in sorted(counts_by_n.items()):
        generated = 0
        while generated < count:
            puzzle = generate_unique_puzzle(int(n), rng, role_pair=role_pair)
            sig = puzzle["signature"]
            if sig in seen:
                continue
            seen.add(sig)
            new_sigs.add(sig)
            generated += 1

            suffix = "_iso" if is_custom_roles else ""
            prompt_id = f"kk_{split}_n{n}{suffix}_{generated:05d}"
            rendered = render_prompt(
                puzzle["question"],
                task="kk",
                template=template,
                use_one_shot_n2=(False if is_custom_roles else use_one_shot_n2),
            )
            if is_custom_roles:
                difficulty = f"n={n}_iso"
            else:
                difficulty = f"n={n}" if int(n) <= 6 else f"n={n}_ood"
            rows.append(
                {
                    "data_source": "kk",
                    "prompt": [{"role": "user", "content": rendered}],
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
                        "signature": sig,
                        "question": puzzle["question"],
                    },
                }
            )

    # Deterministic shuffle for training mixes across n=3..6
    if split == "train":
        rng.shuffle(rows)

    return pd.DataFrame(rows), new_sigs


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Build 16k unique K&K training puzzles (n=3..6), val_200 (n=3..7), and stress val (n=8 + Iso)."""
    out_train = Path(cfg.task.train_file)
    out_val = Path(cfg.task.val_file)
    out_train.parent.mkdir(parents=True, exist_ok=True)

    # Generate validation set FIRST so its signatures are strictly excluded from train
    val_counts = {int(k): int(v) for k, v in cfg.task.val_counts_by_n.items()}
    val_df, val_sigs = build_kk_split(
        counts_by_n=val_counts,
        seed=int(cfg.task.val_seed),
        template=str(cfg.task.template),
        use_one_shot_n2=bool(cfg.task.use_one_shot_n2),
        split="val",
    )

    train_counts = {int(n): int(cfg.task.train_per_n) for n in cfg.task.train_n_counts}
    train_df, train_sigs = build_kk_split(
        counts_by_n=train_counts,
        seed=int(cfg.task.train_seed),
        template=str(cfg.task.template),
        use_one_shot_n2=bool(cfg.task.use_one_shot_n2),
        split="train",
        forbidden_signatures=val_sigs,
    )

    val_df.to_parquet(out_val, index=False)
    train_df.to_parquet(out_train, index=False)
    print(f"[build_kk] Wrote {len(train_df)} train puzzles -> {out_train}")
    print(f"[build_kk] Wrote {len(val_df)} val puzzles   -> {out_val}")

    stress_file = cfg.task.get("stress_val_file")
    if stress_file is not None and str(stress_file).lower() != "none":
        ood_counts = {
            int(k): int(v) for k, v in cfg.task.get("stress_ood_counts_by_n", {8: 50}).items()
        }
        iso_counts = {
            int(k): int(v)
            for k, v in cfg.task.get("stress_iso_counts_by_n", {6: 25, 7: 25}).items()
        }
        all_forbidden = val_sigs | train_sigs
        ood_df, ood_sigs = build_kk_split(
            counts_by_n=ood_counts,
            seed=int(cfg.task.val_seed) + 100,
            template=str(cfg.task.template),
            use_one_shot_n2=bool(cfg.task.use_one_shot_n2),
            split="stress",
            forbidden_signatures=all_forbidden,
        )
        iso_df, _ = build_kk_split(
            counts_by_n=iso_counts,
            seed=int(cfg.task.val_seed) + 200,
            template=str(cfg.task.template),
            use_one_shot_n2=False,
            split="stress",
            forbidden_signatures=all_forbidden | ood_sigs,
            role_pair=("vexon", "lorg"),
        )
        stress_df = pd.concat([ood_df, iso_df], ignore_index=True)
        out_stress = Path(stress_file)
        out_stress.parent.mkdir(parents=True, exist_ok=True)
        stress_df.to_parquet(out_stress, index=False)
        print(f"[build_kk] Wrote {len(stress_df)} stress puzzles (OOD n=8 + Iso) -> {out_stress}")


if __name__ == "__main__":
    main()
