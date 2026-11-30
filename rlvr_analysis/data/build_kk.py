"""Official Knights & Knaves dataset builder (`K-and-K/knights-and-knaves` + `perturbed-knights-and-knaves`)
plus a self-contained deterministic SAT generator for offline CPU unit tests and `smoke_e2e`.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import hydra
import pandas as pd
from omegaconf import DictConfig

from rlvr_analysis.config import EnvSettings, get_logger, optional_path
from rlvr_analysis.constants import (
    ABILITY_LOGIC,
    CONFIGS_DIR,
    HF_KK_PERTURBED_REPO,
    HF_KK_REPO,
    HF_TEST_SPLIT,
    HF_TRAIN_SPLIT,
    HYDRA_CONFIG_NAME,
    KK_DEFAULT_PERTURBED_COUNTS_BY_N,
    KK_FULL_TEST_NS,
    NO_PERTURBATION,
    TEXT_ENCODING,
    DataSplit,
    KKRole,
    PerturbationSplit,
    PromptTemplate,
    StrEnumBase,
    TaskName,
    kk_difficulty_label,
    kk_hf_split_name,
)
from rlvr_analysis.data.templates import build_prompt_messages, render_prompt
from rlvr_analysis.schemas import (
    DatasetRow,
    KKExtraInfo,
    KKPuzzle,
    RewardModelSpec,
    dataset_frame,
)

logger = get_logger(__name__)

# Disjoint from KK_ONE_SHOT_N2 names ("Zoe", "Bram") for offline synthetic smoke/unit tests
NAME_POOL: tuple[str, ...] = (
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
)

_NON_STANDARD_ROLE_PERTURBATIONS: frozenset[str] = frozenset(
    {PerturbationSplit.RANDOM_PAIR.value, PerturbationSplit.FLIP_ROLE.value}
)
_SIGNATURE_HEX_CHARS = 16
_MAX_STATEMENT_ATTEMPTS = 32
_MAX_PUZZLE_ATTEMPTS = 2000


class HFKKKey:
    """Field names of raw `K-and-K/knights-and-knaves` HuggingFace records."""

    QUIZ = "quiz"
    NAMES = "names"
    SOLUTION = "solution"
    ROLE_MAP = "knight_knave"
    INDEX = "index"


class StatementKind(StrEnumBase):
    UNARY = "unary"
    AND = "and"
    OR = "or"
    IMPLIES = "implies"
    IFF = "iff"
    XOR = "xor"


def puzzle_signature(question: str) -> str:
    """Stable content hash used to guarantee zero train/val puzzle overlap."""
    return hashlib.sha256(question.encode(TEXT_ENCODING)).hexdigest()[:_SIGNATURE_HEX_CHARS]


def _kk_dataset_row(
    *,
    question: str,
    solution: dict[str, str],
    template: PromptTemplate,
    use_one_shot_n2: bool,
    extra_info: KKExtraInfo,
) -> DatasetRow:
    return DatasetRow(
        data_source=TaskName.KK.value,
        prompt=build_prompt_messages(
            question, task=TaskName.KK, template=template, use_one_shot_n2=use_one_shot_n2
        ),
        prompt_text=render_prompt(
            question, task=TaskName.KK, template=template, use_one_shot_n2=use_one_shot_n2
        ),
        ability=ABILITY_LOGIC,
        reward_model=RewardModelSpec(ground_truth=json.dumps(solution, sort_keys=True)),
        extra_info=extra_info,
    )


def extract_hf_kk_solution(rec: dict[str, Any]) -> dict[str, str]:
    """Map official K-and-K `names`, `solution` booleans, and `knight_knave` role map to `{name: role}`."""
    names = [str(x) for x in rec[HFKKKey.NAMES]]
    sol_bools = [bool(x) for x in rec[HFKKKey.SOLUTION]]
    kk_map = rec[HFKKKey.ROLE_MAP]
    role_true = str(kk_map[KKRole.KNIGHT.value]).strip().lower()
    role_false = str(kk_map[KKRole.KNAVE.value]).strip().lower()
    return {
        name: (role_true if is_true else role_false)
        for name, is_true in zip(names, sol_bools, strict=True)
    }


def format_hf_kk_rows(
    records: list[dict[str, Any]],
    template: PromptTemplate | str,
    use_one_shot_n2: bool,
    split: DataSplit | str,
    perturbation: PerturbationSplit | str | None = None,
) -> pd.DataFrame:
    """Convert official HuggingFace `K-and-K` records into `verl`-compatible Parquet rows."""
    tpl = PromptTemplate(template)
    pert_str = str(perturbation) if perturbation else None
    effective_one_shot = (
        False if pert_str in _NON_STANDARD_ROLE_PERTURBATIONS else bool(use_one_shot_n2)
    )

    rows: list[DatasetRow] = []
    for idx, rec in enumerate(records):
        quiz = str(rec[HFKKKey.QUIZ]).strip()
        n = len(rec[HFKKKey.NAMES])
        src_idx = int(rec.get(HFKKKey.INDEX, idx))
        prefix = pert_str if pert_str else split

        rows.append(
            _kk_dataset_row(
                question=quiz,
                solution=extract_hf_kk_solution(rec),
                template=tpl,
                use_one_shot_n2=effective_one_shot,
                extra_info=KKExtraInfo(
                    prompt_id=f"kk_{prefix}_n{n}_{src_idx:04d}",
                    split=str(split),
                    difficulty=kk_difficulty_label(n, pert_str),
                    n_people=n,
                    perturbation=pert_str or NO_PERTURBATION,
                    signature=puzzle_signature(quiz),
                    question=quiz,
                ),
            )
        )
    return dataset_frame(rows)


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
        split_key = kk_hf_split_name(n)
        pool = [dict(r) for r in ds_by_split[split_key]]
        if count > len(pool):
            raise ValueError(
                f"Requested {count} puzzles from '{split_key}', only {len(pool)} available."
            )
        if count < len(pool):
            random.Random(seed + int(n)).shuffle(pool)
            pool = pool[:count]
        selected.extend(pool)
    return selected


def sample_hf_perturbed_kk(
    pert_ds: Any,
    perturbation: PerturbationSplit | str,
    counts_by_n: dict[int, int],
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically sample `count` puzzles per `n` from `K-and-K/perturbed-knights-and-knaves`."""
    pert_key = str(PerturbationSplit(perturbation))
    by_n: dict[int, list[dict[str, Any]]] = {}
    for rec in pert_ds[pert_key]:
        row = dict(rec)
        by_n.setdefault(len(row[HFKKKey.NAMES]), []).append(row)

    selected: list[dict[str, Any]] = []
    for n, count in sorted(counts_by_n.items()):
        if count <= 0:
            continue
        pool = list(by_n.get(int(n), []))
        if count > len(pool):
            raise ValueError(
                f"Requested {count} puzzles for ({pert_key}, n={n}), only {len(pool)} available."
            )
        random.Random(seed + int(n)).shuffle(pool)
        selected.extend(pool[:count])
    return selected


def generate_unique_puzzle(n: int, rng: random.Random) -> KKPuzzle:
    """Generate a synthetic K&K puzzle with strictly unique SAT solution (offline smoke/CPU tests)."""
    if n < 2 or n > len(NAME_POOL):
        raise ValueError(f"n={n} out of supported range [2, {len(NAME_POOL)}].")

    StatementEval = Callable[[tuple[bool, ...]], bool]

    def _role(val: bool) -> str:
        return KKRole.KNIGHT.value if val else KKRole.KNAVE.value

    def _sample_stmt(
        names: list[str], speaker_idx: int, truth: tuple[bool, ...]
    ) -> tuple[str, StatementEval]:
        target_val = truth[speaker_idx]
        others = [i for i in range(n) if i != speaker_idx]
        for _ in range(_MAX_STATEMENT_ATTEMPTS):
            kind = rng.choice(list(StatementKind))
            if kind is StatementKind.UNARY:
                a = rng.choice(others)
                ca = rng.choice([True, False])

                def _fn_unary(assign: tuple[bool, ...], a: int = a, ca: bool = ca) -> bool:
                    return assign[a] == ca

                fn: StatementEval = _fn_unary
            else:
                a, b = (
                    rng.sample(others, 2)
                    if (len(others) >= 2 and rng.random() < 0.75)
                    else (rng.choice(others), speaker_idx)
                )
                ca, cb = rng.choice([True, False]), rng.choice([True, False])
                if kind is StatementKind.AND:
                    text = f"{names[a]} is a {_role(ca)} and {names[b]} is a {_role(cb)}."

                    def _fn_and(
                        assign: tuple[bool, ...],
                        a: int = a,
                        b: int = b,
                        ca: bool = ca,
                        cb: bool = cb,
                    ) -> bool:
                        return assign[a] == ca and assign[b] == cb

                    fn = _fn_and
                elif kind is StatementKind.OR:
                    text = f"Either {names[a]} is a {_role(ca)} or {names[b]} is a {_role(cb)} (or both)."

                    def _fn_or(
                        assign: tuple[bool, ...],
                        a: int = a,
                        b: int = b,
                        ca: bool = ca,
                        cb: bool = cb,
                    ) -> bool:
                        return assign[a] == ca or assign[b] == cb

                    fn = _fn_or
                elif kind is StatementKind.IMPLIES:
                    text = f"If {names[a]} is a {_role(ca)}, then {names[b]} is a {_role(cb)}."

                    def _fn_imp(
                        assign: tuple[bool, ...],
                        a: int = a,
                        b: int = b,
                        ca: bool = ca,
                        cb: bool = cb,
                    ) -> bool:
                        return (assign[a] != ca) or (assign[b] == cb)

                    fn = _fn_imp
                elif kind is StatementKind.IFF:
                    text = f"{names[a]} and {names[b]} are of the same type."

                    def _fn_iff(assign: tuple[bool, ...], a: int = a, b: int = b) -> bool:
                        return assign[a] == assign[b]

                    fn = _fn_iff
                else:
                    text = f"{names[a]} and {names[b]} are of different types."

                    def _fn_xor(assign: tuple[bool, ...], a: int = a, b: int = b) -> bool:
                        return assign[a] != assign[b]

                    fn = _fn_xor

                if fn(truth) == target_val:
                    return text, fn
                continue

            if fn(truth) == target_val:
                return f"{names[a]} is a {_role(ca)}.", fn

        a = rng.choice(others)
        ca = truth[a] if target_val else (not truth[a])

        def _fn_fallback(assign: tuple[bool, ...], a: int = a, ca: bool = ca) -> bool:
            return assign[a] == ca

        return f"{names[a]} is a {_role(ca)}.", _fn_fallback

    for _ in range(_MAX_PUZZLE_ATTEMPTS):
        names = rng.sample(list(NAME_POOL), n)
        truth = tuple(rng.choice([True, False]) for _ in range(n))
        stmts = [_sample_stmt(names, i, truth) for i in range(n)]

        solutions: list[tuple[bool, ...]] = []
        for mask in range(1 << n):
            assign = tuple(bool((mask >> i) & 1) for i in range(n))
            if all(stmts[i][1](assign) == assign[i] for i in range(n)):
                solutions.append(assign)
                if len(solutions) > 1:
                    break

        if len(solutions) == 1 and solutions[0] == truth:
            question = "\n".join(
                [
                    "A very special island is inhabited only by knights and knaves. "
                    "Knights always tell the truth, and knaves always lie.",
                    f"You meet {n} inhabitants: {', '.join(names[:-1])}, and {names[-1]}.",
                    *[
                        f'- {name} said: "{txt}"'
                        for name, (txt, _) in zip(names, stmts, strict=True)
                    ],
                    "So who is a knight and who is a knave?",
                ]
            )
            return KKPuzzle(
                n_people=n,
                question=question,
                solution={name: _role(val) for name, val in zip(names, truth, strict=True)},
                signature=puzzle_signature(question),
            )

    raise RuntimeError(f"Failed to sample a unique SAT K&K puzzle for n={n}.")


def build_kk_split(
    counts_by_n: dict[int, int],
    seed: int,
    template: PromptTemplate | str,
    use_one_shot_n2: bool,
    split: DataSplit | str,
    forbidden_signatures: set[str] | None = None,
) -> tuple[pd.DataFrame, set[str]]:
    """Generate an offline synthetic K&K split in verl Parquet schema (smoke_e2e & CPU tests)."""
    tpl = PromptTemplate(template)
    rng = random.Random(seed)
    seen = set(forbidden_signatures or set())
    new_sigs: set[str] = set()
    rows: list[DatasetRow] = []

    for n, count in sorted(counts_by_n.items()):
        generated = 0
        while generated < count:
            puzzle = generate_unique_puzzle(int(n), rng)
            if puzzle.signature in seen:
                continue
            seen.add(puzzle.signature)
            new_sigs.add(puzzle.signature)
            generated += 1

            rows.append(
                _kk_dataset_row(
                    question=puzzle.question,
                    solution=puzzle.solution,
                    template=tpl,
                    use_one_shot_n2=use_one_shot_n2,
                    extra_info=KKExtraInfo(
                        prompt_id=f"kk_{split}_n{n}_{generated:05d}",
                        split=str(split),
                        difficulty=kk_difficulty_label(int(n)),
                        n_people=int(n),
                        perturbation=NO_PERTURBATION,
                        signature=puzzle.signature,
                        question=puzzle.question,
                    ),
                )
            )

    if split == DataSplit.TRAIN:
        rng.shuffle(rows)

    return dataset_frame(rows), new_sigs


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name=HYDRA_CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    """Build official K-and-K train/val/full/perturbed Parquets (or synthetic smoke Parquets)."""
    tpl = PromptTemplate(cfg.task.template)
    use_one_shot = bool(cfg.task.use_one_shot_n2)
    out_train = Path(str(cfg.task.train_file))
    out_val = Path(str(cfg.task.val_file))
    out_train.parent.mkdir(parents=True, exist_ok=True)
    out_val.parent.mkdir(parents=True, exist_ok=True)

    val_counts = {int(k): int(v) for k, v in cfg.task.val_counts_by_n.items()}
    train_counts = {int(n): int(cfg.task.train_per_n) for n in cfg.task.train_n_counts}

    if not bool(cfg.task.get("use_hf_dataset", True)):
        val_df, val_sigs = build_kk_split(
            counts_by_n=val_counts,
            seed=int(cfg.task.val_seed),
            template=tpl,
            use_one_shot_n2=use_one_shot,
            split=DataSplit.VAL,
        )
        train_df, _ = build_kk_split(
            counts_by_n=train_counts,
            seed=int(cfg.task.train_seed),
            template=tpl,
            use_one_shot_n2=use_one_shot,
            split=DataSplit.TRAIN,
            forbidden_signatures=val_sigs,
        )
        val_df.to_parquet(out_val, index=False)
        train_df.to_parquet(out_train, index=False)
        logger.info("Wrote %d synthetic smoke train puzzles -> %s", len(train_df), out_train)
        logger.info("Wrote %d synthetic smoke val puzzles -> %s", len(val_df), out_val)
        return

    EnvSettings().apply_runtime_env(create_cache_dirs=True)
    from datasets import load_dataset

    hf_repo = str(cfg.task.get("hf_repo", HF_KK_REPO))
    train_ds = load_dataset(hf_repo, HF_TRAIN_SPLIT)
    test_ds = load_dataset(hf_repo, HF_TEST_SPLIT)

    train_records = sample_hf_kk_by_n(train_ds, train_counts, seed=int(cfg.task.train_seed))
    random.Random(int(cfg.task.train_seed)).shuffle(train_records)
    train_df = format_hf_kk_rows(
        train_records, template=tpl, use_one_shot_n2=use_one_shot, split=DataSplit.TRAIN
    )
    val_df = format_hf_kk_rows(
        sample_hf_kk_by_n(test_ds, val_counts, seed=int(cfg.task.val_seed)),
        template=tpl,
        use_one_shot_n2=use_one_shot,
        split=DataSplit.VAL_200,
    )

    train_df.to_parquet(out_train, index=False)
    val_df.to_parquet(out_val, index=False)
    logger.info("Wrote %d official K-and-K train puzzles -> %s", len(train_df), out_train)
    logger.info("Wrote %d official K-and-K val_200 puzzles -> %s", len(val_df), out_val)

    out_full = optional_path(cfg.task.get("full_val_file"))
    if out_full is not None:
        full_counts = {n: len(test_ds[kk_hf_split_name(n)]) for n in KK_FULL_TEST_NS}
        full_df = format_hf_kk_rows(
            sample_hf_kk_by_n(test_ds, full_counts, seed=int(cfg.task.val_seed)),
            template=tpl,
            use_one_shot_n2=use_one_shot,
            split=DataSplit.TEST_FULL,
        )
        out_full.parent.mkdir(parents=True, exist_ok=True)
        full_df.to_parquet(out_full, index=False)
        logger.info("Wrote %d official K-and-K test_full puzzles -> %s", len(full_df), out_full)

    out_pert = optional_path(cfg.task.get("perturbed_val_file"))
    if out_pert is not None:
        pert_repo = str(cfg.task.get("hf_perturbed_repo", HF_KK_PERTURBED_REPO))
        pert_ds = load_dataset(pert_repo, HF_TEST_SPLIT)
        pert_splits = [
            PerturbationSplit(s) for s in cfg.task.get("perturbed_splits", list(PerturbationSplit))
        ]
        pert_counts = {
            int(k): int(v)
            for k, v in cfg.task.get(
                "perturbed_counts_by_n", KK_DEFAULT_PERTURBED_COUNTS_BY_N
            ).items()
        }
        pert_dfs = [
            format_hf_kk_rows(
                sample_hf_perturbed_kk(
                    pert_ds,
                    perturbation=p_split,
                    counts_by_n=pert_counts,
                    seed=int(cfg.task.val_seed) + 100 * (idx + 1),
                ),
                template=tpl,
                use_one_shot_n2=use_one_shot,
                split=DataSplit.PERTURBED,
                perturbation=p_split,
            )
            for idx, p_split in enumerate(pert_splits)
        ]
        pert_df = pd.concat(pert_dfs, ignore_index=True)
        out_pert.parent.mkdir(parents=True, exist_ok=True)
        pert_df.to_parquet(out_pert, index=False)
        logger.info(
            "Wrote %d official perturbed K-and-K puzzles (%s) -> %s",
            len(pert_df),
            ", ".join(str(s) for s in pert_splits),
            out_pert,
        )


if __name__ == "__main__":
    main()
