"""Typed Pydantic schemas for every record the pipeline produces or exchanges.

Field names and order are the on-disk contract for `lora_stats.jsonl`, `metrics.jsonl`,
`runs/evals/*/{rollouts.jsonl,summary.json}`, autopsy reports, and the `verl` Parquet datasets
(Posts 2 & 3 read these without re-running), so rename fields only with a migration.

Raw third-party dumps (`verl` rollout JSONL) are deliberately *not* validated here: they are read
through the tolerant accessors at the bottom of this module so a schema drift upstream can never
crash a live training watcher.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from rlvr_analysis.constants import (
    NO_PERTURBATION,
    REWARD_STYLE_RULE,
    SPECIAL_STOP_TOKENS,
    TEXT_ENCODING,
    UNKNOWN_LABEL,
    ChatRole,
    FailureMode,
    LayerBand,
    is_pass,
)
from rlvr_analysis.io_utils import JsonRow


def _rounded(ndigits: int) -> AfterValidator:
    return AfterValidator(lambda v: None if v is None else round(v, ndigits))


Rounded1 = Annotated[float, _rounded(1)]
Rounded4 = Annotated[float, _rounded(4)]
Rounded6 = Annotated[float, _rounded(6)]


class Record(BaseModel):
    """Immutable, strictly-keyed record with a stable JSON row representation."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    def to_row(self) -> JsonRow:
        """Serialize to a plain JSON-compatible dict (enums as values, aliases as keys)."""
        return self.model_dump(mode="json", by_alias=True)


class SparseRecord(Record):
    """Record whose optional fields are omitted from the row unless explicitly provided."""

    def to_row(self) -> JsonRow:
        return self.model_dump(mode="json", by_alias=True, exclude_unset=True)


# ---------------------------------------------------------------------------
# Prompt Stop Policies, Verifiers & Puzzles
# ---------------------------------------------------------------------------
class StopPolicy(Record):
    """Per-template stop policy separating special stop tokens (matched by ID) from text stops.

    Special tokens are stripped by vLLM when `skip_special_tokens=True` before string-stop
    matching, so they must never be passed via `SamplingParams(stop=...)`.
    """

    stop_tokens: tuple[str, ...]
    text_stops: tuple[str, ...] = ()
    include_text_stop_in_output: bool = False

    @model_validator(mode="after")
    def _validate_stop_separation(self) -> StopPolicy:
        if not self.stop_tokens:
            raise ValueError("StopPolicy must specify at least one special stop token.")
        if len(set(self.stop_tokens)) != len(self.stop_tokens):
            raise ValueError(f"Duplicate stop_tokens in StopPolicy: {self.stop_tokens}")
        unknown_tokens = [t for t in self.stop_tokens if t not in SPECIAL_STOP_TOKENS]
        if unknown_tokens:
            raise ValueError(
                f"stop_tokens must be registered special tokens in SPECIAL_STOP_TOKENS; "
                f"got {unknown_tokens}"
            )
        if len(set(self.text_stops)) != len(self.text_stops):
            raise ValueError(f"Duplicate text_stops in StopPolicy: {self.text_stops}")
        leaked_specials = [s for s in self.text_stops if s in SPECIAL_STOP_TOKENS]
        if leaked_specials:
            raise ValueError(
                f"Special tokens cannot be expressed as text_stops (use stop_tokens): "
                f"{leaked_specials}"
            )
        if self.include_text_stop_in_output and not self.text_stops:
            raise ValueError("include_text_stop_in_output=True requires non-empty text_stops.")
        return self


class VerifierResult(Record):
    """Pure binary 0/1 outcome plus the separately-logged `parse_ok` diagnostic."""

    score: float
    parse_ok: bool
    extracted: str | dict[str, str] | None = None

    @property
    def passed(self) -> bool:
        return is_pass(self.score)


class KKPuzzle(Record):
    """Synthetic Knights & Knaves puzzle with a unique SAT solution."""

    n_people: int
    question: str
    solution: dict[str, str]
    signature: str


# ---------------------------------------------------------------------------
# `verl` Parquet Dataset Rows
# ---------------------------------------------------------------------------
class DatasetRecord(BaseModel):
    """Dataset rows tolerate extra keys so older or hand-built Parquets still load."""

    model_config = ConfigDict(frozen=True, extra="ignore")


class ChatMessage(DatasetRecord):
    role: ChatRole
    content: str


class RewardModelSpec(DatasetRecord):
    style: str = REWARD_STYLE_RULE
    ground_truth: str


class KKExtraInfo(DatasetRecord):
    prompt_id: str
    split: str
    difficulty: str
    n_people: int
    perturbation: str = NO_PERTURBATION
    signature: str
    question: str


class MathExtraInfo(DatasetRecord):
    prompt_id: str
    split: str
    difficulty: str
    level: str
    subject: str
    question: str


class DatasetRow(DatasetRecord):
    """One `verl` `RLHFDataset` row (`prompt` for training, `prompt_text` for raw vLLM eval)."""

    data_source: str
    prompt: list[ChatMessage]
    prompt_text: str
    ability: str
    reward_model: RewardModelSpec
    extra_info: KKExtraInfo | MathExtraInfo

    def to_row(self) -> JsonRow:
        return self.model_dump(mode="json")


def dataset_frame(rows: list[DatasetRow]) -> pd.DataFrame:
    """Build the `verl`-compatible DataFrame written to Parquet by the dataset builders."""
    return pd.DataFrame([row.to_row() for row in rows])


def _to_builtin(value: Any) -> Any:
    """Recursively convert pandas/pyarrow round-tripped NumPy containers back to builtins."""
    if isinstance(value, np.ndarray):
        return [_to_builtin(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    return value


def dataset_rows_from_frame(df: pd.DataFrame) -> list[DatasetRow]:
    return [DatasetRow.model_validate(_to_builtin(rec)) for rec in df.to_dict(orient="records")]


def load_dataset_rows(path: Path) -> list[DatasetRow]:
    """Load and validate a dataset Parquet written by `build_math` / `build_kk`."""
    return dataset_rows_from_frame(pd.read_parquet(path))


# ---------------------------------------------------------------------------
# LoRA Adapters & Geometry Telemetry
# ---------------------------------------------------------------------------
class AdapterConfig(BaseModel):
    """The subset of PEFT's `adapter_config.json` that the diffing contract depends on."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    r: int
    lora_alpha: float
    target_modules: list[str] = Field(default_factory=list)

    @property
    def scaling(self) -> float:
        return self.lora_alpha / max(self.r, 1)


class InitAdapterMeta(SparseRecord):
    model: str
    rank: int
    alpha: int
    init_seed: int
    target_modules: list[str]
    init_mode: str | None = None
    a0_scale: Rounded6 | None = None
    geora_rho: Rounded6 | None = None
    geora_base_model_dir: str | None = None


class LoraModuleStats(Record):
    """Per-(layer, module) rotation, norm, and low-rank SVD telemetry (`lora_stats.jsonl`)."""

    step: int
    layer: int
    module: str
    rank: int
    alpha: float
    norm_B: Rounded6
    norm_A: Rounded6
    norm_A_delta: Rounded6
    cos_A_A0: Rounded6
    subspace_overlap_A0: Rounded6
    norm_BA: Rounded6
    sigma_1: Rounded6
    stable_rank: Rounded6


class LoraDiffRow(Record):
    """Per-(layer, module) comparison of two LoRA checkpoints (`rlvr lora-diff`)."""

    layer: int
    module: str
    norm_BA_a: Rounded6
    norm_BA_b: Rounded6
    cos_delta_W: Rounded6
    read_subspace_overlap: Rounded6


class LoraMaskSummary(Record):
    kept_modules: int
    zeroed_modules: int


class SvdModuleStepRow(Record):
    """Per-(step, layer, module) thin-QR SVD spectrum, lock-in, and A_0-escape row."""

    step: int
    layer: int
    band: LayerBand
    module: str
    rank: int
    alpha: float
    frobenius_norm: Rounded6
    singular_values: list[float]
    track1_energy_frac: Rounded6
    cum_energy_top1: Rounded6
    cum_energy_top2: Rounded6
    cum_energy_top4: Rounded6
    cum_energy_top8: Rounded6
    r_eff: Rounded6
    abs_cos_u_to_final: dict[str, Rounded6]
    abs_cos_v_to_final: dict[str, Rounded6]
    abs_cos_u_step: dict[str, Rounded6 | None]
    subspace_overlap_u_to_final: dict[str, Rounded6]
    raw_a_cos_to_a0: Rounded6 | None = None
    a0_subspace_energy_frac: Rounded6 | None = None


class SvdCompareRow(Record):
    """Per-(layer, module) comparison of two runs' final SVD modes (e.g. GRPO vs. MLE SFT)."""

    layer: int
    band: LayerBand
    module: str
    abs_cos_u1: Rounded6
    abs_cos_v1: Rounded6
    subspace_overlap_u: dict[str, Rounded6]
    r_eff_a: Rounded6
    r_eff_b: Rounded6
    track1_energy_a: Rounded6
    track1_energy_b: Rounded6


class SvdBridgeStratumStats(Record):
    """Per-stratum metrics for one static LoRA bridge variant."""

    n_prompts: int
    pass_at_1: Rounded4 = Field(alias="pass@1")
    pass_at_8: Rounded4 = Field(alias="pass@8")
    parse_ok_rate: Rounded4
    failure_modes: dict[str, int]


class SvdBridgeVariantSummary(Record):
    """Aggregated evaluation summary for one static LoRA bridge variant."""

    variant: str
    overall: SvdBridgeStratumStats
    by_stratum: dict[str, SvdBridgeStratumStats]


class SvdBridgeSummary(Record):
    """Full summary JSON contract for `rlvr eval-svd-bridge` (including null control)."""

    task: str
    val_file: str
    adapter: str
    mid_band: tuple[int, int]
    track1_scale: float
    chord_scale: float
    n_samples: int
    sampling_temperature: float = 1.0
    sampling_top_p: float = 1.0
    sampling_seed: int | None = None
    null_sampling_seed: int | None = None
    variant_seeds: dict[str, int] | None = None
    n_prompts: int
    stratum_counts: dict[str, int]
    variants: dict[str, SvdBridgeVariantSummary]
    unlocked_count: int
    unlocked_frac: Rounded4
    null_unlocked_count: int | None = None
    null_unlocked_frac: Rounded4 | None = None
    net_unlocked_frac: Rounded4 | None = None
    oracle_routed_pass_at_1: Rounded4 = Field(alias="oracle_routed_pass@1")
    oracle_routed_pass_at_8: Rounded4 = Field(alias="oracle_routed_pass@8")
    null_oracle_routed_pass_at_1: Rounded4 | None = Field(
        default=None, alias="null_oracle_routed_pass@1"
    )
    null_oracle_routed_pass_at_8: Rounded4 | None = Field(
        default=None, alias="null_oracle_routed_pass@8"
    )
    net_oracle_gain_pass_at_1: Rounded4 | None = Field(default=None, alias="net_oracle_gain_pass@1")
    net_oracle_gain_pass_at_8: Rounded4 | None = Field(default=None, alias="net_oracle_gain_pass@8")
    oracle_routed_by_stratum: dict[str, dict[str, Rounded4]]
    null_oracle_routed_by_stratum: dict[str, dict[str, Rounded4]] | None = None


# ---------------------------------------------------------------------------
# Training & Replay Metrics
# ---------------------------------------------------------------------------
class StepMetrics(SparseRecord):
    """One `metrics.jsonl` row aggregated from a training rollout batch (+ `train.log` scalars)."""

    step: int
    n_rollouts: int
    reward_mean: Rounded4
    parse_ok_rate: Rounded4 | None
    all_zero_group_frac: Rounded4
    all_one_group_frac: Rounded4
    zero_var_group_frac: Rounded4
    len_correct: Rounded1 | None
    len_incorrect: Rounded1 | None
    reward_by_difficulty: dict[str, Rounded4] | None = None
    kl_sampler_learner: float | None = None
    ppo_kl: float | None = None
    rollout_probs_diff_mean: float | None = None
    entropy: float | None = None
    grad_norm: float | None = None


class SftStepMetrics(SparseRecord):
    """One `metrics.jsonl` row of an MLE SFT replay run."""

    step: int
    n_rollouts: int
    sft_loss: Rounded6
    grad_norm: Rounded6
    epoch: int | None = None


class ReplayRecord(Record):
    """An archived RL rollout prepared for MLE replay (special tokens restored, EOS split off)."""

    prompt: str
    completion: str
    score: float
    stop_reason: str | None = None
    trailing_eos: str | None = None
    completion_len: int | None = None


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
class EvalRolloutRecord(SparseRecord):
    """One sampled completion in `runs/evals/<name>/rollouts.jsonl`."""

    prompt_id: str
    difficulty: str
    sample_idx: int
    completion: str
    reward: float
    parse_ok: bool
    completion_len: int
    stop_reason: str
    failure_mode: FailureMode
    prompt_token_ids: list[int] | None = None
    token_ids: list[int] | None = None


class EvalSummary(Record):
    """`runs/evals/<name>/summary.json`."""

    task: str
    val_file: str
    adapter: str
    lora_mask: str | None
    lora_mask_info: LoraMaskSummary | None
    max_response_tokens: int
    n_samples: int
    pass_k: int
    accuracy_by_bucket: dict[str, Rounded4]
    pass_at_k_curve: dict[str, dict[str, float]]
    len_correct: Rounded1 | None
    len_incorrect: Rounded1 | None
    failure_modes: dict[str, int]


class EvalTableRow(Record):
    """One row of the stratified W&B rollout sample table (field order = column order)."""

    step: int
    prompt_id: str
    difficulty: str
    score: Rounded4
    parse_ok: bool
    failure_mode: str
    completion_len: int
    completion_preview: str


EVAL_TABLE_COLUMNS: tuple[str, ...] = tuple(EvalTableRow.model_fields)


class EvalQuestion(Record):
    """A raw (un-templated) eval question for the Step-0 template audit."""

    prompt_id: str
    question: str
    difficulty: str
    ground_truth: str

    @classmethod
    def from_dataset_row(cls, row: DatasetRow) -> EvalQuestion:
        return cls(
            prompt_id=row.extra_info.prompt_id,
            question=row.extra_info.question,
            difficulty=row.extra_info.difficulty,
            ground_truth=row.reward_model.ground_truth,
        )


class AuditRollout(Record):
    """A graded Step-0 audit completion kept in memory for the Gate 1 manual check."""

    prompt_id: str
    difficulty: str
    ground_truth: str
    completion: str
    score: float
    parse_ok: bool
    completion_len: int
    failure_mode: FailureMode


class AuditVariantSummary(Record):
    """One (task, template, one-shot) row of `runs/step0_audit/summary.json`."""

    task: str
    template: str
    one_shot_n2: bool
    pass_at_1: Rounded4 = Field(alias="pass@1")
    pass_at_8: Rounded4 = Field(alias="pass@8")
    parse_fail_rate: Rounded4
    avg_len: Rounded1
    pass_at_1_by_bucket: dict[str, Rounded4] = Field(alias="pass@1_by_bucket")
    pass_at_8_by_bucket: dict[str, Rounded4] = Field(alias="pass@8_by_bucket")


# ---------------------------------------------------------------------------
# Rollout Autopsy
# ---------------------------------------------------------------------------
class FlippedExample(Record):
    prompt_id: str
    difficulty: str
    flip: str
    base_mode: str | None
    rl_mode: str | None
    base_len: int | None
    rl_len: int | None
    base_completion: str
    rl_completion: str


class FlipSummary(Record):
    """Exact 2x2 flip counts and failure-mode transitions between Base and RL."""

    n_prompts: int
    flips: dict[str, int]
    transitions: dict[str, int]


class FlipReport(FlipSummary):
    flipped_examples: list[FlippedExample]

    def summary(self) -> FlipSummary:
        return FlipSummary(n_prompts=self.n_prompts, flips=self.flips, transitions=self.transitions)


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------
class SweepEntry(Record):
    """One run of a declarative `experiments/<post>/sweep.yaml` phase."""

    exp: str
    seed: int = 1
    overrides: list[str] = Field(default_factory=list)

    @property
    def exp_name(self) -> str:
        """Resolved run directory name (an explicit `exp_name=` override wins)."""
        prefix = "exp_name="
        name = f"{self.exp}_s{self.seed}"
        for override in self.overrides:
            if override.startswith(prefix):
                name = override.removeprefix(prefix)
        return name


# ---------------------------------------------------------------------------
# Tolerant Accessors for Raw Rollout Dumps
# ---------------------------------------------------------------------------
class RolloutKey:
    """Keys of raw rollout JSONL records.

    `verl` dumps use `input` / `output` / `score`; our eval dumps use `prompt` / `completion` /
    `reward`. A record never carries both spellings, so the accessors below accept either.
    """

    INPUT = "input"
    OUTPUT = "output"
    PROMPT = "prompt"
    COMPLETION = "completion"
    SCORE = "score"
    REWARD = "reward"
    STEP = "step"
    PARSE_OK = "parse_ok"
    COMPLETION_LEN = "completion_len"
    DIFFICULTY = "difficulty"
    EXTRA_INFO = "extra_info"
    SAMPLE_IDX = "sample_idx"
    PROMPT_ID = "prompt_id"
    FAILURE_MODE = "failure_mode"
    STOP_REASON = "stop_reason"
    FINISH_REASON = "finish_reason"


def _first_present(rec: JsonRow, keys: tuple[str, ...], default: Any) -> Any:
    for key in keys:
        if key in rec:
            return rec[key]
    return default


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def rollout_prompt(rec: JsonRow) -> str:
    return _text(_first_present(rec, (RolloutKey.INPUT, RolloutKey.PROMPT), ""))


def rollout_completion(rec: JsonRow) -> str:
    return _text(_first_present(rec, (RolloutKey.OUTPUT, RolloutKey.COMPLETION), ""))


def rollout_score(rec: JsonRow) -> float:
    return float(_first_present(rec, (RolloutKey.SCORE, RolloutKey.REWARD), 0.0))


def rollout_step(rec: JsonRow) -> int | None:
    """Return the record's own `step` field when it is present and integral."""
    try:
        return int(rec[RolloutKey.STEP])
    except (KeyError, TypeError, ValueError):
        return None


def estimate_token_len(completion: str) -> int:
    """Rough ~4-bytes-per-token length estimate for dumps that omit `completion_len`."""
    return max(1, len(completion.encode(TEXT_ENCODING)) // 4)


def rollout_completion_len(rec: JsonRow, completion: str) -> int:
    logged = rec.get(RolloutKey.COMPLETION_LEN)
    return int(logged) if logged is not None else estimate_token_len(completion)


def rollout_failure_mode(rec: JsonRow) -> str:
    return str(rec.get(RolloutKey.FAILURE_MODE, UNKNOWN_LABEL))
