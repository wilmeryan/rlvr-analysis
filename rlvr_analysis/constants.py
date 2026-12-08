"""Single source of truth for domain enums and literal constants.

This module has no internal imports, so every other module (including the standalone
`verifiers.py` that `verl` loads by file path) can depend on it without import cycles.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Final


class StrEnumBase(str, Enum):
    """Python 3.10+ compatible string Enum formatting cleanly as its raw string `.value`."""

    def __str__(self) -> str:
        return self.value

    def __format__(self, format_spec: str) -> str:
        return self.value.__format__(format_spec)


# ---------------------------------------------------------------------------
# Domain Enums
# ---------------------------------------------------------------------------
class TaskName(StrEnumBase):
    MATH = "math"
    KK = "kk"


class TaskTarget(StrEnumBase):
    ALL = "all"
    MATH = "math"
    KK = "kk"


class PromptTemplate(StrEnumBase):
    NO_TEMPLATE = "no_template"
    QWEN_MATH = "qwen_math"
    R1_THINK = "r1_think"


class AlgoName(StrEnumBase):
    DR_GRPO = "dr_grpo"
    SFT_REPLAY = "sft_replay"


class ReplayMode(StrEnumBase):
    LAST_WINDOW = "last_window"
    LAST_BATCH = "last_batch"
    CHRONO = "chrono"


class FailureMode(StrEnumBase):
    CORRECT = "correct"
    DOOM_LOOP = "doom_loop"
    MAX_TOKENS = "max_tokens"
    CLEAN_WRONG = "clean_wrong"


class PerturbationSplit(StrEnumBase):
    RANDOM_PAIR = "random_pair"
    FLIP_ROLE = "flip_role"
    PERTURBED_LEAF = "perturbed_leaf"


class LoraMaskKind(StrEnumBase):
    DROP_ATTN = "drop_attn"
    DROP_MLP = "drop_mlp"
    DROP_LAYERS = "drop_layers"
    KEEP_LAYERS = "keep_layers"
    A0_ONLY = "a0_only"
    DA_ONLY = "da_only"


class LoraInitMode(StrEnumBase):
    KAIMING = "kaiming"
    PGLORA = "pglora"
    GEORA = "geora"


class LoraADecayMode(StrEnumBase):
    FULL = "full"
    A0_ONLY = "a0_only"


class LayerBand(StrEnumBase):
    """Depth bands for layerwise SVD analysis (`early: L0–9`, `mid: L10–26`, `late: L27–35`)."""

    EARLY = "early"
    MID = "mid"
    LATE = "late"


class SvdBridgeVariant(StrEnumBase):
    """Static LoRA surgery variants evaluated by `eval_svd_bridge`."""

    FULL = "full"
    CHORD_0P4 = "chord_0p4"
    MUTE_TRACK1_ALL = "mute_track1_all"
    MUTE_TRACK1_MID = "mute_track1_mid"


class BridgeStratum(StrEnumBase):
    """Prompt stratification by `full` checkpoint empirical pass rate."""

    ROUTINE_SOLVED = "routine_solved"
    FRONTIER = "frontier"
    TRAP_0OF8 = "trap_0of8"


class SyncMode(StrEnumBase):
    PUSH = "push"
    PULL = "pull"


class RankTarget(StrEnumBase):
    ALL = "all"
    R1 = "1"
    R32 = "32"


class WatchAlertKind(StrEnumBase):
    INSTANCE_DOWN = "instance_down"
    SSH_UNREACHABLE = "ssh_unreachable"
    JOB_STALLED = "job_stalled"
    IDLE_GPU_BURN = "idle_gpu_burn"
    LOW_DISK = "low_disk"
    ALL_DONE = "all_done"


class MathBucket(StrEnumBase):
    EASY_L1_2 = "easy_l1_2"
    MED_L3_4 = "med_l3_4"
    HARD_L5 = "hard_l5"


class KKRole(StrEnumBase):
    KNIGHT = "knight"
    KNAVE = "knave"


class DataSplit(StrEnumBase):
    TRAIN = "train"
    VAL = "val"
    VAL_200 = "val_200"
    TEST_FULL = "test_full"
    MATH_500 = "math_500"
    PERTURBED = "perturbed"
    AUDIT = "audit"


class ChatRole(StrEnumBase):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class StopReason(StrEnumBase):
    STOP = "stop"
    LENGTH = "length"


class SafetensorsDtype(StrEnumBase):
    F32 = "F32"
    F16 = "F16"
    BF16 = "BF16"
    F64 = "F64"


class LoraMatrix(StrEnumBase):
    A = "A"
    B = "B"


class LogScalar(StrEnumBase):
    """Canonical per-step scalars parsed out of `verl` console output into `metrics.jsonl`."""

    KL_SAMPLER_LEARNER = "kl_sampler_learner"
    PPO_KL = "ppo_kl"
    ROLLOUT_PROBS_DIFF_MEAN = "rollout_probs_diff_mean"
    ENTROPY = "entropy"
    GRAD_NORM = "grad_norm"


class VastInstanceStatus(StrEnumBase):
    RUNNING = "running"
    LOADING = "loading"
    STOPPED = "stopped"
    UNKNOWN = "unknown"


class VastPreset(StrEnumBase):
    """Hardware search & provisioning presets for `rlvr vast`."""

    DRYRUN = "dryrun"
    H100_1GPU = "h100_1gpu"
    H100_2GPU = "h100_2gpu"
    H100_4GPU = "h100_4gpu"


class PlotSeries(StrEnumBase):
    R32 = "r32"
    R1 = "r1"
    BASE = "base"
    SFT = "sft"


class LoraPreset(StrEnumBase):
    """Hydra `configs/lora/` group options."""

    R1 = "r1"
    R32 = "r32"


class SweepPhase(StrEnumBase):
    KILLSWITCH = "killswitch"
    LR_SWEEP = "lr_sweep"
    MATRIX = "matrix"


class PipelineModule(StrEnumBase):
    """Hydra entrypoint modules launched as `python -m <module>` by the Typer CLI."""

    TRAIN = "rlvr_analysis.train.launch_verl"
    INIT_LORA = "rlvr_analysis.train.init_lora"
    SFT_REPLAY = "rlvr_analysis.train.run_sft_replay"
    BUILD_MATH = "rlvr_analysis.data.build_math"
    BUILD_KK = "rlvr_analysis.data.build_kk"
    STEP0_AUDIT = "rlvr_analysis.eval.step0_audit"
    EVAL_CHECKPOINT = "rlvr_analysis.eval.eval_checkpoint"
    EVAL_SVD_BRIDGE = "rlvr_analysis.eval.eval_svd_bridge"
    AUTOPSY = "rlvr_analysis.autopsy.rollout_diff"
    SVD_TRACKS = "rlvr_analysis.autopsy.svd_tracks"
    PLOTS = "rlvr_analysis.plots.post1_figures"
    SVD_PLOTS = "rlvr_analysis.plots.svd_figures"


class EnvVar(StrEnumBase):
    """Environment variables read or exported by the pipeline (see `.env.example`)."""

    WANDB_API_KEY = "WANDB_API_KEY"
    WANDB_ENTITY = "WANDB_ENTITY"
    WANDB_PROJECT = "WANDB_PROJECT"
    WANDB_MODE = "WANDB_MODE"
    WANDB_RUN_GROUP = "WANDB_RUN_GROUP"
    WANDB_TAGS = "WANDB_TAGS"
    WANDB_RESUME = "WANDB_RESUME"
    WANDB_RUN_ID = "WANDB_RUN_ID"
    WANDB_DIR = "WANDB_DIR"
    HF_TOKEN = "HF_TOKEN"
    HF_BACKUP_REPO = "HF_BACKUP_REPO"
    HF_HOME = "HF_HOME"
    TORCH_HOME = "TORCH_HOME"
    VLLM_CACHE_ROOT = "VLLM_CACHE_ROOT"
    RAY_TMPDIR = "RAY_TMPDIR"
    VAST_API_KEY = "VAST_API_KEY"
    VAST_INSTANCE_ID = "VAST_INSTANCE_ID"
    VAST_CONTAINER_ID = "CONTAINER_ID"
    CUDA_VISIBLE_DEVICES = "CUDA_VISIBLE_DEVICES"
    VLLM_WORKER_MULTIPROC_METHOD = "VLLM_WORKER_MULTIPROC_METHOD"
    TOKENIZERS_PARALLELISM = "TOKENIZERS_PARALLELISM"
    HYDRA_FULL_ERROR = "HYDRA_FULL_ERROR"
    PYTHONUNBUFFERED = "PYTHONUNBUFFERED"
    LOG_LEVEL = "LOG_LEVEL"
    RLVR_WATCH_DIR = "RLVR_WATCH_DIR"


# ---------------------------------------------------------------------------
# Repo Layout
# ---------------------------------------------------------------------------
PACKAGE_ROOT: Final[Path] = Path(__file__).resolve().parent
REPO_ROOT: Final[Path] = PACKAGE_ROOT.parent
CONFIGS_DIR: Final[Path] = REPO_ROOT / "configs"
HYDRA_CONFIG_NAME: Final[str] = "config"
VERIFIER_FILE: Final[Path] = PACKAGE_ROOT / "data" / "verifiers.py"
POST1_EXPERIMENT_DIR: Final[Path] = REPO_ROOT / "experiments" / "post1"
DEFAULT_SWEEP_FILE: Final[Path] = POST1_EXPERIMENT_DIR / "sweep.yaml"
POST1_FIGURES_DIR: Final[Path] = POST1_EXPERIMENT_DIR / "figures"
NOTEBOOK_GLOB: Final[str] = "experiments/**/notebooks/*.ipynb"
ENV_FILE: Final[str] = ".env"
TEXT_ENCODING: Final[str] = "utf-8"

# ---------------------------------------------------------------------------
# Artifact File & Directory Names (`runs/<exp_name>/`, PEFT adapters, eval dumps)
# ---------------------------------------------------------------------------
RUNS_DIRNAME: Final[str] = "runs"
AUTO_STOP_HOLD_RELPATH: Final[Path] = Path(RUNS_DIRNAME) / "_logs" / "auto_stop_hold.pid"
ARTIFACTS_DIRNAME: Final[str] = "artifacts"
PROCESSED_DATA_DIR: Final[Path] = Path("data") / "processed"
TRAIN_LOG_FILENAME: Final[str] = "train.log"
RUNTIME_VERSIONS_FILENAME: Final[str] = "runtime_versions.json"
TRAINED_FILENAME: Final[str] = "TRAINED"
DONE_FILENAME: Final[str] = "DONE"
DONE_MARKER_TEXT: Final[str] = "ok\n"
ADAPTER_WEIGHTS_FILENAME: Final[str] = "adapter_model.safetensors"
ADAPTER_CONFIG_FILENAME: Final[str] = "adapter_config.json"
INIT_META_FILENAME: Final[str] = "init_meta.json"
MODEL_CONFIG_FILENAME: Final[str] = "config.json"
TOKENIZER_CONFIG_FILENAME: Final[str] = "tokenizer_config.json"
GENERATION_CONFIG_FILENAME: Final[str] = "generation_config.json"
EVAL_ROLLOUTS_FILENAME: Final[str] = "rollouts.jsonl"
SUMMARY_FILENAME: Final[str] = "summary.json"
MANUAL_CHECK_FILENAME: Final[str] = "manual_check.md"
JSONL_SUFFIX: Final[str] = ".jsonl"
GZIP_SUFFIX: Final[str] = ".gz"
JSONL_GZ_SUFFIX: Final[str] = JSONL_SUFFIX + GZIP_SUFFIX
BASE_EVAL_TAG: Final[str] = "base"
UNTRACKED_GIT_SHA: Final[str] = "untracked"

# `verl` checkpoint layout: `<default_local_dir>/global_step_<k>/actor/{lora_adapter,huggingface}/`
VERL_GLOBAL_STEP_PREFIX: Final[str] = "global_step_"
VERL_ADAPTER_SUBDIR: Final[Path] = Path("actor") / "lora_adapter"
VERL_HF_MODEL_SUBDIR: Final[Path] = Path("actor") / "huggingface"
VERL_LATEST_CKPT_FILENAME: Final[str] = "latest_checkpointed_iteration.txt"
VERL_TRAINER_MODULE: Final[str] = "verl.trainer.main_ppo"
VERL_ROLLOUT_ENGINE: Final[str] = "vllm"
# Required by verl's vLLM LoRA rollout when `lora.merge=False` (avoids dummy base-weight resync).
VERL_LORA_LOAD_FORMAT: Final[str] = "safetensors"
VERL_FULLFT_LOAD_FORMAT: Final[str] = "dummy"
VERL_RESUME_MODE_AUTO: Final[str] = "auto"
STALL_EXIT_CODE: Final[int] = 124

# ---------------------------------------------------------------------------
# Locked Dr. GRPO Invariants (AGENTS.md §1)
# ---------------------------------------------------------------------------
GRPO_ADV_ESTIMATOR: Final[str] = "grpo"
DR_GRPO_LOSS_AGG_MODE: Final[str] = "seq-mean-token-sum-norm"
PASS_THRESHOLD: Final[float] = 0.5

# ---------------------------------------------------------------------------
# Tokens, Tags & Prompt Markers
# ---------------------------------------------------------------------------
IM_START_TOKEN: Final[str] = "<|im_start|>"
IM_END_TOKEN: Final[str] = "<|im_end|>"
ENDOFTEXT_TOKEN: Final[str] = "<|endoftext|>"
POST_TURN_MARKERS: Final[tuple[str, ...]] = (IM_END_TOKEN, ENDOFTEXT_TOKEN, IM_START_TOKEN)
SPECIAL_STOP_TOKENS: Final[frozenset[str]] = frozenset(POST_TURN_MARKERS)
PASSTHROUGH_CHAT_TEMPLATE: Final[str] = "{{ messages[0]['content'] }}"
THINK_OPEN_TAG: Final[str] = "<think>"
ANSWER_OPEN_TAG: Final[str] = "<answer>"
ANSWER_CLOSE_TAG: Final[str] = "</answer>"
BOXED_COMMAND: Final[str] = "\\boxed"
BOXED_PREFIX: Final[str] = BOXED_COMMAND + "{"
NO_TEMPLATE_QUESTION_STOP: Final[str] = "\nQuestion:"
SFT_IGNORE_LABEL_ID: Final[int] = -100

# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
HF_MATH_PRIMARY_REPO: Final[str] = "DigitalLearningGmbH/MATH-lighteval"
HF_MATH500_REPO: Final[str] = "HuggingFaceH4/MATH-500"
HF_KK_REPO: Final[str] = "K-and-K/knights-and-knaves"
HF_KK_PERTURBED_REPO: Final[str] = "K-and-K/perturbed-knights-and-knaves"
HF_TRAIN_SPLIT: Final[str] = "train"
HF_TEST_SPLIT: Final[str] = "test"
HF_DATASET_REPO_TYPE: Final[str] = "dataset"

PROMPT_TEXT_COLUMN: Final[str] = "prompt_text"
REWARD_STYLE_RULE: Final[str] = "rule"
ABILITY_MATH: Final[str] = "math"
ABILITY_LOGIC: Final[str] = "logic"
NO_PERTURBATION: Final[str] = "none"
UNKNOWN_LABEL: Final[str] = "unknown"
OVERALL_BUCKET: Final[str] = "overall"
UNTAGGED_WRONG_LABEL: Final[str] = "wrong"
KK_DATA_SOURCE_ALIAS: Final[str] = "knights"

DEFAULT_MATH_LEVEL: Final[int] = 3
MATH_VAL_SEED: Final[int] = 42
MATH_AUDIT_STRATA: Final[dict[str, int]] = {
    MathBucket.EASY_L1_2.value: 50,
    MathBucket.MED_L3_4.value: 75,
    MathBucket.HARD_L5.value: 75,
}

KK_MAX_IN_DIST_N: Final[int] = 6
KK_FULL_TEST_NS: Final[tuple[int, ...]] = (3, 4, 5, 6, 7, 8)
KK_AUDIT_COUNTS_BY_N: Final[dict[int, int]] = {3: 50, 4: 50, 5: 25, 6: 25, 7: 50, 8: 25}
KK_AUDIT_SEED: Final[int] = 9000
KK_AUDIT_HELD_OUT_N: Final[int] = 8
KK_AUDIT_HELD_OUT_COUNT: Final[int] = 25
KK_DEFAULT_PERTURBED_COUNTS_BY_N: Final[dict[int, int]] = {6: 25, 7: 25}


def kk_difficulty_label(n_people: int, perturbation: str | None = None) -> str:
    """Canonical K&K difficulty bucket: `n=5`, `n=7_ood` (beyond training n), or `n=6_flip_role`."""
    if perturbation:
        return f"n={n_people}_{perturbation}"
    return f"n={n_people}" if n_people <= KK_MAX_IN_DIST_N else f"n={n_people}_ood"


def kk_hf_split_name(n_people: int) -> str:
    """Official `K-and-K/knights-and-knaves` per-size split name (e.g. `5ppl`)."""
    return f"{int(n_people)}ppl"


def is_pass(score: float) -> bool:
    """Binary 0/1 outcome rewards are thresholded at 0.5 everywhere a pass/fail split is needed."""
    return score >= PASS_THRESHOLD


# ---------------------------------------------------------------------------
# Evaluation, LoRA & Sync
# ---------------------------------------------------------------------------
PASS_K_GRID: Final[tuple[int, ...]] = (1, 2, 4, 8, 16, 32, 64)
FORBIDDEN_LORA_TARGETS: Final[frozenset[str]] = frozenset({"lm_head", "embed_tokens"})
ATTN_LORA_MODULES: Final[frozenset[str]] = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
MLP_LORA_MODULES: Final[frozenset[str]] = frozenset({"gate_proj", "up_proj", "down_proj"})
CANONICAL_LORA_MODULE_ORDER: Final[tuple[str, ...]] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
RESIDUAL_WRITING_MODULES: Final[frozenset[str]] = frozenset({"o_proj", "down_proj"})
PEFT_DEFAULT_ADAPTER: Final[str] = "default"
EVAL_LORA_NAME: Final[str] = "eval_adapter"

# White-box SVD trajectory & bridge gate constants
QWEN3_8B_NUM_LAYERS: Final[int] = 36
DEFAULT_EARLY_BAND_END: Final[int] = 9
DEFAULT_MID_BAND_START: Final[int] = 10
DEFAULT_MID_BAND_END: Final[int] = 26
SVD_TRACK_INDICES: Final[tuple[int, ...]] = (1, 2, 3, 4, 8, 16)
SVD_CUM_ENERGY_KS: Final[tuple[int, ...]] = (1, 2, 4, 8)
AUTOPSY_SVD_DIRNAME: Final[str] = "autopsy_svd"
SVD_TRAJECTORY_FILENAME: Final[str] = "svd_trajectory.parquet"
SVD_TRAJECTORY_JSONL_FILENAME: Final[str] = "svd_trajectory.jsonl"
LOGIT_LENS_TRACKS_FILENAME: Final[str] = "logit_lens_tracks.md"
SVD_BRIDGE_DIRNAME: Final[str] = "svd_bridge"
SVD_BRIDGE_NULL_VARIANT: Final[str] = "full_null"
UNLOCKED_EXAMPLES_FILENAME: Final[str] = "unlocked_examples.md"
SVD_BRIDGE_CHORD_SCALE: Final[float] = 0.4
SVD_BRIDGE_MIN_SAMPLES: Final[int] = 8
SVD_BRIDGE_VARIANT_SEED_STRIDE: Final[int] = 100
SVD_BRIDGE_NULL_SEED_OFFSET: Final[int] = 1000
FIG5_SVD_BRIDGE_STEM: Final[str] = "fig5_svd_tracks_bridge"
HF_SYNC_IGNORE_PATTERNS: Final[tuple[str, ...]] = (
    "**/latest/**",
    f"**/{VERL_GLOBAL_STEP_PREFIX}*/**",
    "**/rollouts_train/*.jsonl",
    "**/model_views/**",
    "**/geora_base_models/**",
    "**/model-*.safetensors",
    "**/model.safetensors",
    "**/optim*",
    "**/fsdp*",
    "*.tmp",
)

SECRET_ENV_VARS: Final[frozenset[str]] = frozenset(
    {EnvVar.WANDB_API_KEY.value, EnvVar.HF_TOKEN.value, EnvVar.VAST_API_KEY.value}
)

# ---------------------------------------------------------------------------
# Weights & Biases
# ---------------------------------------------------------------------------
DEFAULT_WANDB_PROJECT: Final[str] = "rlvr-analysis"
WANDB_RESUME_ALLOW: Final[str] = "allow"
WANDB_EVAL_TABLE_KEY: Final[str] = "eval/rollout_samples"
WANDB_MILESTONE_TABLE_KEY: Final[str] = "eval/milestone_rollout_samples"
WANDB_EVAL_METRIC_PREFIX: Final[str] = "eval/"
WANDB_SFT_LOSS_KEY: Final[str] = "sft/loss"
WANDB_SFT_GRAD_NORM_KEY: Final[str] = "sft/grad_norm"
WANDB_SFT_EPOCH_KEY: Final[str] = "sft/epoch"
WANDB_TAG_SFT_REPLAY: Final[str] = "sft_replay"
WANDB_TAG_EVAL_CHECKPOINT: Final[str] = "eval_checkpoint"

# ---------------------------------------------------------------------------
# CLI Defaults, Smoke Test & Remote Ops
# ---------------------------------------------------------------------------
DEFAULT_INFRA: Final[str] = "h100_1gpu"
SMOKE_INFRA: Final[str] = "gpu_24gb"
DEFAULT_EXP: Final[str] = "post1_kk_r32"
DEFAULT_SOURCE_RUN: Final[str] = "post1_kk_r32_s1"
SFT_EXP_BY_TASK: Final[dict[TaskName, str]] = {
    TaskName.MATH: "post1_math_sft_last",
    TaskName.KK: "post1_kk_sft_last",
}
SMOKE_EXP: Final[str] = "smoke_e2e"
SMOKE_RUN_NAME: Final[str] = "smoke_e2e_s1"
SMOKE_SFT_RUN_NAME: Final[str] = "smoke_e2e_sft_s1"
SMOKE_MODEL_PRESET: Final[str] = "qwen3_0p6b_base"
SMOKE_INIT_ADAPTER_NAME: Final[str] = "smoke_r4_seed42"
SMOKE_LORA_RANK: Final[int] = 4
SMOKE_LORA_ALPHA: Final[int] = 32
SMOKE_FINAL_MILESTONE_STEP: Final[int] = 2

VAST_API_BASE_URL: Final[str] = "https://console.vast.ai/api/v0"
VAST_SSH_USER: Final[str] = "root"
VAST_DEFAULT_IMAGE: Final[str] = "verlai/verl:vllm011.latest"
VAST_DEFAULT_LABEL: Final[str] = "rlvr-analysis"
VAST_DEFAULT_REPO_URL: Final[str] = "https://github.com/wilmeryan/rlvr-analysis.git"
VAST_DEFAULT_BRANCH: Final[str] = "main"
VAST_REMOTE_CACHE_ROOT: Final[str] = "/workspace/.cache"
VAST_RUNTYPE_SSH: Final[str] = "ssh"
DEFAULT_REMOTE_DIR: Final[str] = "/workspace/rlvr-analysis"
DEFAULT_SSH_PORT: Final[int] = 22
IDLE_GPU_UTIL_PCT: Final[float] = 5.0
LOG_STEP_PATTERN: Final[str] = r"(?:global_step|step)\s*[:=]\s*(\d+)"
DEFAULT_LOG_LEVEL: Final[str] = "INFO"
MASKED_SECRET: Final[str] = "set (***)"
