"""Unified Typer CLI for rlvr-analysis (composes with Hydra configs, Pydantic EnvSettings, and verl)."""

from __future__ import annotations

import contextlib
import glob
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from pydantic import TypeAdapter

from rlvr_analysis.config import (
    AdapterPaths,
    EnvSettings,
    EvalRunPaths,
    WorkspacePaths,
    sync_hf_artifacts,
)
from rlvr_analysis.constants import (
    DEFAULT_EXP,
    DEFAULT_INFRA,
    DEFAULT_REMOTE_DIR,
    DEFAULT_SOURCE_RUN,
    DEFAULT_SSH_PORT,
    DEFAULT_SWEEP_FILE,
    DONE_MARKER_TEXT,
    ENV_FILE,
    FORBIDDEN_LORA_TARGETS,
    JSONL_GZ_SUFFIX,
    NOTEBOOK_GLOB,
    SFT_EXP_BY_TASK,
    SMOKE_EXP,
    SMOKE_FINAL_MILESTONE_STEP,
    SMOKE_INFRA,
    SMOKE_INIT_ADAPTER_NAME,
    SMOKE_LORA_ALPHA,
    SMOKE_LORA_RANK,
    SMOKE_MODEL_PRESET,
    SMOKE_RUN_NAME,
    SMOKE_SFT_RUN_NAME,
    SVD_BRIDGE_CHORD_SCALE,
    TEXT_ENCODING,
    VAST_DEFAULT_BRANCH,
    VAST_DEFAULT_IMAGE,
    VAST_DEFAULT_LABEL,
    VAST_DEFAULT_REPO_URL,
    AlgoName,
    LoraPreset,
    PipelineModule,
    PromptTemplate,
    RankTarget,
    ReplayMode,
    StopReason,
    SweepPhase,
    SyncMode,
    TaskName,
    TaskTarget,
    VastPreset,
)
from rlvr_analysis.io_utils import dumps_pretty, iter_jsonl, read_json, write_jsonl
from rlvr_analysis.schemas import AdapterConfig, RolloutKey, SweepEntry

app = typer.Typer(
    name="rlvr",
    help="rlvr-analysis CLI — Switch vs. Skill in RLVR (Hydra + verl + Vast.ai + W&B).",
    no_args_is_help=True,
)


def hydra_override(key: str, value: Any) -> str:
    """Render a `key=value` Hydra override (`True` -> `true`, `None` -> `null`, enums by value)."""
    if isinstance(value, bool):
        rendered = "true" if value else "false"
    elif value is None:
        rendered = "null"
    else:
        rendered = str(value)
    return f"{key}={rendered}"


def _lora_presets(rank: RankTarget, all_ranks: tuple[LoraPreset, ...]) -> list[str]:
    """Resolve `--rank` into `configs/lora/` preset names (`all` keeps the given run order)."""
    return [p.value for p in all_ranks] if rank is RankTarget.ALL else [f"r{rank}"]


def _hydra_aux_args(name: str) -> list[str]:
    """Keep dry-run and non-training Hydra output dirs out of real `runs/<exp_name>/` dirs."""
    return [
        "hydra.output_subdir=null",
        f"hydra.run.dir=${{runs_root}}/_hydra/{name}",
    ]


def _run_module(module: PipelineModule, args: list[str]) -> None:
    cmd = [sys.executable, "-m", module.value, *args]
    typer.echo(f"$ {' '.join(shlex.quote(c) for c in cmd)}")
    subprocess.run(cmd, env=EnvSettings().build_subprocess_env(), check=True)


@app.command()
def train(
    exp: Annotated[
        str, typer.Option("--exp", "-e", help="Hydra preset in configs/exp/")
    ] = DEFAULT_EXP,
    seed: Annotated[
        int, typer.Option("--seed", "-s", help="Rollout/data seed (A_0 stays fixed)")
    ] = 1,
    infra: Annotated[
        str, typer.Option("--infra", help="Infra config (h100_1gpu | h100_2gpu)")
    ] = DEFAULT_INFRA,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print resolved verl command without running")
    ] = False,
    override: Annotated[
        list[str] | None,
        typer.Option(
            "--override", "-o", help="Extra Hydra override (repeatable, e.g. -o algo.lr=1e-4)"
        ),
    ] = None,
) -> None:
    """Launch a single Dr. GRPO RL run via Hydra -> verl."""
    hydra_args = _hydra_aux_args("dry_run") if dry_run else []
    _run_module(
        PipelineModule.TRAIN,
        [
            *hydra_args,
            hydra_override("+exp", exp),
            hydra_override("seed", seed),
            hydra_override("infra", infra),
            hydra_override("dry_run", dry_run),
            *(override or []),
        ],
    )


@app.command()
def sweep(
    file: Annotated[
        Path,
        typer.Option("--file", "-f", help="Declarative sweep YAML manifest"),
    ] = DEFAULT_SWEEP_FILE,
    phase: Annotated[
        str, typer.Option("--phase", "-p", help="Phase key (killswitch | lr_sweep | matrix)")
    ] = SweepPhase.KILLSWITCH.value,
    infra: Annotated[
        str, typer.Option("--infra", help="Infra config (h100_1gpu | h100_2gpu)")
    ] = DEFAULT_INFRA,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Dry-run every entry in the sweep phase")
    ] = False,
    auto_stop: Annotated[
        bool | None,
        typer.Option(
            "--auto-stop/--no-auto-stop",
            help="Stop Vast.ai instance (disk preserved) after sweep completes (defaults to VAST_AUTO_STOP)",
        ),
    ] = None,
) -> None:
    """Execute a resumable phase from experiments/<post>/sweep.yaml (skips DONE runs)."""
    if not file.exists():
        typer.echo(f"Sweep file not found: {file}", err=True)
        raise typer.Exit(code=1)

    manifest = yaml.safe_load(file.read_text(encoding=TEXT_ENCODING))
    runs = TypeAdapter(list[SweepEntry]).validate_python(manifest.get(phase) or [])
    if not runs:
        typer.echo(f"No runs found for phase '{phase}' in {file}", err=True)
        raise typer.Exit(code=1)

    ws = WorkspacePaths()
    for idx, entry in enumerate(runs, 1):
        run_paths = ws.run(entry.exp_name)
        if run_paths.done_file.exists() and not dry_run:
            typer.echo(f"[{idx}/{len(runs)}] Skipping completed run: {entry.exp_name}")
            continue
        if run_paths.trained_file.exists() and not dry_run:
            from rlvr_analysis.train.launch_verl import push_hf_with_retries

            typer.echo(
                f"[{idx}/{len(runs)}] Run already trained ({run_paths.trained_file}); "
                f"retrying HF sync only: {entry.exp_name}"
            )
            settings = EnvSettings()
            push_hf_with_retries(
                lambda rp=run_paths, cfg_s=settings: sync_hf_artifacts(
                    mode=SyncMode.PUSH, subpath=rp.root, settings=cfg_s, ws=ws
                )
            )
            run_paths.done_file.write_text(DONE_MARKER_TEXT, encoding=TEXT_ENCODING)
            continue

        typer.echo(f"\n[{idx}/{len(runs)}] Sweep entry: {entry.exp_name}")
        train(
            exp=entry.exp,
            seed=entry.seed,
            infra=infra,
            dry_run=dry_run,
            override=list(entry.overrides),
        )
        # Once a sweep run completes and writes DONE (after HF Hub push), its ~32 GB FSDP
        # optimizer `latest/` shard is no longer needed for resume — prune it so multi-run
        # sweeps stay well within Vast.ai disk budgets while preserving all milestone adapters.
        if not dry_run and run_paths.done_file.exists() and run_paths.latest_ckpt_dir.exists():
            shutil.rmtree(run_paths.latest_ckpt_dir, ignore_errors=True)
            typer.echo(f"  Pruned completed optimizer shard: {run_paths.latest_ckpt_dir}")

    if not dry_run:
        from rlvr_analysis.ops import maybe_auto_stop_vast_instance

        settings = EnvSettings()
        sync_hf_artifacts(mode=SyncMode.PUSH, settings=settings, ws=ws)
        maybe_auto_stop_vast_instance(settings=settings, enabled_override=auto_stop)


@app.command()
def data(
    task: Annotated[
        TaskTarget, typer.Option("--task", "-t", help="Dataset to build")
    ] = TaskTarget.ALL,
    template: Annotated[
        PromptTemplate,
        typer.Option("--template", help="Locked template (no_template | qwen_math | r1_think)"),
    ] = PromptTemplate.QWEN_MATH,
    one_shot_n2: Annotated[
        bool, typer.Option("--one-shot-n2", help="Prepend disjoint n=2 1-shot example to K&K")
    ] = False,
) -> None:
    """Build deterministic verl Parquet datasets for MATH and/or K&K."""
    if task in (TaskTarget.ALL, TaskTarget.MATH):
        _run_module(
            PipelineModule.BUILD_MATH,
            [
                *_hydra_aux_args("data_math"),
                hydra_override("task", TaskName.MATH),
                hydra_override("task.template", template),
            ],
        )
    if task in (TaskTarget.ALL, TaskTarget.KK):
        _run_module(
            PipelineModule.BUILD_KK,
            [
                *_hydra_aux_args("data_kk"),
                hydra_override("task", TaskName.KK),
                hydra_override("task.template", template),
                hydra_override("task.use_one_shot_n2", one_shot_n2),
            ],
        )


@app.command("init-lora")
def init_lora(
    rank: Annotated[
        RankTarget, typer.Option("--rank", "-r", help="LoRA rank to initialize")
    ] = RankTarget.ALL,
    exp: Annotated[
        str | None,
        typer.Option(
            "--exp", "-e", help="Optional configs/exp/ preset (e.g. post2_kk_r1_pglora0p1)"
        ),
    ] = None,
    override: Annotated[
        list[str] | None,
        typer.Option("--override", "-o", help="Extra Hydra override"),
    ] = None,
) -> None:
    """Create deterministic Step-0 A_0 PEFT adapters (explicitly excluding lm_head)."""
    extra = list(override or [])
    has_exp_override = exp is not None or any(o.lstrip("+").startswith("exp=") for o in extra)
    if has_exp_override:
        exp_args = [hydra_override("+exp", exp)] if exp is not None else []
        _run_module(
            PipelineModule.INIT_LORA,
            [*_hydra_aux_args("init_lora"), *exp_args, *extra],
        )
        return
    for r_cfg in _lora_presets(rank, (LoraPreset.R1, LoraPreset.R32)):
        _run_module(
            PipelineModule.INIT_LORA,
            [*_hydra_aux_args("init_lora"), hydra_override("lora", r_cfg), *extra],
        )


@app.command("step0-audit")
def step0_audit(
    override: Annotated[
        list[str] | None,
        typer.Option("--override", "-o", help="Extra Hydra override"),
    ] = None,
) -> None:
    """Run 10-minute Step-0 template audit on Qwen3-8B-Base and dump Gate 1 manual_check.md."""
    _run_module(PipelineModule.STEP0_AUDIT, [*_hydra_aux_args("step0_audit"), *(override or [])])


@app.command("sft-replay")
def sft_replay(
    source_run: Annotated[
        str, typer.Option("--source-run", help="Source RL run dir name under runs/")
    ] = DEFAULT_SOURCE_RUN,
    rank: Annotated[
        RankTarget, typer.Option("--rank", "-r", help="Target LoRA rank(s)")
    ] = RankTarget.ALL,
    mode: Annotated[
        ReplayMode,
        typer.Option(
            "--mode",
            help="Replay mode (last_window [4,096 rollouts] | last_batch [256] | chrono [1..T])",
        ),
    ] = ReplayMode.LAST_WINDOW,
    override: Annotated[
        list[str] | None,
        typer.Option("--override", "-o", help="Extra Hydra override"),
    ] = None,
) -> None:
    """Run Day-4 / Post 2-3 Maximum-Likelihood SFT replay over archived RL rollouts."""
    source_task = TaskName.MATH if TaskName.MATH.value in source_run.lower() else TaskName.KK
    for r_cfg in _lora_presets(rank, (LoraPreset.R32, LoraPreset.R1)):
        _run_module(
            PipelineModule.SFT_REPLAY,
            [
                hydra_override("+exp", SFT_EXP_BY_TASK[source_task]),
                hydra_override("lora", r_cfg),
                hydra_override("algo.source_run", source_run),
                hydra_override("algo.mode", mode),
                *(override or []),
            ],
        )


@app.command("eval")
def eval_ckpt(
    task: Annotated[
        TaskName, typer.Option("--task", "-t", help="Task to evaluate (math | kk)")
    ] = TaskName.KK,
    adapter: Annotated[
        str | None, typer.Option("--adapter", "-a", help="PEFT adapter path (omit for Base)")
    ] = None,
    n_samples: Annotated[
        int, typer.Option("--n-samples", "-n", help="Samples per prompt (1, 16, or 64 for pass@k)")
    ] = 1,
    full_math500: Annotated[
        bool, typer.Option("--full-math500", help="Evaluate full MATH-500 instead of val_200")
    ] = False,
    full_test: Annotated[
        bool,
        typer.Option(
            "--full-test",
            help="Evaluate full official test set (MATH-500 or K&K 600-puzzle 3ppl..8ppl)",
        ),
    ] = False,
    val_file: Annotated[
        str | None,
        typer.Option(
            "--val-file",
            help="Custom parquet path (e.g. data/processed/kk_val_perturbed.parquet)",
        ),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option(
            "--max-tokens", help="Override max_response_tokens (e.g. 4096 truncation check)"
        ),
    ] = None,
    lora_mask: Annotated[
        str | None,
        typer.Option(
            "--lora-mask",
            help="Surgical LoRA knockout (drop_attn | drop_mlp | a0_only | da_only | drop_layers:L1-L2 | keep_layers:L1-L2)",
        ),
    ] = None,
    override: Annotated[
        list[str] | None,
        typer.Option("--override", "-o", help="Extra Hydra override"),
    ] = None,
) -> None:
    """Evaluate Base or any saved PEFT LoRA checkpoint (with optional knockouts or stress splits)."""
    _run_module(
        PipelineModule.EVAL_CHECKPOINT,
        [
            *_hydra_aux_args("eval"),
            hydra_override("task", task),
            hydra_override("eval.adapter_path", adapter),
            hydra_override("eval.lora_mask", lora_mask),
            hydra_override("eval.val_file", val_file),
            hydra_override("eval.max_tokens", max_tokens),
            hydra_override("eval.n_samples", n_samples),
            hydra_override("eval.full_math500", full_math500),
            hydra_override("eval.full_test", full_test),
            *(override or []),
        ],
    )


@app.command("lora-diff")
def lora_diff(
    ckpt_a: Annotated[Path, typer.Option("--ckpt-a", help="First PEFT checkpoint directory")],
    ckpt_b: Annotated[Path, typer.Option("--ckpt-b", help="Second PEFT checkpoint directory")],
    out: Annotated[
        Path | None, typer.Option("--out", help="Optional JSONL output path for all 252 modules")
    ] = None,
) -> None:
    """Compare two LoRA checkpoints (e.g. Online RL vs. MLE Replay, or Seed 1 vs. Seed 2) on CPU."""
    from rlvr_analysis.train.telemetry import compare_lora_checkpoints

    rows = compare_lora_checkpoints(ckpt_a, ckpt_b)
    if out is not None:
        write_jsonl(out, rows)
    mean_cos = sum(r.cos_delta_W for r in rows) / max(len(rows), 1)
    mean_sub = sum(r.read_subspace_overlap for r in rows) / max(len(rows), 1)
    typer.echo(
        f"[lora-diff] Compared {len(rows)} modules: mean cos(ΔW)={mean_cos:.4f}, "
        f"mean read_subspace_overlap={mean_sub:.4f}"
    )


@app.command()
def autopsy(
    task: Annotated[
        TaskName, typer.Option("--task", "-t", help="Task to analyze (math | kk)")
    ] = TaskName.KK,
    override: Annotated[
        list[str] | None,
        typer.Option("--override", "-o", help="Extra Hydra override"),
    ] = None,
) -> None:
    """Compute Base->RL flip tables, 3-way failure-mode transitions, and transcripts."""
    _run_module(
        PipelineModule.AUTOPSY,
        [*_hydra_aux_args("autopsy"), hydra_override("task", task), *(override or [])],
    )


@app.command()
def plots(
    override: Annotated[
        list[str] | None,
        typer.Option("--override", "-o", help="Extra Hydra override"),
    ] = None,
) -> None:
    """Render Post 1 headline SVGs (Figs 1–4) from logged eval summaries & metrics."""
    _run_module(PipelineModule.PLOTS, [*_hydra_aux_args("plots"), *(override or [])])


@app.command("svd-tracks")
def svd_tracks(
    run: Annotated[
        str, typer.Option("--run", "-r", help="Run directory name under runs/")
    ] = DEFAULT_SOURCE_RUN,
    compare_run: Annotated[
        str | None,
        typer.Option(
            "--compare-run", help="Optional second run to compare final SVD modes against"
        ),
    ] = None,
    with_readout: Annotated[
        bool,
        typer.Option(
            "--with-readout/--no-with-readout",
            help="Run frozen-lm_head logit-lens and prompt-firing readout",
        ),
    ] = False,
    eval_rollouts: Annotated[
        str | None,
        typer.Option(
            "--eval-rollouts",
            help="Optional explicit n>=8 eval rollouts.jsonl path for --with-readout firing join",
        ),
    ] = None,
    override: Annotated[
        list[str] | None,
        typer.Option("--override", "-o", help="Extra Hydra override"),
    ] = None,
) -> None:
    """Compute exact thin-QR SVD trajectories, directional lock-in, and A_0 escape diagnostics."""
    _run_module(
        PipelineModule.SVD_TRACKS,
        [
            *_hydra_aux_args("svd_tracks"),
            hydra_override("+svd.run", run),
            hydra_override("+svd.compare_run", compare_run),
            hydra_override("+svd.with_readout", with_readout),
            hydra_override("+svd.eval_rollouts", eval_rollouts),
            *(override or []),
        ],
    )


@app.command("eval-svd-bridge")
def eval_svd_bridge(
    adapter: Annotated[
        str, typer.Option("--adapter", "-a", help="Finished PEFT r=32 checkpoint directory")
    ],
    task: Annotated[
        TaskName, typer.Option("--task", "-t", help="Task to evaluate (math | kk)")
    ] = TaskName.KK,
    n_samples: Annotated[
        int, typer.Option("--n-samples", "-n", help="Samples per prompt (>= 8; default 8)")
    ] = 8,
    mid_start: Annotated[
        int | None,
        typer.Option("--mid-start", help="Optional override for middle-band start layer"),
    ] = None,
    mid_end: Annotated[
        int | None, typer.Option("--mid-end", help="Optional override for middle-band end layer")
    ] = None,
    track1_scale: Annotated[
        float, typer.Option("--track1-scale", help="Track-1 scale factor (default 0.0 = muted)")
    ] = 0.0,
    chord_scale: Annotated[
        float, typer.Option("--chord-scale", help="Global 1D chord scale (default 0.4)")
    ] = SVD_BRIDGE_CHORD_SCALE,
    seed: Annotated[
        int | None,
        typer.Option(
            "--seed",
            "-s",
            help=(
                "Sampling seed for `full`; every other variant gets its own independent seed "
                "(seed + 100 * variant index; null control uses seed + 1000)"
            ),
        ),
    ] = None,
    val_file: Annotated[
        str | None, typer.Option("--val-file", help="Optional custom validation parquet path")
    ] = None,
    override: Annotated[
        list[str] | None,
        typer.Option("--override", "-o", help="Extra Hydra override"),
    ] = None,
) -> None:
    """Evaluate static Track-1 muting and chord dimmer LoRA interventions via multi-LoRA vLLM."""
    _run_module(
        PipelineModule.EVAL_SVD_BRIDGE,
        [
            *_hydra_aux_args("eval_svd_bridge"),
            hydra_override("task", task),
            hydra_override("+bridge.adapter_path", adapter),
            hydra_override("+bridge.n_samples", n_samples),
            hydra_override("+bridge.mid_start", mid_start),
            hydra_override("+bridge.mid_end", mid_end),
            hydra_override("+bridge.track1_scale", track1_scale),
            hydra_override("+bridge.chord_scale", chord_scale),
            hydra_override("+bridge.seed", seed),
            hydra_override("+bridge.val_file", val_file),
            *(override or []),
        ],
    )


@app.command("svd-plots")
def svd_plots(
    run: Annotated[
        str, typer.Option("--run", "-r", help="Run directory name under runs/")
    ] = DEFAULT_SOURCE_RUN,
    bridge_summary: Annotated[
        str | None,
        typer.Option("--bridge-summary", help="Optional path to eval-svd-bridge summary.json"),
    ] = None,
    out_dir: Annotated[
        str | None,
        typer.Option("--out-dir", help="Optional output directory (defaults to Post 1 figures/)"),
    ] = None,
    override: Annotated[
        list[str] | None,
        typer.Option("--override", "-o", help="Extra Hydra override"),
    ] = None,
) -> None:
    """Render publication-grade Fig 5 (`fig5_svd_tracks_bridge.{svg,png}`)."""
    _run_module(
        PipelineModule.SVD_PLOTS,
        [
            *_hydra_aux_args("svd_plots"),
            hydra_override("+svd_plots.run", run),
            hydra_override("+svd_plots.bridge_summary", bridge_summary),
            hydra_override("+svd_plots.out_dir", out_dir),
            *(override or []),
        ],
    )


@app.command("env")
def inspect_env() -> None:
    """Print resolved `.env` & OS runtime settings (`EnvSettings`, secrets masked)."""
    typer.echo(dumps_pretty(EnvSettings().masked_summary()))


@app.command()
def sync(
    mode: Annotated[SyncMode, typer.Option("--mode", "-m", help="push or pull")] = SyncMode.PUSH,
    subpath: Annotated[
        str | None, typer.Option("--subpath", help="Optional subfolder under runs/")
    ] = None,
    repo: Annotated[
        str | None, typer.Option("--repo", help="HF Hub dataset repo (defaults to HF_BACKUP_REPO)")
    ] = None,
) -> None:
    """Push or pull PEFT milestone adapters, gzipped rollouts, and metrics via private HF Hub."""
    sync_hf_artifacts(mode=mode, subpath=subpath, repo=repo)


@app.command("watch")
def watch(
    instance_id: Annotated[
        int | None,
        typer.Option(
            "--instance-id", "-i", help="Vast.ai instance ID (defaults to VAST_INSTANCE_ID)"
        ),
    ] = None,
    ssh: Annotated[
        str | None,
        typer.Option(
            "--ssh", help="SSH target (e.g. root@ssh5.vast.ai; auto-detected from API if omitted)"
        ),
    ] = None,
    port: Annotated[int, typer.Option("--port", "-p", help="SSH port")] = DEFAULT_SSH_PORT,
    remote_dir: Annotated[
        str, typer.Option("--remote-dir", help="Repo path on remote Vast.ai host")
    ] = DEFAULT_REMOTE_DIR,
    interval: Annotated[int, typer.Option("--interval", help="Polling interval in seconds")] = 60,
    stall_minutes: Annotated[
        float,
        typer.Option("--stall-minutes", help="Alert if active train.log has no output for N min"),
    ] = 20.0,
    expected_runs: Annotated[
        int,
        typer.Option(
            "--expected-runs",
            help="Optional target DONE count (only fires when no run is active and GPU is idle)",
        ),
    ] = 0,
    sweep_file: Annotated[
        Path,
        typer.Option("--sweep-file", help="Sweep YAML manifest used with --phase"),
    ] = DEFAULT_SWEEP_FILE,
    phase: Annotated[
        str | None,
        typer.Option(
            "--phase",
            help="Sweep phase whose exact run names must all have DONE (e.g. killswitch | lr_sweep | matrix)",
        ),
    ] = None,
    run: Annotated[
        list[str] | None,
        typer.Option(
            "--run",
            help="Explicit target run name(s) that must all have DONE (repeatable)",
        ),
    ] = None,
    auto_stop_on_done: Annotated[
        bool,
        typer.Option(
            "--auto-stop-on-done",
            help="Stop Vast.ai instance via API once all target runs have DONE and no run is active",
        ),
    ] = False,
    once: Annotated[
        bool, typer.Option("--once", help="Run a single health check and exit (non-zero on alert)")
    ] = False,
) -> None:
    """Monitor a remote Vast.ai H100 instance from your laptop (API health, SSH step progress, idle burn)."""
    from rlvr_analysis.ops import watch_vast_instance

    target_runs: list[str] = list(run or [])
    if phase is not None:
        if not sweep_file.exists():
            typer.echo(f"Sweep file not found: {sweep_file}", err=True)
            raise typer.Exit(code=1)
        manifest = yaml.safe_load(sweep_file.read_text(encoding=TEXT_ENCODING))
        entries = TypeAdapter(list[SweepEntry]).validate_python(manifest.get(phase) or [])
        if not entries:
            typer.echo(f"No runs found for phase '{phase}' in {sweep_file}", err=True)
            raise typer.Exit(code=1)
        target_runs.extend(e.exp_name for e in entries)

    rc = watch_vast_instance(
        instance_id=instance_id,
        ssh_target=ssh,
        ssh_port=port,
        remote_dir=remote_dir,
        interval_sec=interval,
        stall_minutes=stall_minutes,
        expected_runs=expected_runs,
        target_runs=target_runs or None,
        auto_stop_on_done=auto_stop_on_done,
        once=once,
    )
    if rc != 0:
        raise typer.Exit(code=rc)


@app.command()
def tmux(
    name: Annotated[str, typer.Option("--name", "-n", help="tmux session name")],
    cmd: Annotated[str, typer.Option("--cmd", "-c", help="Command to run inside detached tmux")],
) -> None:
    """Launch a long Vast.ai run inside a detached tmux session with tee'd log file."""
    ws = WorkspacePaths()
    ws.logs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = ws.logs_dir / f"{name}_{ts}.log"

    check = subprocess.run(["tmux", "has-session", "-t", name], capture_output=True)
    if check.returncode == 0:
        typer.echo(
            f"ERROR: tmux session '{name}' already exists (tmux attach -t {name}).", err=True
        )
        raise typer.Exit(code=1)

    inner = f"set -o pipefail; {{ {cmd}; }} 2>&1 | tee {shlex.quote(str(log_file))}"
    wrapped = f"bash -lc {shlex.quote(inner)}"
    subprocess.run(["tmux", "new-session", "-d", "-s", name, wrapped], check=True)
    typer.echo(
        f"Started tmux session '{name}'\n  Log:    {log_file}\n  Attach: tmux attach -t {name}"
    )


@app.command("nb-clean")
def nb_clean(
    pattern: Annotated[
        str, typer.Option("--pattern", help="Glob for experiment notebooks")
    ] = NOTEBOOK_GLOB,
) -> None:
    """Strip cell outputs and execution counts from experiment notebooks before committing."""
    import nbformat

    paths = sorted(glob.glob(pattern, recursive=True))
    for path in paths:
        nb = nbformat.read(path, as_version=4)
        for cell in nb.cells:
            if cell.cell_type == "code":
                cell["outputs"] = []
                cell["execution_count"] = None
        nbformat.write(nb, path)
    typer.echo(f"Cleaned outputs from {len(paths)} notebook(s).")


@app.command("smoke-test")
def smoke_test(
    infra: Annotated[
        str, typer.Option("--infra", help="Infra config (gpu_24gb | h100_1gpu)")
    ] = SMOKE_INFRA,
    use_wandb: Annotated[
        bool, typer.Option("--wandb/--no-wandb", help="Log smoke run to W&B")
    ] = False,
    run_sft: Annotated[
        bool,
        typer.Option("--sft/--no-sft", help="Also verify 1-epoch SFT replay on dumped rollouts"),
    ] = True,
    run_eval: Annotated[
        bool,
        typer.Option(
            "--eval/--no-eval",
            help="Also verify offline eval_checkpoint (vLLM LoRA + stop_token_ids termination)",
        ),
    ] = True,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print resolved smoke commands without GPU execution")
    ] = False,
    override: Annotated[
        list[str] | None,
        typer.Option("--override", "-o", help="Extra Hydra override"),
    ] = None,
) -> None:
    """Run cheap ~3-min E2E pipeline smoke test (Qwen3-0.6B-Base, 3 verl steps, 24GB GPU)."""
    ws = WorkspacePaths()
    wandb_override = hydra_override("logging.use_wandb", use_wandb)
    base_args = [
        hydra_override("+exp", SMOKE_EXP),
        hydra_override("infra", infra),
        wandb_override,
        *(override or []),
    ]

    if dry_run:
        typer.echo("=== SMOKE TEST DRY RUN (Qwen3-0.6B-Base, 3 steps) ===")
        _run_module(
            PipelineModule.TRAIN,
            [*_hydra_aux_args("dry_run"), *base_args, hydra_override("dry_run", True)],
        )
        return

    typer.echo("[smoke-test 1/4] Building tiny K&K smoke dataset (64 train / 16 val)...")
    _run_module(PipelineModule.BUILD_KK, [*_hydra_aux_args("smoke_data"), *base_args])

    typer.echo("[smoke-test 2/4] Initializing Step-0 A_0 PEFT adapter (Qwen3-0.6B-Base, r=4)...")
    _run_module(PipelineModule.INIT_LORA, [*_hydra_aux_args("smoke_init_lora"), *base_args])

    typer.echo("[smoke-test 3/4] Running 3-step verl Dr. GRPO + vLLM rollout...")
    _run_module(PipelineModule.TRAIN, base_args)

    typer.echo(
        "[smoke-test 4/4] Verifying saved artifacts (A_0, adapter_config, rollouts_train)..."
    )
    smoke_paths = ws.run(SMOKE_RUN_NAME)

    def _load_adapter_config(adapter_dir: Path) -> AdapterConfig:
        return AdapterConfig.model_validate(read_json(AdapterPaths(root=adapter_dir).config_file))

    final_ckpt_dir = smoke_paths.step_ckpt_dir(SMOKE_FINAL_MILESTONE_STEP)
    step0_cfg = _load_adapter_config(smoke_paths.step0_dir)
    final_cfg = _load_adapter_config(final_ckpt_dir)
    assert step0_cfg.r == SMOKE_LORA_RANK, step0_cfg
    assert final_cfg.r == SMOKE_LORA_RANK, final_cfg
    assert final_cfg.lora_alpha == SMOKE_LORA_ALPHA, final_cfg
    assert FORBIDDEN_LORA_TARGETS.isdisjoint(final_cfg.target_modules), final_cfg
    gz_files = list(smoke_paths.rollouts_train_dir.glob(f"*{JSONL_GZ_SUFFIX}"))
    assert gz_files, f"No gzipped training rollouts found under {smoke_paths.rollouts_train_dir}"
    typer.echo(
        f"  [OK] Verified step_0 & step_{SMOKE_FINAL_MILESTONE_STEP} PEFT adapters "
        f"+ {len(gz_files)} gzipped rollout batch(es)."
    )

    if run_eval:
        from rlvr_analysis.eval.eval_checkpoint import eval_adapter_tag

        typer.echo(
            "[smoke-test bonus] Running offline eval_checkpoint on smoke_kk_val (16 prompts)..."
        )
        _run_module(
            PipelineModule.EVAL_CHECKPOINT,
            [
                *_hydra_aux_args("smoke_eval"),
                *base_args,
                hydra_override("eval.adapter_path", final_ckpt_dir),
                hydra_override("eval.n_samples", 1),
            ],
        )
        eval_paths = EvalRunPaths(
            root=ws.eval_run_dir(
                task=TaskName.KK,
                tag=eval_adapter_tag(final_ckpt_dir),
                n_samples=1,
            )
        )
        eval_rows = list(iter_jsonl(eval_paths.rollouts_file))
        assert eval_rows, f"No offline eval rollouts written to {eval_paths.rollouts_file}"
        n_hit_length = sum(
            1
            for row in eval_rows
            if str(row.get(RolloutKey.STOP_REASON, "")).lower() == StopReason.LENGTH.value
        )
        assert n_hit_length < len(eval_rows), (
            f"All {len(eval_rows)} smoke eval completions hit max_tokens "
            f"(stop_token_ids may not be firing; see {eval_paths.rollouts_file})."
        )
        typer.echo(
            f"  [OK] Offline eval_checkpoint: {len(eval_rows) - n_hit_length}/{len(eval_rows)} "
            f"completions stopped before max_tokens."
        )

    if run_sft:
        typer.echo("[smoke-test bonus] Running 1-epoch MLE SFT replay on dumped smoke batch...")
        # Forward non-algo overrides (e.g. runs_root, logging.*) without passing dr_grpo keys to sft_replay.
        sft_extra = [ov for ov in (override or []) if not ov.lstrip("+~").startswith("algo.")]
        _run_module(
            PipelineModule.SFT_REPLAY,
            [
                hydra_override("model", SMOKE_MODEL_PRESET),
                hydra_override("algo", AlgoName.SFT_REPLAY),
                hydra_override("task.train_file", ws.smoke_kk_train_file),
                hydra_override("lora", LoraPreset.R32),
                hydra_override("lora.rank", SMOKE_LORA_RANK),
                hydra_override(
                    "lora.init_adapter_dir", ws.init_adapters_dir / SMOKE_INIT_ADAPTER_NAME
                ),
                hydra_override("algo.source_run", SMOKE_RUN_NAME),
                hydra_override("algo.epochs", 1),
                hydra_override("algo.batch_size", 8),
                hydra_override("algo.micro_batch_size", 2),
                hydra_override("algo.max_seq_len", 1024),
                hydra_override("post", "smoke_test"),
                hydra_override("exp_group", "smoke_e2e_sft"),
                hydra_override("exp_name", SMOKE_SFT_RUN_NAME),
                wandb_override,
                *sft_extra,
            ],
        )

    typer.echo("SMOKE TEST PASSED! Pipeline is ready for H100 Step-0 audit & Kill Switch.")


# ---------------------------------------------------------------------------
# Vast.ai Provisioning, Bootstrap, Remote Job Runner & Lifecycle (`rlvr vast`)
# ---------------------------------------------------------------------------
vast_app = typer.Typer(
    name="vast",
    help="Automate Vast.ai search, renting, repo/.env bootstrap, remote tmux jobs, and stop/destroy.",
    no_args_is_help=True,
)
app.add_typer(vast_app, name="vast")


def _require_vast_api_key() -> tuple[EnvSettings, str]:
    settings = EnvSettings()
    api_key = settings.vast_api_key_value
    if not api_key:
        typer.echo("ERROR: VAST_API_KEY is not set (add it to .env or environment).", err=True)
        raise typer.Exit(code=1)
    return settings, api_key


def _resolve_vast_instance_id(instance_id: int | None, settings: EnvSettings) -> int:
    eff_id = instance_id if instance_id is not None else settings.vast_instance_id
    if eff_id is None:
        typer.echo(
            "ERROR: Provide `--id <instance_id>` or set `VAST_INSTANCE_ID` in .env "
            "(inside Vast containers, `CONTAINER_ID` is detected automatically).",
            err=True,
        )
        raise typer.Exit(code=1)
    return int(eff_id)


def _resolve_offer_spec(
    preset: VastPreset,
    *,
    gpu: list[str] | None = None,
    num_gpus: int | None = None,
    min_vram_gb: float | None = None,
    min_disk_gb: int | None = None,
    max_dph: float | None = None,
    min_inet_down: float | None = None,
    verified_only: bool | None = None,
    image: str | None = None,
) -> Any:
    from rlvr_analysis.ops import VAST_PRESETS

    base = VAST_PRESETS[preset]
    updates: dict[str, Any] = {}
    if gpu:
        updates["gpu_names"] = tuple(gpu)
    if num_gpus is not None:
        updates["num_gpus"] = int(num_gpus)
    if min_vram_gb is not None:
        updates["min_vram_gb"] = float(min_vram_gb)
    if min_disk_gb is not None:
        updates["min_disk_gb"] = int(min_disk_gb)
    if max_dph is not None:
        updates["max_dph"] = float(max_dph)
    if min_inet_down is not None:
        updates["min_inet_down"] = float(min_inet_down)
    if verified_only is not None:
        updates["verified_only"] = bool(verified_only)
    if image is not None:
        updates["image"] = str(image)
    return base.model_copy(update=updates)


def _format_offer_table(offers: list[Any]) -> str:
    header = (
        f"{'OFFER_ID':>10}  {'GPU':<18}  {'N':>2}  {'VRAM':>6}  "
        f"{'$/HR':>6}  {'DISK':>6}  {'DL_MBPS':>7}  {'REL':>5}  {'CUDA':>4}  LOCATION"
    )
    lines = [header, "-" * len(header)]
    for o in offers:
        vram = f"{o.vram_gb:.0f}GB" if o.vram_gb is not None else "?"
        dph = f"${o.dph_total:.2f}" if o.dph_total is not None else "?"
        disk = f"{o.disk_space_gb:.0f}GB" if o.disk_space_gb is not None else "?"
        dl = f"{o.inet_down:.0f}" if o.inet_down is not None else "?"
        rel = f"{o.reliability * 100:.1f}%" if o.reliability is not None else "?"
        cuda = f"{o.cuda_max_good:.1f}" if o.cuda_max_good is not None else "?"
        lines.append(
            f"{o.offer_id:>10}  {(o.gpu_name or '?'):<18}  {(o.num_gpus or 0):>2}  {vram:>6}  "
            f"{dph:>6}  {disk:>6}  {dl:>7}  {rel:>5}  {cuda:>4}  {o.geolocation or ''}"
        )
    return "\n".join(lines)


@vast_app.command("search")
def vast_search(
    preset: Annotated[
        VastPreset,
        typer.Option("--preset", "-p", help="Hardware preset (dryrun | h100_1gpu | h100_2gpu)"),
    ] = VastPreset.DRYRUN,
    gpu: Annotated[
        list[str] | None,
        typer.Option("--gpu", help="Filter by GPU name (repeatable, e.g. --gpu 'H100 SXM')"),
    ] = None,
    num_gpus: Annotated[
        int | None, typer.Option("--num-gpus", "-n", help="Exact GPU count")
    ] = None,
    min_vram_gb: Annotated[
        float | None, typer.Option("--min-vram-gb", help="Minimum VRAM per GPU (GB)")
    ] = None,
    min_disk_gb: Annotated[
        int | None, typer.Option("--min-disk-gb", help="Minimum free disk (GB)")
    ] = None,
    max_dph: Annotated[
        float | None, typer.Option("--max-dph", help="Maximum $/hr total cap")
    ] = None,
    min_inet_down: Annotated[
        float | None, typer.Option("--min-inet-down", help="Minimum download Mbps")
    ] = None,
    verified_only: Annotated[
        bool, typer.Option("--verified/--any-host", help="Require Vast-verified datacenters")
    ] = True,
    limit: Annotated[int, typer.Option("--limit", "-l", help="Max offers to show")] = 10,
) -> None:
    """Search rentable Vast.ai GPU offers sorted cheapest-first."""
    from rlvr_analysis.ops import search_vast_offers

    _, api_key = _require_vast_api_key()
    spec = _resolve_offer_spec(
        preset,
        gpu=gpu,
        num_gpus=num_gpus,
        min_vram_gb=min_vram_gb,
        min_disk_gb=min_disk_gb,
        max_dph=max_dph,
        min_inet_down=min_inet_down,
        verified_only=verified_only,
    )
    offers = search_vast_offers(spec, api_key, limit=limit)
    if not offers:
        typer.echo(
            f"No Vast.ai offers matched preset='{preset}' (max_dph={spec.max_dph}, "
            f"disk>={spec.min_disk_gb}GB). Try raising --max-dph or --any-host."
        )
        raise typer.Exit(code=1)
    typer.echo(_format_offer_table(offers))


@vast_app.command("ls")
def vast_ls() -> None:
    """List your Vast.ai instances with status, $/hr burn rate, and SSH endpoint."""
    from rlvr_analysis.ops import list_vast_instances

    _, api_key = _require_vast_api_key()
    instances = list_vast_instances(api_key)
    if not instances:
        typer.echo("No Vast.ai instances found.")
        return
    header = f"{'ID':>10}  {'STATUS':<10}  {'INTENDED':<10}  {'GPU':<18}  {'N':>2}  {'$/HR':>6}  {'DISK':>6}  SSH"
    typer.echo(header)
    typer.echo("-" * len(header))
    for inst in instances:
        dph = f"${inst.dph_total:.2f}" if inst.dph_total is not None else "?"
        disk = f"{inst.disk_space_gb:.0f}GB" if inst.disk_space_gb is not None else "?"
        intended = inst.intended_status or "-"
        ssh_cmd = (
            f"ssh -p {inst.ssh_port} {inst.ssh_target}"
            if (inst.ssh_target and inst.ssh_port is not None)
            else "-"
        )
        typer.echo(
            f"{inst.instance_id:>10}  {inst.status:<10}  {intended:<10}  {(inst.gpu_name or '?'):<18}  "
            f"{(inst.num_gpus or 0):>2}  {dph:>6}  {disk:>6}  {ssh_cmd}"
        )


@vast_app.command("up")
def vast_up(
    preset: Annotated[
        VastPreset,
        typer.Option("--preset", "-p", help="Hardware preset (dryrun | h100_1gpu | h100_2gpu)"),
    ] = VastPreset.DRYRUN,
    offer_id: Annotated[
        int | None,
        typer.Option("--offer-id", help="Explicit Vast.ai offer ID (skips marketplace search)"),
    ] = None,
    gpu: Annotated[
        list[str] | None, typer.Option("--gpu", help="Override preset GPU filter (repeatable)")
    ] = None,
    num_gpus: Annotated[
        int | None, typer.Option("--num-gpus", "-n", help="Override GPU count")
    ] = None,
    disk_gb: Annotated[
        int | None, typer.Option("--disk-gb", help="Container disk allocation in GB")
    ] = None,
    max_dph: Annotated[
        float | None, typer.Option("--max-dph", help="Hard $/hr cap for auto-selected offer")
    ] = None,
    image: Annotated[
        str, typer.Option("--image", help="Docker image to launch")
    ] = VAST_DEFAULT_IMAGE,
    label: Annotated[
        str, typer.Option("--label", help="Vast.ai instance label")
    ] = VAST_DEFAULT_LABEL,
    repo_url: Annotated[
        str, typer.Option("--repo-url", help="Git repo URL to clone on bootstrap")
    ] = VAST_DEFAULT_REPO_URL,
    branch: Annotated[
        str, typer.Option("--branch", help="Git branch to checkout on bootstrap")
    ] = VAST_DEFAULT_BRANCH,
    remote_dir: Annotated[
        str, typer.Option("--remote-dir", help="Remote repo directory")
    ] = DEFAULT_REMOTE_DIR,
    env_file: Annotated[
        Path, typer.Option("--env-file", help="Local .env file to upload during bootstrap")
    ] = Path(ENV_FILE),
    bootstrap: Annotated[
        bool,
        typer.Option(
            "--bootstrap/--no-bootstrap",
            help="Wait for SSH, clone repo, upload .env, and run scripts/setup_vast.sh",
        ),
    ] = True,
    wait_timeout_sec: Annotated[
        int, typer.Option("--wait-timeout", help="Seconds to wait for SSH readiness")
    ] = 600,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Skip interactive rental confirmation prompt")
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print resolved API request without renting")
    ] = False,
) -> None:
    """Rent a Vast.ai GPU box, wait for SSH, clone the repo, upload `.env`, and run `setup_vast.sh`."""
    from rlvr_analysis.ops import (
        bootstrap_vast_instance,
        build_vast_create_payload,
        build_vast_search_query,
        create_vast_instance,
        ensure_vast_ssh_key,
        search_vast_offers,
        wait_for_vast_ssh,
    )

    spec = _resolve_offer_spec(
        preset,
        gpu=gpu,
        num_gpus=num_gpus,
        min_disk_gb=disk_gb,
        max_dph=max_dph,
        image=image,
    )
    eff_disk = int(disk_gb if disk_gb is not None else spec.min_disk_gb)
    create_payload = build_vast_create_payload(image=spec.image, disk_gb=eff_disk, label=label)

    if dry_run:
        typer.echo("=== DRY RUN (rlvr vast up) ===")
        if offer_id is None:
            typer.echo("Search query (POST /api/v0/bundles/):")
            typer.echo(dumps_pretty(build_vast_search_query(spec, limit=10)))
        else:
            typer.echo(f"Selected offer_id: {offer_id}")
        typer.echo("Create payload (PUT /api/v0/asks/<offer_id>/):")
        typer.echo(dumps_pretty(create_payload))
        return

    _, api_key = _require_vast_api_key()

    chosen_offer_id = offer_id
    chosen_summary = f"offer {offer_id}"
    if chosen_offer_id is None:
        offers = search_vast_offers(spec, api_key, limit=10)
        if not offers:
            typer.echo(
                f"No Vast.ai offers matched preset='{preset}' (max_dph={spec.max_dph}, "
                f"disk>={eff_disk}GB).",
                err=True,
            )
            raise typer.Exit(code=1)
        best = offers[0]
        if (
            spec.max_dph is not None
            and best.dph_total is not None
            and best.dph_total > spec.max_dph
        ):
            typer.echo(
                f"Cheapest offer ({best.offer_id}) is ${best.dph_total:.2f}/hr > "
                f"max_dph=${spec.max_dph:.2f}/hr; refusing to rent.",
                err=True,
            )
            raise typer.Exit(code=1)
        chosen_offer_id = best.offer_id
        dph_str = f"${best.dph_total:.2f}/hr" if best.dph_total is not None else "?/hr"
        chosen_summary = (
            f"offer {best.offer_id} ({best.num_gpus}x {best.gpu_name}, {dph_str}, "
            f"{best.geolocation or 'unknown loc'})"
        )

    typer.echo(f"Target: {chosen_summary} | disk={eff_disk}GB | image={spec.image}")
    if not yes and not typer.confirm("Rent this Vast.ai instance now?", default=False):
        typer.echo("Cancelled.")
        raise typer.Exit(code=0)

    ensure_vast_ssh_key(api_key)
    instance_id = create_vast_instance(
        chosen_offer_id,
        api_key,
        image=spec.image,
        disk_gb=eff_disk,
        label=label,
    )
    typer.echo(f"Created instance {instance_id}. Waiting for SSH (timeout={wait_timeout_sec}s)...")
    info = wait_for_vast_ssh(instance_id, api_key, timeout_sec=float(wait_timeout_sec))
    typer.echo(f"SSH ready: ssh -p {info.ssh_port} {info.ssh_target}")

    if bootstrap:
        typer.echo(
            "Bootstrapping remote workspace (git bundle sync + .env upload + setup_vast.sh)..."
        )
        bootstrap_vast_instance(
            info,
            repo_url=repo_url,
            branch=branch,
            remote_dir=remote_dir,
            local_env_path=env_file if env_file.exists() else None,
            sync_local=True,
        )

    typer.echo(
        f"\nInstance ready!\n"
        f"  ID:   {info.instance_id}\n"
        f"  SSH:  ssh -p {info.ssh_port} {info.ssh_target}\n"
        f"  Run:  uv run rlvr vast run --id {info.instance_id} --name smoke --cmd 'make smoke-test'\n"
        f"  Stop: uv run rlvr vast stop --id {info.instance_id}"
    )


@vast_app.command("bootstrap")
def vast_bootstrap(
    instance_id: Annotated[
        int | None, typer.Option("--id", help="Vast.ai instance ID (defaults to VAST_INSTANCE_ID)")
    ] = None,
    repo_url: Annotated[
        str, typer.Option("--repo-url", help="Git repo URL")
    ] = VAST_DEFAULT_REPO_URL,
    branch: Annotated[str, typer.Option("--branch", help="Git branch")] = VAST_DEFAULT_BRANCH,
    remote_dir: Annotated[
        str, typer.Option("--remote-dir", help="Remote repo directory")
    ] = DEFAULT_REMOTE_DIR,
    env_file: Annotated[Path, typer.Option("--env-file", help="Local .env file to upload")] = Path(
        ENV_FILE
    ),
) -> None:
    """Clone/update repo, upload sanitized `.env`, and run `setup_vast.sh` on an existing box."""
    from rlvr_analysis.ops import bootstrap_vast_instance, fetch_vast_instance

    settings, api_key = _require_vast_api_key()
    eff_id = _resolve_vast_instance_id(instance_id, settings)
    info = fetch_vast_instance(eff_id, api_key)
    bootstrap_vast_instance(
        info,
        repo_url=repo_url,
        branch=branch,
        remote_dir=remote_dir,
        local_env_path=env_file if env_file.exists() else None,
    )
    typer.echo(f"Bootstrap complete on instance {eff_id} ({info.ssh_target}:{info.ssh_port}).")


@vast_app.command("run")
def vast_run(
    name: Annotated[str, typer.Option("--name", "-n", help="Remote tmux session name")],
    cmd: Annotated[str, typer.Option("--cmd", "-c", help="Command to run inside remote tmux")],
    instance_id: Annotated[
        int | None, typer.Option("--id", help="Vast.ai instance ID (defaults to VAST_INSTANCE_ID)")
    ] = None,
    remote_dir: Annotated[
        str, typer.Option("--remote-dir", help="Remote repo directory")
    ] = DEFAULT_REMOTE_DIR,
    sync_code: Annotated[
        bool,
        typer.Option(
            "--sync-code",
            help="Push local git HEAD via `git bundle` before starting (works for private repos)",
        ),
    ] = False,
    git_pull: Annotated[
        bool, typer.Option("--git-pull", help="Run `git pull --ff-only` remotely before starting")
    ] = False,
    sync_env: Annotated[
        bool, typer.Option("--sync-env", help="Re-upload local `.env` before starting")
    ] = False,
    env_file: Annotated[
        Path, typer.Option("--env-file", help="Local .env path (used with --sync-env)")
    ] = Path(ENV_FILE),
    auto_stop: Annotated[
        bool,
        typer.Option(
            "--auto-stop",
            help="Push HF artifacts and STOP the Vast.ai instance automatically when `cmd` finishes",
        ),
    ] = False,
    watch_after: Annotated[
        bool, typer.Option("--watch", help="Start `rlvr watch` locally after launching the job")
    ] = False,
) -> None:
    """Launch a job inside detached `tmux` on a Vast.ai instance from your laptop."""
    from rlvr_analysis.ops import fetch_vast_instance, launch_remote_tmux_job, watch_vast_instance

    settings, api_key = _require_vast_api_key()
    eff_id = _resolve_vast_instance_id(instance_id, settings)
    info = fetch_vast_instance(eff_id, api_key)
    launch_remote_tmux_job(
        info,
        name=name,
        cmd=cmd,
        remote_dir=remote_dir,
        sync_code=sync_code,
        git_pull=git_pull,
        local_env_path=env_file if sync_env else None,
        auto_stop=auto_stop,
    )
    typer.echo(
        f"Launched remote tmux '{name}' on instance {eff_id}.\n"
        f"  Attach: ssh -t -p {info.ssh_port} {info.ssh_target} 'tmux attach -t {name}'"
    )
    if watch_after:
        rc = watch_vast_instance(instance_id=eff_id, remote_dir=remote_dir, settings=settings)
        if rc != 0:
            raise typer.Exit(code=rc)


@vast_app.command("ssh")
def vast_ssh(
    instance_id: Annotated[
        int | None, typer.Option("--id", help="Vast.ai instance ID (defaults to VAST_INSTANCE_ID)")
    ] = None,
    remote_dir: Annotated[
        str, typer.Option("--remote-dir", help="Remote directory to cd into")
    ] = DEFAULT_REMOTE_DIR,
) -> None:
    """Open an interactive SSH shell directly inside `/workspace/rlvr-analysis`."""
    from rlvr_analysis.ops import fetch_vast_instance, open_vast_ssh

    settings, api_key = _require_vast_api_key()
    eff_id = _resolve_vast_instance_id(instance_id, settings)
    info = fetch_vast_instance(eff_id, api_key)
    rc = open_vast_ssh(info, remote_dir=remote_dir)
    if rc != 0:
        raise typer.Exit(code=rc)


@vast_app.command("pull")
def vast_pull(
    remote_path: Annotated[
        str,
        typer.Argument(
            help="Remote path (relative to repo dir, e.g. runs/step0_audit/manual_check.md)"
        ),
    ],
    local_path: Annotated[
        Path | None, typer.Argument(help="Local destination path (defaults to same relative path)")
    ] = None,
    instance_id: Annotated[
        int | None, typer.Option("--id", help="Vast.ai instance ID (defaults to VAST_INSTANCE_ID)")
    ] = None,
    remote_dir: Annotated[
        str, typer.Option("--remote-dir", help="Remote repo directory")
    ] = DEFAULT_REMOTE_DIR,
) -> None:
    """Download a file or folder (e.g. `runs/step0_audit/manual_check.md`) from Vast.ai via `scp`."""
    from rlvr_analysis.ops import fetch_vast_instance, pull_remote_path

    settings, api_key = _require_vast_api_key()
    eff_id = _resolve_vast_instance_id(instance_id, settings)
    info = fetch_vast_instance(eff_id, api_key)
    dest = local_path if local_path is not None else Path(remote_path.lstrip("/"))
    pull_remote_path(info, remote_path=remote_path, local_path=dest, remote_dir=remote_dir)
    typer.echo(f"Pulled {remote_path} -> {dest}")


@vast_app.command("start")
def vast_start(
    instance_id: Annotated[
        int | None, typer.Option("--id", help="Vast.ai instance ID (defaults to VAST_INSTANCE_ID)")
    ] = None,
    wait: Annotated[
        bool, typer.Option("--wait/--no-wait", help="Wait until SSH is ready after starting")
    ] = True,
    wait_timeout_sec: Annotated[
        int, typer.Option("--wait-timeout", help="Seconds to wait for SSH readiness")
    ] = 300,
) -> None:
    """Resume a stopped Vast.ai instance."""
    from rlvr_analysis.ops import (
        fix_remote_cuda_compat,
        start_vast_instance,
        stop_vast_instance,
        wait_for_vast_ssh,
    )

    settings, api_key = _require_vast_api_key()
    eff_id = _resolve_vast_instance_id(instance_id, settings)
    start_vast_instance(eff_id, api_key)
    if wait:
        try:
            info = wait_for_vast_ssh(eff_id, api_key, timeout_sec=float(wait_timeout_sec))
        except BaseException:
            # Always roll back intended_status -> stopped if start times out or is cancelled,
            # so Vast.ai never silently boots an abandoned instance hours later when GPUs free up.
            with contextlib.suppress(Exception):
                stop_vast_instance(eff_id, api_key)
            raise
        fix_remote_cuda_compat(info)
        typer.echo(f"Instance {eff_id} ready: ssh -p {info.ssh_port} {info.ssh_target}")
    else:
        typer.echo(f"Sent START to Vast.ai instance {eff_id}.")


@vast_app.command("stop")
def vast_stop(
    instance_id: Annotated[
        int | None, typer.Option("--id", help="Vast.ai instance ID (defaults to VAST_INSTANCE_ID)")
    ] = None,
) -> None:
    """Safely STOP a Vast.ai instance (halts GPU billing while preserving `/workspace` disk)."""
    from rlvr_analysis.ops import stop_vast_instance

    settings, api_key = _require_vast_api_key()
    eff_id = _resolve_vast_instance_id(instance_id, settings)
    stop_vast_instance(eff_id, api_key)
    typer.echo(f"Stopped Vast.ai instance {eff_id} (disk preserved).")


@vast_app.command("destroy")
def vast_destroy(
    instance_id: Annotated[
        int | None, typer.Option("--id", help="Vast.ai instance ID (defaults to VAST_INSTANCE_ID)")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip confirmation prompt")] = False,
) -> None:
    """Permanently DESTROY a Vast.ai instance (halts storage billing and deletes disk)."""
    from rlvr_analysis.ops import destroy_vast_instance

    settings, api_key = _require_vast_api_key()
    eff_id = _resolve_vast_instance_id(instance_id, settings)
    if not yes and not typer.confirm(
        f"Permanently DESTROY Vast.ai instance {eff_id} (deletes /workspace disk)?",
        default=False,
    ):
        typer.echo("Cancelled.")
        raise typer.Exit(code=0)
    destroy_vast_instance(eff_id, api_key)
    typer.echo(f"Destroyed Vast.ai instance {eff_id}.")


if __name__ == "__main__":
    app()
