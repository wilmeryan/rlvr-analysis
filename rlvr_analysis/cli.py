"""Unified Typer CLI for rlvr-analysis (composes with Hydra configs, Pydantic EnvSettings, and verl)."""

from __future__ import annotations

import glob
import shlex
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
) -> None:
    """Create deterministic Step-0 A_0 PEFT adapters (explicitly excluding lm_head)."""
    for r_cfg in _lora_presets(rank, (LoraPreset.R1, LoraPreset.R32)):
        _run_module(
            PipelineModule.INIT_LORA,
            [*_hydra_aux_args("init_lora"), hydra_override("lora", r_cfg)],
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
            help="Surgical LoRA knockout (drop_attn | drop_mlp | drop_layers:L1-L2 | keep_layers:L1-L2)",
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

    wrapped = f"bash -lc 'set -o pipefail; {cmd} 2>&1 | tee {shlex.quote(str(log_file))}'"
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


if __name__ == "__main__":
    app()
