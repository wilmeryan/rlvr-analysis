"""Unified Typer CLI for rlvr-analysis (composes with Hydra configs, Pydantic EnvSettings, and verl)."""

from __future__ import annotations

import glob
import json
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer
import yaml

from rlvr_analysis.config import (
    DEFAULT_SWEEP_FILE,
    NOTEBOOK_GLOB,
    EnvSettings,
    PromptTemplate,
    RankTarget,
    ReplayMode,
    SyncMode,
    TaskName,
    TaskTarget,
    WorkspacePaths,
    sync_hf_artifacts,
)

app = typer.Typer(
    name="rlvr",
    help="rlvr-analysis CLI — Switch vs. Skill in RLVR (Hydra + verl + Vast.ai + W&B).",
    no_args_is_help=True,
)


def _run_module(module: str, args: list[str]) -> None:
    cmd = [sys.executable, "-m", module, *args]
    typer.echo(f"$ {' '.join(shlex.quote(c) for c in cmd)}")
    subprocess.run(cmd, env=EnvSettings().build_subprocess_env(), check=True)


@app.command()
def train(
    exp: Annotated[
        str, typer.Option("--exp", "-e", help="Hydra preset in configs/exp/")
    ] = "post1_kk_r32",
    seed: Annotated[
        int, typer.Option("--seed", "-s", help="Rollout/data seed (A_0 stays fixed)")
    ] = 1,
    infra: Annotated[
        str, typer.Option("--infra", help="Infra config (h100_1gpu | h100_2gpu)")
    ] = "h100_1gpu",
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
    _run_module(
        "rlvr_analysis.train.launch_verl",
        [
            f"+exp={exp}",
            f"seed={seed}",
            f"infra={infra}",
            f"dry_run={'true' if dry_run else 'false'}",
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
    ] = "killswitch",
    infra: Annotated[
        str, typer.Option("--infra", help="Infra config (h100_1gpu | h100_2gpu)")
    ] = "h100_1gpu",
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

    cfg = yaml.safe_load(file.read_text(encoding="utf-8"))
    runs = cfg.get(phase, [])
    if not runs:
        typer.echo(f"No runs found for phase '{phase}' in {file}", err=True)
        raise typer.Exit(code=1)

    ws = WorkspacePaths()
    for idx, entry in enumerate(runs, 1):
        exp = entry["exp"]
        seed = int(entry.get("seed", 1))
        overrides = list(entry.get("overrides", []))

        exp_name = f"{exp}_s{seed}"
        for ov in overrides:
            if ov.startswith("exp_name="):
                exp_name = ov.split("=", 1)[1]

        if ws.run(exp_name).done_file.exists() and not dry_run:
            typer.echo(f"[{idx}/{len(runs)}] Skipping completed run: {exp_name}")
            continue

        typer.echo(f"\n[{idx}/{len(runs)}] Sweep entry: {exp_name}")
        train(exp=exp, seed=seed, infra=infra, dry_run=dry_run, override=overrides)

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
            "rlvr_analysis.data.build_math",
            [f"task={TaskName.MATH}", f"task.template={template}"],
        )
    if task in (TaskTarget.ALL, TaskTarget.KK):
        _run_module(
            "rlvr_analysis.data.build_kk",
            [
                f"task={TaskName.KK}",
                f"task.template={template}",
                f"task.use_one_shot_n2={'true' if one_shot_n2 else 'false'}",
            ],
        )


@app.command("init-lora")
def init_lora(
    rank: Annotated[
        RankTarget, typer.Option("--rank", "-r", help="LoRA rank to initialize")
    ] = RankTarget.ALL,
) -> None:
    """Create deterministic Step-0 A_0 PEFT adapters (explicitly excluding lm_head)."""
    ranks = ["r1", "r32"] if rank is RankTarget.ALL else [f"r{rank}"]
    for r_cfg in ranks:
        _run_module("rlvr_analysis.train.init_lora", [f"lora={r_cfg}"])


@app.command("step0-audit")
def step0_audit(
    override: Annotated[
        list[str] | None,
        typer.Option("--override", "-o", help="Extra Hydra override"),
    ] = None,
) -> None:
    """Run 10-minute Step-0 template audit on Qwen3-8B-Base and dump Gate 1 manual_check.md."""
    _run_module("rlvr_analysis.eval.step0_audit", list(override or []))


@app.command("sft-replay")
def sft_replay(
    source_run: Annotated[
        str, typer.Option("--source-run", help="Source RL run dir name under runs/")
    ] = "post1_kk_r32_s1",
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
    exp_preset = (
        "post1_math_sft_last" if TaskName.MATH.value in source_run.lower() else "post1_kk_sft_last"
    )
    ranks = ["r32", "r1"] if rank is RankTarget.ALL else [f"r{rank}"]
    for r_cfg in ranks:
        _run_module(
            "rlvr_analysis.train.run_sft_replay",
            [
                f"+exp={exp_preset}",
                f"lora={r_cfg}",
                f"algo.source_run={source_run}",
                f"algo.mode={mode}",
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
        "rlvr_analysis.eval.eval_checkpoint",
        [
            f"task={task}",
            f"eval.adapter_path={'null' if adapter is None else adapter}",
            f"eval.lora_mask={'null' if lora_mask is None else lora_mask}",
            f"eval.val_file={'null' if val_file is None else val_file}",
            f"eval.max_tokens={'null' if max_tokens is None else max_tokens}",
            f"eval.n_samples={n_samples}",
            f"eval.full_math500={'true' if full_math500 else 'false'}",
            f"eval.full_test={'true' if full_test else 'false'}",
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
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    mean_cos = sum(r["cos_delta_W"] for r in rows) / max(len(rows), 1)
    mean_sub = sum(r["read_subspace_overlap"] for r in rows) / max(len(rows), 1)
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
    _run_module("rlvr_analysis.autopsy.rollout_diff", [f"task={task}", *(override or [])])


@app.command()
def plots(
    override: Annotated[
        list[str] | None,
        typer.Option("--override", "-o", help="Extra Hydra override"),
    ] = None,
) -> None:
    """Render Post 1 headline SVGs (Figs 1–4) from logged eval summaries & metrics."""
    _run_module("rlvr_analysis.plots.post1_figures", list(override or []))


@app.command("env")
def inspect_env() -> None:
    """Print resolved `.env` & OS runtime settings (`EnvSettings`, secrets masked)."""
    typer.echo(json.dumps(EnvSettings().masked_summary(), indent=2))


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
    port: Annotated[int, typer.Option("--port", "-p", help="SSH port")] = 22,
    remote_dir: Annotated[
        str, typer.Option("--remote-dir", help="Repo path on remote Vast.ai host")
    ] = "/workspace/rlvr-analysis",
    interval: Annotated[int, typer.Option("--interval", help="Polling interval in seconds")] = 60,
    stall_minutes: Annotated[
        float,
        typer.Option("--stall-minutes", help="Alert if active train.log has no output for N min"),
    ] = 20.0,
    expected_runs: Annotated[
        int,
        typer.Option(
            "--expected-runs", help="Optional target DONE count for sweep completion alert"
        ),
    ] = 0,
    auto_stop_on_done: Annotated[
        bool,
        typer.Option(
            "--auto-stop-on-done",
            help="Stop Vast.ai instance via API once all --expected-runs have DONE",
        ),
    ] = False,
    once: Annotated[
        bool, typer.Option("--once", help="Run a single health check and exit (non-zero on alert)")
    ] = False,
) -> None:
    """Monitor a remote Vast.ai H100 instance from your laptop (API health, SSH step progress, idle burn)."""
    from rlvr_analysis.ops import watch_vast_instance

    rc = watch_vast_instance(
        instance_id=instance_id,
        ssh_target=ssh,
        ssh_port=port,
        remote_dir=remote_dir,
        interval_sec=interval,
        stall_minutes=stall_minutes,
        expected_runs=expected_runs,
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
    ] = "gpu_24gb",
    use_wandb: Annotated[
        bool, typer.Option("--wandb/--no-wandb", help="Log smoke run to W&B")
    ] = False,
    run_sft: Annotated[
        bool,
        typer.Option("--sft/--no-sft", help="Also verify 1-epoch SFT replay on dumped rollouts"),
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
    base_args = [
        "+exp=smoke_e2e",
        f"infra={infra}",
        f"logging.use_wandb={'true' if use_wandb else 'false'}",
        *(override or []),
    ]

    if dry_run:
        typer.echo("=== SMOKE TEST DRY RUN (Qwen3-0.6B-Base, 3 steps) ===")
        _run_module("rlvr_analysis.train.launch_verl", [*base_args, "dry_run=true"])
        return

    typer.echo("[smoke-test 1/4] Building tiny K&K smoke dataset (64 train / 16 val)...")
    _run_module("rlvr_analysis.data.build_kk", base_args)

    typer.echo("[smoke-test 2/4] Initializing Step-0 A_0 PEFT adapter (Qwen3-0.6B-Base, r=4)...")
    _run_module("rlvr_analysis.train.init_lora", base_args)

    typer.echo("[smoke-test 3/4] Running 3-step verl Dr. GRPO + vLLM rollout...")
    _run_module("rlvr_analysis.train.launch_verl", base_args)

    typer.echo(
        "[smoke-test 4/4] Verifying saved artifacts (A_0, adapter_config, rollouts_train)..."
    )
    smoke_paths = ws.run("smoke_e2e_s1")
    step0_cfg = json.loads((smoke_paths.step0_dir / "adapter_config.json").read_text())
    step2_cfg = json.loads((smoke_paths.step_ckpt_dir(2) / "adapter_config.json").read_text())
    assert step0_cfg["r"] == 4, step0_cfg
    assert step2_cfg["r"] == 4, step2_cfg
    assert step2_cfg["lora_alpha"] == 32, step2_cfg
    assert "lm_head" not in step2_cfg.get("target_modules", []), step2_cfg
    gz_files = list(smoke_paths.rollouts_train_dir.glob("*.jsonl.gz"))
    assert gz_files, f"No gzipped training rollouts found under {smoke_paths.rollouts_train_dir}"
    typer.echo(
        f"  [OK] Verified step_0 & step_2 PEFT adapters + {len(gz_files)} gzipped rollout batch(es)."
    )

    if run_sft:
        typer.echo("[smoke-test bonus] Running 1-epoch MLE SFT replay on dumped smoke batch...")
        _run_module(
            "rlvr_analysis.train.run_sft_replay",
            [
                "model=qwen3_0p6b_base",
                "algo=sft_replay",
                f"task.train_file={ws.smoke_kk_train_file}",
                "lora=r32",
                "lora.rank=4",
                f"lora.init_adapter_dir={ws.init_adapters_dir / 'smoke_r4_seed42'}",
                "algo.source_run=smoke_e2e_s1",
                "algo.epochs=1",
                "algo.batch_size=8",
                "algo.micro_batch_size=2",
                "algo.max_seq_len=1024",
                "exp_name=smoke_e2e_sft_s1",
                f"logging.use_wandb={'true' if use_wandb else 'false'}",
            ],
        )

    typer.echo("SMOKE TEST PASSED! Pipeline is ready for H100 Step-0 audit & Kill Switch.")


if __name__ == "__main__":
    app()
