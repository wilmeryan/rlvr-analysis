"""CPU unit tests for Vast.ai provisioning, bootstrap, remote tmux job runner, and CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from rlvr_analysis import ops
from rlvr_analysis.cli import app
from rlvr_analysis.constants import VAST_DEFAULT_IMAGE, VastPreset

runner = CliRunner()


def test_build_vast_search_query_normalizes_gpu_and_presets() -> None:
    dryrun_q = ops.build_vast_search_query(ops.VAST_PRESETS[VastPreset.DRYRUN], limit=5)
    assert dryrun_q["num_gpus"] == {"eq": 1}
    assert dryrun_q["verified"] == {"eq": True}
    assert dryrun_q["rentable"] == {"eq": True}
    assert dryrun_q["rented"] == {"eq": False}
    assert dryrun_q["dph_total"] == {"lte": 0.6}
    assert dryrun_q["allocated_storage"] == 80
    assert dryrun_q["limit"] == 5
    assert "RTX 4090" in dryrun_q["gpu_name"]["in"]

    single_gpu_spec = ops.VAST_PRESETS[VastPreset.H100_2GPU].model_copy(
        update={"gpu_names": ("H100_SXM",)}
    )
    h100_q = ops.build_vast_search_query(single_gpu_spec)
    assert h100_q["num_gpus"] == {"eq": 2}
    assert h100_q["gpu_name"] == {"eq": "H100 SXM"}
    assert ops.VAST_PRESETS[VastPreset.H100_1GPU].gpu_names == ("H100 SXM",)
    assert ops.VAST_PRESETS[VastPreset.H100_2GPU].gpu_names == ("H100 SXM",)


def test_search_list_create_start_destroy_vast_api(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def fake_request(
        method: str,
        path: str,
        api_key: str,
        payload: dict[str, Any] | None = None,
        timeout_sec: float = 15.0,
    ) -> dict[str, Any]:
        assert api_key == "vast_key"
        calls.append((method, path, payload))
        if path == "bundles/":
            return {
                "offers": [
                    {
                        "id": 200,
                        "gpu_name": "RTX 4090",
                        "num_gpus": 1,
                        "gpu_ram": 24576,
                        "dph_total": 0.42,
                        "disk_space": 120,
                        "inet_down": 600,
                        "reliability2": 0.99,
                        "cuda_max_good": 12.4,
                        "geolocation": "US",
                    },
                    {
                        "id": 100,
                        "gpu_name": "RTX 3090",
                        "num_gpus": 1,
                        "gpu_ram": 24576,
                        "dph_total": 0.25,
                        "disk_space": 100,
                        "inet_down": 500,
                        "reliability2": 0.98,
                        "cuda_max_good": 12.2,
                        "geolocation": "CA",
                    },
                ]
            }
        if path == "instances/":
            return {
                "instances": [
                    {
                        "id": 999,
                        "actual_status": "running",
                        "gpu_name": "H100 SXM",
                        "num_gpus": 2,
                        "dph_total": 5.2,
                        "disk_space": 200,
                        "ssh_host": "ssh5.vast.ai",
                        "ssh_port": 31234,
                    }
                ]
            }
        if path == "asks/100/":
            return {"success": True, "new_contract": 999}
        return {"success": True}

    monkeypatch.setattr(ops, "_vast_api_request", fake_request)

    offers = ops.search_vast_offers(ops.VAST_PRESETS[VastPreset.DRYRUN], "vast_key")
    assert [o.offer_id for o in offers] == [100, 200]
    assert offers[0].vram_gb == 24.0

    contract_id = ops.create_vast_instance(100, "vast_key", image=VAST_DEFAULT_IMAGE, disk_gb=80)
    assert contract_id == 999

    instances = ops.list_vast_instances("vast_key")
    assert len(instances) == 1
    assert instances[0].instance_id == 999
    assert instances[0].ssh_target == "root@ssh5.vast.ai"

    assert ops.start_vast_instance(999, "vast_key") is True
    assert ops.destroy_vast_instance(999, "vast_key") is True

    assert [c[:2] for c in calls] == [
        ("POST", "bundles/"),
        ("PUT", "asks/100/"),
        ("GET", "instances/"),
        ("PUT", "instances/999/"),
        ("DELETE", "instances/999/"),
    ]


def test_render_remote_env_text_strips_instance_id_and_enables_cache_root() -> None:
    local_env = (
        "WANDB_API_KEY=w_secret\n"
        "VAST_API_KEY=v_secret\n"
        "VAST_INSTANCE_ID=12345\n"
        "# CACHE_ROOT=/workspace/.cache\n"
        "HF_TOKEN=hf_secret\n"
    )
    rendered = ops.render_remote_env_text(local_env)
    assert "WANDB_API_KEY=w_secret" in rendered
    assert "HF_TOKEN=hf_secret" in rendered
    assert "VAST_INSTANCE_ID=12345" not in rendered
    assert "CACHE_ROOT=/workspace/.cache" in rendered

    # Preserves an explicit custom CACHE_ROOT if already active
    custom = ops.render_remote_env_text("CACHE_ROOT=/mnt/nvme/cache\n")
    assert "CACHE_ROOT=/mnt/nvme/cache" in custom
    assert "/workspace/.cache" not in custom


def test_bootstrap_and_launch_remote_tmux_job_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("VAST_API_KEY=test\nVAST_INSTANCE_ID=99\n", encoding="utf-8")

    info = ops.VastInstanceInfo(
        instance_id=99,
        status="running",
        ssh_host="ssh9.vast.ai",
        ssh_port=22022,
    )
    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> Any:
        recorded_cmds.append(list(cmd))

        class _Res:
            returncode = 0
            stdout = "ok"

        return _Res()

    monkeypatch.setattr(ops.subprocess, "run", fake_run)

    ops.bootstrap_vast_instance(
        info,
        repo_url="https://example.com/repo.git",
        branch="main",
        remote_dir="/workspace/rlvr-analysis",
        local_env_path=env_file,
    )
    assert any(c[:3] == ["git", "bundle", "create"] for c in recorded_cmds)
    assert any(
        c[0] == "scp" and "root@ssh9.vast.ai:/tmp/rlvr_analysis_sync.bundle" in c
        for c in recorded_cmds
    )
    assert any(
        c[0] == "scp" and "root@ssh9.vast.ai:/workspace/rlvr-analysis/.env" in c
        for c in recorded_cmds
    )
    assert any("bash scripts/setup_vast.sh" in " ".join(c) for c in recorded_cmds)

    # Also supports remote git clone for public repos when sync_local=False
    recorded_cmds.clear()
    ops.bootstrap_vast_instance(
        info,
        repo_url="https://example.com/repo.git",
        branch="main",
        remote_dir="/workspace/rlvr-analysis",
        local_env_path=None,
        sync_local=False,
    )
    assert any("git clone --branch main" in " ".join(c) for c in recorded_cmds)

    recorded_cmds.clear()
    ops.launch_remote_tmux_job(
        info,
        name="smoke",
        cmd="make smoke-test",
        remote_dir="/workspace/rlvr-analysis",
        git_pull=True,
        auto_stop=True,
    )
    assert any("git pull --ff-only" in " ".join(c) for c in recorded_cmds)
    launch_line = " ".join(recorded_cmds[-1])
    assert "rlvr_analysis.cli tmux --name smoke" in launch_line
    assert "make smoke-test" in launch_line
    assert "rlvr_analysis.cli sync --mode push" in launch_line
    assert "rlvr_analysis.cli vast stop --id 99" in launch_line


def test_ensure_vast_ssh_key_registers_local_pubkey_when_account_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pub = tmp_path / "id_ed25519.pub"
    pub.write_text("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITEST user@host\n", encoding="utf-8")
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def fake_request(
        method: str,
        path: str,
        api_key: str,
        payload: dict[str, Any] | None = None,
        timeout_sec: float = 15.0,
    ) -> Any:
        calls.append((method, path, payload))
        if method == "GET":
            return []
        return {"success": True}

    monkeypatch.setattr(ops, "_vast_api_request", fake_request)
    assert ops.ensure_vast_ssh_key("k", pubkey_candidates=(pub,)) is True
    assert calls == [
        ("GET", "ssh/", None),
        ("POST", "ssh/", {"ssh_key": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITEST user@host"}),
    ]


def test_cli_vast_up_dry_run_and_price_cap_and_destroy_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    res = runner.invoke(app, ["vast", "up", "--preset", "h100_2gpu", "--dry-run"])
    assert res.exit_code == 0, res.output
    assert "POST /api/v0/bundles/" in res.output
    assert "H100 SXM" in res.output
    assert VAST_DEFAULT_IMAGE in res.output

    # Refuses to rent if cheapest offer exceeds max_dph
    monkeypatch.setenv("VAST_API_KEY", "vast_test_key")
    expensive = ops.VastOffer(
        id=555,
        gpu_name="H100 SXM",
        num_gpus=2,
        gpu_ram=81920,
        dph_total=9.99,
        disk_space=300,
    )
    monkeypatch.setattr(ops, "search_vast_offers", lambda spec, api_key, limit=10: [expensive])
    res_cap = runner.invoke(
        app, ["vast", "up", "--preset", "h100_2gpu", "--max-dph", "6.0", "--yes"]
    )
    assert res_cap.exit_code == 1
    assert "refusing to rent" in res_cap.output

    # Destroy requires confirmation unless --yes
    destroyed: list[int] = []
    monkeypatch.setattr(
        ops, "destroy_vast_instance", lambda iid, key: destroyed.append(iid) or True
    )
    res_cancel = runner.invoke(app, ["vast", "destroy", "--id", "777"], input="n\n")
    assert res_cancel.exit_code == 0
    assert destroyed == []

    res_yes = runner.invoke(app, ["vast", "destroy", "--id", "777", "--yes"])
    assert res_yes.exit_code == 0
    assert destroyed == [777]


def test_cli_tmux_quotes_commands_with_single_quotes_and_semicolons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    tmux_calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> Any:
        tmux_calls.append(list(cmd))

        class _Res:
            returncode = 1 if cmd[:2] == ["tmux", "has-session"] else 0

        return _Res()

    monkeypatch.setattr("rlvr_analysis.cli.subprocess.run", fake_run)
    res = runner.invoke(app, ["tmux", "--name", "job1", "--cmd", "echo 'hello world'; echo done"])
    assert res.exit_code == 0, res.output
    launch = tmux_calls[-1]
    assert launch[:4] == ["tmux", "new-session", "-d", "-s"]
    # Command is shell-quoted safely for bash -lc and grouped so both commands tee to the log
    assert launch[-1].startswith("bash -lc ")
    assert "{ echo" in launch[-1]


def test_h100_4gpu_preset_and_cuda_compat_restart_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = ops.VAST_PRESETS[ops.VastPreset.H100_4GPU]
    assert spec.num_gpus == 4
    assert spec.gpu_names == ("H100 SXM",)
    assert spec.min_reliability >= 0.98

    recorded: list[list[str]] = []
    monkeypatch.setattr(ops.subprocess, "run", lambda cmd, **kw: recorded.append(list(cmd)))
    info = ops.VastInstanceInfo(
        instance_id=42, status="running", ssh_host="ssh5.vast.ai", ssh_port=13446
    )
    ops.fix_remote_cuda_compat(info)
    assert len(recorded) == 1
    assert "ldconfig" in recorded[0][-1]
    assert "/compat" in recorded[0][-1]
