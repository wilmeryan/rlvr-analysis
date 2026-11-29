"""Vast.ai instance lifecycle (API status, safe auto-stop) and external SSH/API job health watcher."""

from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from typing import Any

from rlvr_analysis.config import VAST_API_BASE_URL, EnvSettings, WatchAlertKind, get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class VastInstanceInfo:
    instance_id: int
    status: str
    dph_total: float | None = None
    gpu_util: float | None = None
    disk_space_gb: float | None = None
    ssh_host: str | None = None
    ssh_port: int | None = None


@dataclass(frozen=True)
class RemoteRunSnapshot:
    ok: bool
    error: str | None = None
    gpu_util: float | None = None
    gpu_mem_used_gb: float | None = None
    gpu_mem_total_gb: float | None = None
    disk_free_gb: float | None = None
    active_run: str | None = None
    latest_step: int | None = None
    log_age_sec: float | None = None
    done_runs: int = 0
    total_runs: int = 0


@dataclass(frozen=True)
class WatchAlert:
    kind: WatchAlertKind
    message: str


def _vast_api_request(
    method: str,
    path: str,
    api_key: str,
    payload: dict[str, Any] | None = None,
    timeout_sec: float = 15.0,
) -> dict[str, Any]:
    url = f"{VAST_API_BASE_URL.rstrip('/')}/{path.lstrip('/')}"
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url=url,
        data=body,
        method=method,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def fetch_vast_instance(instance_id: int, api_key: str) -> VastInstanceInfo:
    """Query Vast.ai REST API for live instance status, $/hr burn rate, GPU util, and SSH endpoint."""
    data = _vast_api_request("GET", f"instances/{int(instance_id)}/", api_key=api_key)
    inst = data.get("instances", data)
    if isinstance(inst, list):
        inst = next((x for x in inst if int(x.get("id", -1)) == int(instance_id)), {})
    if not isinstance(inst, dict):
        inst = {}

    def _opt_float(val: Any) -> float | None:
        with contextlib.suppress(TypeError, ValueError):
            return float(val) if val is not None else None
        return None

    def _opt_int(val: Any) -> int | None:
        with contextlib.suppress(TypeError, ValueError):
            return int(val) if val is not None else None
        return None

    status = str(inst.get("actual_status") or inst.get("cur_state") or "unknown").lower()
    return VastInstanceInfo(
        instance_id=int(instance_id),
        status=status,
        dph_total=_opt_float(inst.get("dph_total")),
        gpu_util=_opt_float(inst.get("gpu_util")),
        disk_space_gb=_opt_float(inst.get("disk_space")),
        ssh_host=str(inst["ssh_host"]) if inst.get("ssh_host") else None,
        ssh_port=_opt_int(inst.get("ssh_port")),
    )


def stop_vast_instance(instance_id: int, api_key: str) -> bool:
    """Safely STOP (never destroy) a Vast.ai instance so GPU billing halts while disk is preserved."""
    _vast_api_request(
        "PUT",
        f"instances/{int(instance_id)}/",
        api_key=api_key,
        payload={"state": "stopped"},
    )
    logger.info("Sent STOP request to Vast.ai instance %d (disk preserved).", int(instance_id))
    return True


def maybe_auto_stop_vast_instance(
    settings: EnvSettings | None = None,
    enabled_override: bool | None = None,
) -> bool:
    """Stop the active Vast.ai instance if `VAST_AUTO_STOP` (or override) + credentials are set."""
    cfg = settings or EnvSettings()
    should_stop = cfg.vast_auto_stop if enabled_override is None else bool(enabled_override)
    if not should_stop:
        return False
    if not cfg.vast_api_key or cfg.vast_instance_id is None:
        logger.warning(
            "VAST_AUTO_STOP requested, but VAST_API_KEY or VAST_INSTANCE_ID/CONTAINER_ID is missing."
        )
        return False
    try:
        return stop_vast_instance(cfg.vast_instance_id, cfg.vast_api_key)
    except Exception as exc:
        logger.error("Failed to auto-stop Vast.ai instance %s: %s", cfg.vast_instance_id, exc)
        return False


_REMOTE_PROBE_SNIPPET = """
import glob, json, os, re, shutil, subprocess, time
root = os.path.expanduser(os.environ.get("RLVR_WATCH_DIR", "."))
runs_dir = os.path.join(root, "runs")
out = {"done_runs": 0, "total_runs": 0}
try:
    out["disk_free_gb"] = round(shutil.disk_usage(root if os.path.exists(root) else "/").free / (1024**3), 1)
except Exception:
    pass
try:
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True, timeout=5
    ).strip().splitlines()
    if smi:
        vals = [[float(x.strip()) for x in line.split(",")] for line in smi if line.strip()]
        out["gpu_util"] = round(sum(v[0] for v in vals) / len(vals), 1)
        out["gpu_mem_used_gb"] = round(sum(v[1] for v in vals) / 1024.0, 1)
        out["gpu_mem_total_gb"] = round(sum(v[2] for v in vals) / 1024.0, 1)
except Exception:
    pass
if os.path.isdir(runs_dir):
    newest = None
    for entry in sorted(os.listdir(runs_dir)):
        rdir = os.path.join(runs_dir, entry)
        tlog = os.path.join(rdir, "train.log")
        done = os.path.exists(os.path.join(rdir, "DONE"))
        if os.path.isdir(rdir) and (os.path.exists(tlog) or done):
            out["total_runs"] += 1
            if done:
                out["done_runs"] += 1
            elif os.path.exists(tlog):
                mtime = os.path.getmtime(tlog)
                if newest is None or mtime > newest[0]:
                    newest = (mtime, entry, tlog)
    if newest is not None:
        mtime, entry, tlog = newest
        out["active_run"] = entry
        out["log_age_sec"] = round(max(0.0, time.time() - mtime), 1)
        size = os.path.getsize(tlog)
        with open(tlog, "rb") as fh:
            fh.seek(max(0, size - 16384))
            tail_txt = fh.read().decode("utf-8", errors="replace")
        steps = re.findall(r"(?:global_step|step)\\s*[:=]\\s*(\\d+)", tail_txt, flags=re.I)
        if steps:
            out["latest_step"] = int(steps[-1])
import sys
sys.stdout.write(json.dumps(out) + "\\n")
""".strip()


def probe_remote_ssh(
    ssh_target: str,
    port: int = 22,
    remote_dir: str = "/workspace/rlvr-analysis",
    timeout_sec: int = 12,
) -> RemoteRunSnapshot:
    """Probe GPU utilization, free disk, and active `train.log` progress over SSH."""
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={timeout_sec}",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-p",
        str(int(port)),
        ssh_target,
        f"RLVR_WATCH_DIR={remote_dir} python3 -c {json.dumps(_REMOTE_PROBE_SNIPPET)}",
    ]
    try:
        raw = subprocess.check_output(
            cmd,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_sec + 5,
        ).strip()
        lines = [ln for ln in raw.splitlines() if ln.strip().startswith("{")]
        payload = json.loads(lines[-1]) if lines else {}
        return RemoteRunSnapshot(
            ok=True,
            gpu_util=payload.get("gpu_util"),
            gpu_mem_used_gb=payload.get("gpu_mem_used_gb"),
            gpu_mem_total_gb=payload.get("gpu_mem_total_gb"),
            disk_free_gb=payload.get("disk_free_gb"),
            active_run=payload.get("active_run"),
            latest_step=payload.get("latest_step"),
            log_age_sec=payload.get("log_age_sec"),
            done_runs=int(payload.get("done_runs", 0)),
            total_runs=int(payload.get("total_runs", 0)),
        )
    except Exception as exc:
        return RemoteRunSnapshot(ok=False, error=str(exc).strip()[:240])


def evaluate_watch_health(
    *,
    vast_info: VastInstanceInfo | None,
    ssh_snap: RemoteRunSnapshot | None,
    stall_minutes: float = 20.0,
    consecutive_idle_checks: int = 0,
    idle_checks_threshold: int = 2,
    min_disk_gb: float = 20.0,
    expected_runs: int = 0,
) -> list[WatchAlert]:
    """Evaluate Vast API + SSH telemetry and return any actionable health/cost alerts."""
    alerts: list[WatchAlert] = []

    if vast_info is not None and vast_info.status not in ("running", "loading"):
        alerts.append(
            WatchAlert(
                WatchAlertKind.INSTANCE_DOWN,
                f"Vast.ai instance {vast_info.instance_id} status is '{vast_info.status}' (not running).",
            )
        )

    if ssh_snap is not None:
        if not ssh_snap.ok:
            alerts.append(
                WatchAlert(
                    WatchAlertKind.SSH_UNREACHABLE,
                    f"SSH probe failed: {ssh_snap.error}",
                )
            )
        else:
            if (
                ssh_snap.active_run is not None
                and ssh_snap.log_age_sec is not None
                and ssh_snap.log_age_sec > stall_minutes * 60.0
            ):
                alerts.append(
                    WatchAlert(
                        WatchAlertKind.JOB_STALLED,
                        f"Run '{ssh_snap.active_run}' train.log stalled for "
                        f"{ssh_snap.log_age_sec / 60.0:.1f} min (> {stall_minutes:.0f} min).",
                    )
                )
            if ssh_snap.disk_free_gb is not None and ssh_snap.disk_free_gb < min_disk_gb:
                alerts.append(
                    WatchAlert(
                        WatchAlertKind.LOW_DISK,
                        f"Low remote disk space: {ssh_snap.disk_free_gb:.1f} GB free (< {min_disk_gb:.0f} GB).",
                    )
                )
            if expected_runs > 0 and ssh_snap.done_runs >= expected_runs:
                alerts.append(
                    WatchAlert(
                        WatchAlertKind.ALL_DONE,
                        f"All {ssh_snap.done_runs}/{expected_runs} target run(s) have completed (DONE).",
                    )
                )

    is_running = vast_info is None or vast_info.status == "running"
    if is_running and consecutive_idle_checks >= idle_checks_threshold:
        dph_note = (
            f" at ${vast_info.dph_total:.2f}/hr"
            if (vast_info and vast_info.dph_total is not None)
            else ""
        )
        alerts.append(
            WatchAlert(
                WatchAlertKind.IDLE_GPU_BURN,
                f"GPU utilization < 5% for {consecutive_idle_checks} consecutive checks{dph_note}!",
            )
        )

    return alerts


def _notify_local_desktop(title: str, message: str) -> None:
    """Emit terminal bell plus best-effort native macOS/Linux notification if available."""
    sys.stderr.write("\a")
    sys.stderr.flush()
    if shutil.which("notify-send"):
        subprocess.run(["notify-send", title, message], check=False, capture_output=True)
    elif shutil.which("osascript"):
        escaped = message.replace('"', "'")
        subprocess.run(
            ["osascript", "-e", f'display notification "{escaped}" with title "{title}"'],
            check=False,
            capture_output=True,
        )


def watch_vast_instance(
    *,
    instance_id: int | None = None,
    ssh_target: str | None = None,
    ssh_port: int = 22,
    remote_dir: str = "/workspace/rlvr-analysis",
    interval_sec: int = 60,
    stall_minutes: float = 20.0,
    expected_runs: int = 0,
    auto_stop_on_done: bool = False,
    once: bool = False,
    settings: EnvSettings | None = None,
) -> int:
    """Poll Vast.ai API and/or SSH from a local machine, alerting on downtime, hangs, or idle burn."""
    cfg = settings or EnvSettings()
    eff_id = instance_id if instance_id is not None else cfg.vast_instance_id
    if eff_id is None and not ssh_target:
        raise ValueError(
            "Provide `--instance-id` (or `VAST_INSTANCE_ID` in .env) and/or `--ssh user@host`."
        )

    consecutive_idle = 0
    while True:
        vast_info: VastInstanceInfo | None = None
        if eff_id is not None and cfg.vast_api_key:
            try:
                vast_info = fetch_vast_instance(eff_id, cfg.vast_api_key)
            except Exception as exc:
                logger.warning("Vast.ai API poll failed for instance %s: %s", eff_id, exc)

        eff_ssh = ssh_target
        eff_port = ssh_port
        if not eff_ssh and vast_info and vast_info.ssh_host and vast_info.ssh_port:
            eff_ssh = f"root@{vast_info.ssh_host}"
            eff_port = vast_info.ssh_port

        ssh_snap = (
            probe_remote_ssh(eff_ssh, port=eff_port, remote_dir=remote_dir) if eff_ssh else None
        )

        gpu_u = (
            ssh_snap.gpu_util
            if (ssh_snap and ssh_snap.gpu_util is not None)
            else (vast_info.gpu_util if vast_info else None)
        )
        if gpu_u is not None and gpu_u < 5.0:
            consecutive_idle += 1
        else:
            consecutive_idle = 0

        parts: list[str] = []
        if vast_info is not None:
            rate = f" (${vast_info.dph_total:.2f}/hr)" if vast_info.dph_total is not None else ""
            parts.append(f"id={vast_info.instance_id} status={vast_info.status}{rate}")
        if gpu_u is not None:
            vram = (
                f" ({ssh_snap.gpu_mem_used_gb:.1f}/{ssh_snap.gpu_mem_total_gb:.1f} GB)"
                if (ssh_snap and ssh_snap.gpu_mem_used_gb is not None and ssh_snap.gpu_mem_total_gb)
                else ""
            )
            parts.append(f"gpu={gpu_u:.0f}%{vram}")
        if ssh_snap is not None and ssh_snap.ok:
            if ssh_snap.active_run:
                step_s = f" step={ssh_snap.latest_step}" if ssh_snap.latest_step is not None else ""
                age_s = (
                    f" (age={ssh_snap.log_age_sec:.0f}s)"
                    if ssh_snap.log_age_sec is not None
                    else ""
                )
                parts.append(f"active={ssh_snap.active_run}{step_s}{age_s}")
            parts.append(f"done={ssh_snap.done_runs}/{ssh_snap.total_runs}")
            if ssh_snap.disk_free_gb is not None:
                parts.append(f"disk_free={ssh_snap.disk_free_gb:.0f}GB")
        logger.info("[watch] %s", " | ".join(parts) if parts else "probed")

        alerts = evaluate_watch_health(
            vast_info=vast_info,
            ssh_snap=ssh_snap,
            stall_minutes=stall_minutes,
            consecutive_idle_checks=consecutive_idle,
            expected_runs=expected_runs,
        )
        for alert in alerts:
            logger.warning("[ALERT:%s] %s", alert.kind, alert.message)
            _notify_local_desktop(f"rlvr-analysis: {alert.kind}", alert.message)
            if (
                alert.kind is WatchAlertKind.ALL_DONE
                and auto_stop_on_done
                and eff_id is not None
                and cfg.vast_api_key
            ):
                stop_vast_instance(eff_id, cfg.vast_api_key)
                return 0

        if once:
            return 1 if any(a.kind is not WatchAlertKind.ALL_DONE for a in alerts) else 0

        time.sleep(max(5, int(interval_sec)))
