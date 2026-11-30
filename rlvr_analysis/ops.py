"""Vast.ai instance lifecycle (API status, safe auto-stop) and external SSH/API job health watcher."""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from string import Template
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from rlvr_analysis.config import EnvSettings, get_logger
from rlvr_analysis.constants import (
    DEFAULT_REMOTE_DIR,
    DEFAULT_SSH_PORT,
    DONE_FILENAME,
    IDLE_GPU_UTIL_PCT,
    LOG_STEP_PATTERN,
    RUNS_DIRNAME,
    TEXT_ENCODING,
    TRAIN_LOG_FILENAME,
    VAST_API_BASE_URL,
    VAST_SSH_USER,
    EnvVar,
    VastInstanceStatus,
    WatchAlertKind,
)

logger = get_logger(__name__)

_HEALTHY_STATUSES = frozenset({VastInstanceStatus.RUNNING.value, VastInstanceStatus.LOADING.value})
_SSH_ERROR_MAX_CHARS = 240
_MIN_POLL_INTERVAL_SEC = 5


def _lenient(cast: type[float] | type[int]) -> BeforeValidator:
    """Coerce with `cast`, mapping missing or unparseable API values to `None`."""

    def _coerce(value: Any) -> float | int | None:
        if value is None:
            return None
        try:
            return cast(value)
        except (TypeError, ValueError):
            return None

    return BeforeValidator(_coerce)


LenientFloat = Annotated[float | None, _lenient(float)]
LenientInt = Annotated[int | None, _lenient(int)]
NonEmptyStr = Annotated[str | None, BeforeValidator(lambda v: str(v) if v else None)]


class _OpsModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)


class VastInstanceInfo(_OpsModel):
    """Live Vast.ai instance state parsed from the REST API (unknown fields ignored)."""

    instance_id: int
    status: str
    dph_total: LenientFloat = None
    gpu_util: LenientFloat = None
    disk_space_gb: LenientFloat = Field(default=None, validation_alias="disk_space")
    ssh_host: NonEmptyStr = None
    ssh_port: LenientInt = None

    @classmethod
    def from_api(cls, instance_id: int, payload: dict[str, Any]) -> VastInstanceInfo:
        status = payload.get("actual_status") or payload.get("cur_state")
        return cls.model_validate(
            {
                **payload,
                "instance_id": int(instance_id),
                "status": str(status or VastInstanceStatus.UNKNOWN).lower(),
            }
        )

    @property
    def is_healthy(self) -> bool:
        return self.status in _HEALTHY_STATUSES

    @property
    def is_running(self) -> bool:
        return self.status == VastInstanceStatus.RUNNING


class RemoteRunSnapshot(_OpsModel):
    """GPU / disk / training-progress probe of a remote host (the JSON emitted over SSH)."""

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
    done_run_names: tuple[str, ...] = ()


class WatchAlert(_OpsModel):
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
    body = json.dumps(payload).encode(TEXT_ENCODING) if payload is not None else None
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
        raw = resp.read().decode(TEXT_ENCODING)
        return json.loads(raw) if raw.strip() else {}


def fetch_vast_instance(instance_id: int, api_key: str) -> VastInstanceInfo:
    """Query Vast.ai REST API for live instance status, $/hr burn rate, GPU util, and SSH endpoint."""
    data = _vast_api_request("GET", f"instances/{int(instance_id)}/", api_key=api_key)
    inst = data.get("instances", data)
    if isinstance(inst, list):
        inst = next((x for x in inst if int(x.get("id", -1)) == int(instance_id)), {})
    if not isinstance(inst, dict):
        inst = {}

    return VastInstanceInfo.from_api(instance_id, inst)


def stop_vast_instance(instance_id: int, api_key: str) -> bool:
    """Safely STOP (never destroy) a Vast.ai instance so GPU billing halts while disk is preserved."""
    _vast_api_request(
        "PUT",
        f"instances/{int(instance_id)}/",
        api_key=api_key,
        payload={"state": VastInstanceStatus.STOPPED.value},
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
    api_key = cfg.vast_api_key_value
    if not api_key or cfg.vast_instance_id is None:
        logger.warning(
            "VAST_AUTO_STOP requested, but VAST_API_KEY or VAST_INSTANCE_ID/CONTAINER_ID is missing."
        )
        return False
    try:
        return stop_vast_instance(cfg.vast_instance_id, api_key)
    except Exception as exc:
        logger.error("Failed to auto-stop Vast.ai instance %s: %s", cfg.vast_instance_id, exc)
        return False


# Runs on the remote host with only the stdlib; `$placeholders` are filled from the constants
# that define the local artifact layout, so the probe can never drift from `RunPaths`.
_REMOTE_PROBE_TEMPLATE = Template(
    """
import glob, json, os, re, shutil, subprocess, time
root = os.path.expanduser(os.environ.get($watch_dir_env, "."))
runs_dir = os.path.join(root, $runs_dirname)
out = {"done_runs": 0, "total_runs": 0, "done_run_names": []}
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
        tlog = os.path.join(rdir, $train_log_filename)
        cfg_file = os.path.join(rdir, "config_resolved.yaml")
        done = os.path.exists(os.path.join(rdir, $done_filename))
        if os.path.isdir(rdir) and (os.path.exists(tlog) or os.path.exists(cfg_file) or done):
            out["total_runs"] += 1
            if done:
                out["done_runs"] += 1
                out["done_run_names"].append(entry)
            elif os.path.exists(tlog):
                mtime = os.path.getmtime(tlog)
                if newest is None or mtime > newest[0]:
                    newest = (mtime, entry, tlog)
            elif os.path.exists(cfg_file):
                mtime = os.path.getmtime(cfg_file)
                if newest is None or mtime > newest[0]:
                    newest = (mtime, entry, None)
    if newest is not None:
        mtime, entry, tlog = newest
        out["active_run"] = entry
        out["log_age_sec"] = round(max(0.0, time.time() - mtime), 1)
        if tlog is not None:
            size = os.path.getsize(tlog)
            with open(tlog, "rb") as fh:
                fh.seek(max(0, size - 16384))
                tail_txt = fh.read().decode("utf-8", errors="replace")
            steps = re.findall($log_step_pattern, tail_txt, flags=re.I)
            if steps:
                out["latest_step"] = int(steps[-1])
import sys
sys.stdout.write(json.dumps(out) + "\\n")
"""
)
_REMOTE_PROBE_SNIPPET = _REMOTE_PROBE_TEMPLATE.substitute(
    watch_dir_env=repr(EnvVar.RLVR_WATCH_DIR.value),
    runs_dirname=repr(RUNS_DIRNAME),
    train_log_filename=repr(TRAIN_LOG_FILENAME),
    done_filename=repr(DONE_FILENAME),
    log_step_pattern=repr(LOG_STEP_PATTERN),
).strip()


def build_remote_probe_command(remote_dir: str = DEFAULT_REMOTE_DIR) -> str:
    """Shell command (run by the remote login shell) that prints one JSON health snapshot."""
    return (
        f"{EnvVar.RLVR_WATCH_DIR}={shlex.quote(remote_dir)} "
        f"python3 -c {shlex.quote(_REMOTE_PROBE_SNIPPET)}"
    )


def parse_remote_probe_output(raw: str) -> RemoteRunSnapshot:
    """Parse the last JSON line of the probe's stdout (tolerating login-shell banner noise)."""
    lines = [ln for ln in raw.splitlines() if ln.strip().startswith("{")]
    payload = json.loads(lines[-1]) if lines else {}
    return RemoteRunSnapshot.model_validate({**payload, "ok": True})


def probe_remote_ssh(
    ssh_target: str,
    port: int = DEFAULT_SSH_PORT,
    remote_dir: str = DEFAULT_REMOTE_DIR,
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
        build_remote_probe_command(remote_dir),
    ]
    try:
        raw = subprocess.check_output(
            cmd,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_sec + 5,
        ).strip()
        return parse_remote_probe_output(raw)
    except Exception as exc:
        return RemoteRunSnapshot(ok=False, error=str(exc).strip()[:_SSH_ERROR_MAX_CHARS])


def evaluate_watch_health(
    *,
    vast_info: VastInstanceInfo | None,
    ssh_snap: RemoteRunSnapshot | None,
    stall_minutes: float = 20.0,
    consecutive_idle_checks: int = 0,
    idle_checks_threshold: int = 2,
    min_disk_gb: float = 20.0,
    expected_runs: int = 0,
    target_runs: list[str] | tuple[str, ...] | set[str] | None = None,
) -> list[WatchAlert]:
    """Evaluate Vast API + SSH telemetry and return any actionable health/cost alerts."""
    alerts: list[WatchAlert] = []

    def _alert(kind: WatchAlertKind, message: str) -> None:
        alerts.append(WatchAlert(kind=kind, message=message))

    if vast_info is not None and not vast_info.is_healthy:
        _alert(
            WatchAlertKind.INSTANCE_DOWN,
            f"Vast.ai instance {vast_info.instance_id} status is '{vast_info.status}' (not running).",
        )

    if ssh_snap is not None:
        if not ssh_snap.ok:
            _alert(WatchAlertKind.SSH_UNREACHABLE, f"SSH probe failed: {ssh_snap.error}")
        else:
            targets = sorted(set(target_runs)) if target_runs else []
            done_set = set(ssh_snap.done_run_names)
            targets_all_done = bool(targets) and all(r in done_set for r in targets)
            active_run_is_fresh = ssh_snap.active_run is not None and (
                ssh_snap.log_age_sec is None or ssh_snap.log_age_sec <= stall_minutes * 60.0
            )
            if (
                ssh_snap.active_run is not None
                and ssh_snap.log_age_sec is not None
                and ssh_snap.log_age_sec > stall_minutes * 60.0
                and not (targets_all_done and ssh_snap.active_run not in done_set)
            ):
                _alert(
                    WatchAlertKind.JOB_STALLED,
                    f"Run '{ssh_snap.active_run}' {TRAIN_LOG_FILENAME} stalled for "
                    f"{ssh_snap.log_age_sec / 60.0:.1f} min (> {stall_minutes:.0f} min).",
                )
            if ssh_snap.disk_free_gb is not None and ssh_snap.disk_free_gb < min_disk_gb:
                _alert(
                    WatchAlertKind.LOW_DISK,
                    f"Low remote disk space: {ssh_snap.disk_free_gb:.1f} GB free (< {min_disk_gb:.0f} GB).",
                )
            has_unfinished_run = (
                ssh_snap.active_run is not None or ssh_snap.done_runs < ssh_snap.total_runs
            )
            gpu_busy = ssh_snap.gpu_util is not None and ssh_snap.gpu_util >= IDLE_GPU_UTIL_PCT
            if targets:
                # Ignore stale/abandoned non-target run dirs once all explicit target_runs are DONE,
                # GPU is idle, and no other run is freshly active.
                if targets_all_done and not active_run_is_fresh and not gpu_busy:
                    _alert(
                        WatchAlertKind.ALL_DONE,
                        f"All {len(targets)}/{len(targets)} target run(s) have completed ({DONE_FILENAME}).",
                    )
            elif (
                expected_runs > 0
                and not has_unfinished_run
                and not gpu_busy
                and ssh_snap.done_runs >= expected_runs
            ):
                _alert(
                    WatchAlertKind.ALL_DONE,
                    f"All {ssh_snap.done_runs}/{expected_runs} target run(s) have completed ({DONE_FILENAME}).",
                )

    is_running = vast_info is None or vast_info.is_running
    if is_running and consecutive_idle_checks >= idle_checks_threshold:
        dph_note = (
            f" at ${vast_info.dph_total:.2f}/hr"
            if (vast_info and vast_info.dph_total is not None)
            else ""
        )
        _alert(
            WatchAlertKind.IDLE_GPU_BURN,
            f"GPU utilization < {IDLE_GPU_UTIL_PCT:.0f}% for {consecutive_idle_checks} "
            f"consecutive checks{dph_note}!",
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
    ssh_port: int = DEFAULT_SSH_PORT,
    remote_dir: str = DEFAULT_REMOTE_DIR,
    interval_sec: int = 60,
    stall_minutes: float = 20.0,
    expected_runs: int = 0,
    target_runs: list[str] | tuple[str, ...] | None = None,
    auto_stop_on_done: bool = False,
    once: bool = False,
    settings: EnvSettings | None = None,
) -> int:
    """Poll Vast.ai API and/or SSH from a local machine, alerting on downtime, hangs, or idle burn."""
    cfg = settings or EnvSettings()
    api_key = cfg.vast_api_key_value
    eff_id = instance_id if instance_id is not None else cfg.vast_instance_id
    if eff_id is None and not ssh_target:
        raise ValueError(
            "Provide `--instance-id` (or `VAST_INSTANCE_ID` in .env) and/or `--ssh user@host`."
        )

    consecutive_idle = 0
    while True:
        vast_info: VastInstanceInfo | None = None
        if eff_id is not None and api_key:
            try:
                vast_info = fetch_vast_instance(eff_id, api_key)
            except Exception as exc:
                logger.warning("Vast.ai API poll failed for instance %s: %s", eff_id, exc)

        eff_ssh = ssh_target
        eff_port = ssh_port
        if not eff_ssh and vast_info and vast_info.ssh_host and vast_info.ssh_port:
            eff_ssh = f"{VAST_SSH_USER}@{vast_info.ssh_host}"
            eff_port = vast_info.ssh_port

        ssh_snap = (
            probe_remote_ssh(eff_ssh, port=eff_port, remote_dir=remote_dir) if eff_ssh else None
        )

        gpu_u = (
            ssh_snap.gpu_util
            if (ssh_snap and ssh_snap.gpu_util is not None)
            else (vast_info.gpu_util if vast_info else None)
        )
        if gpu_u is not None and gpu_u < IDLE_GPU_UTIL_PCT:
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
            target_runs=target_runs,
        )
        for alert in alerts:
            logger.warning("[ALERT:%s] %s", alert.kind, alert.message)
            _notify_local_desktop(f"rlvr-analysis: {alert.kind}", alert.message)
            if (
                alert.kind is WatchAlertKind.ALL_DONE
                and auto_stop_on_done
                and eff_id is not None
                and api_key
            ):
                stop_vast_instance(eff_id, api_key)
                return 0

        if once:
            return 1 if any(a.kind is not WatchAlertKind.ALL_DONE for a in alerts) else 0

        time.sleep(max(_MIN_POLL_INTERVAL_SEC, int(interval_sec)))
