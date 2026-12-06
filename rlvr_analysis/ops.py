"""Vast.ai instance lifecycle (search, create, bootstrap, remote tmux jobs, safe auto-stop) and watcher."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from string import Template
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from rlvr_analysis.config import EnvSettings, get_logger
from rlvr_analysis.constants import (
    AUTO_STOP_HOLD_RELPATH,
    DEFAULT_REMOTE_DIR,
    DEFAULT_SSH_PORT,
    DONE_FILENAME,
    IDLE_GPU_UTIL_PCT,
    LOG_STEP_PATTERN,
    RUNS_DIRNAME,
    TEXT_ENCODING,
    TRAIN_LOG_FILENAME,
    VAST_API_BASE_URL,
    VAST_DEFAULT_BRANCH,
    VAST_DEFAULT_IMAGE,
    VAST_DEFAULT_LABEL,
    VAST_DEFAULT_REPO_URL,
    VAST_REMOTE_CACHE_ROOT,
    VAST_RUNTYPE_SSH,
    VAST_SSH_USER,
    EnvVar,
    VastInstanceStatus,
    VastPreset,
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
    intended_status: NonEmptyStr = None
    gpu_name: NonEmptyStr = None
    num_gpus: LenientInt = None
    label: NonEmptyStr = None
    image: NonEmptyStr = Field(default=None, validation_alias="image_uuid")
    dph_total: LenientFloat = None
    gpu_util: LenientFloat = None
    disk_space_gb: LenientFloat = Field(default=None, validation_alias="disk_space")
    ssh_host: NonEmptyStr = None
    ssh_port: LenientInt = None

    @classmethod
    def from_api(cls, instance_id: int, payload: dict[str, Any]) -> VastInstanceInfo:
        status = payload.get("actual_status") or payload.get("cur_state")
        intended = payload.get("intended_status")
        return cls.model_validate(
            {
                **payload,
                "instance_id": int(instance_id),
                "status": str(status or VastInstanceStatus.UNKNOWN).lower(),
                "intended_status": str(intended).lower() if intended else None,
            }
        )

    @property
    def is_healthy(self) -> bool:
        return self.status in _HEALTHY_STATUSES

    @property
    def is_running(self) -> bool:
        return self.status == VastInstanceStatus.RUNNING

    @property
    def ssh_target(self) -> str | None:
        return f"{VAST_SSH_USER}@{self.ssh_host}" if self.ssh_host else None


class VastOfferSpec(_OpsModel):
    """Search & provisioning filter criteria for Vast.ai GPU offers."""

    num_gpus: int = 1
    gpu_names: tuple[str, ...] = ()
    min_vram_gb: float = 22.0
    min_disk_gb: int = 80
    max_dph: float | None = None
    min_inet_down: float = 200.0
    min_reliability: float = 0.95
    min_cuda: float = 12.1
    verified_only: bool = True
    image: str = VAST_DEFAULT_IMAGE


class VastOffer(_OpsModel):
    """One rentable Vast.ai marketplace offer parsed from `/api/v0/bundles/`."""

    offer_id: int = Field(validation_alias="id")
    gpu_name: NonEmptyStr = None
    num_gpus: LenientInt = None
    gpu_ram_mb: LenientFloat = Field(default=None, validation_alias="gpu_ram")
    dph_total: LenientFloat = None
    disk_space_gb: LenientFloat = Field(default=None, validation_alias="disk_space")
    inet_down: LenientFloat = None
    reliability: LenientFloat = Field(default=None, validation_alias="reliability2")
    cuda_max_good: LenientFloat = None
    geolocation: NonEmptyStr = None

    @property
    def vram_gb(self) -> float | None:
        return round(self.gpu_ram_mb / 1024.0, 1) if self.gpu_ram_mb is not None else None


VAST_PRESETS: dict[VastPreset, VastOfferSpec] = {
    VastPreset.DRYRUN: VastOfferSpec(
        num_gpus=1,
        gpu_names=(
            "RTX 3090",
            "RTX 4090",
            "L4",
            "A10G",
            "RTX A5000",
            "RTX 4000 Ada",
        ),
        min_vram_gb=22.0,
        min_disk_gb=80,
        max_dph=0.60,
        min_inet_down=200.0,
        min_reliability=0.95,
        min_cuda=12.1,
    ),
    VastPreset.H100_1GPU: VastOfferSpec(
        num_gpus=1,
        gpu_names=("H100 SXM",),
        min_vram_gb=78.0,
        min_disk_gb=180,
        max_dph=3.50,
        min_inet_down=300.0,
        min_reliability=0.95,
        min_cuda=12.1,
    ),
    VastPreset.H100_2GPU: VastOfferSpec(
        num_gpus=2,
        gpu_names=("H100 SXM",),
        min_vram_gb=78.0,
        min_disk_gb=200,
        max_dph=7.50,
        min_inet_down=300.0,
        min_reliability=0.95,
        min_cuda=12.1,
    ),
    VastPreset.H100_4GPU: VastOfferSpec(
        num_gpus=4,
        gpu_names=("H100 SXM",),
        min_vram_gb=78.0,
        min_disk_gb=250,
        max_dph=14.00,
        min_inet_down=300.0,
        min_reliability=0.98,
        min_cuda=12.1,
    ),
}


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


def active_auto_stop_hold_pid(hold_path: Path | None = None) -> int | None:
    """Return an active queued-job PID holding Vast.ai auto-stop, or `None` if absent/stale."""
    path = hold_path or AUTO_STOP_HOLD_RELPATH
    if not path.is_file():
        return None
    try:
        pid = int(path.read_text(encoding=TEXT_ENCODING).strip())
    except (OSError, ValueError):
        return None
    if pid <= 0 or pid == os.getpid():
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        return pid
    return pid


def maybe_auto_stop_vast_instance(
    settings: EnvSettings | None = None,
    enabled_override: bool | None = None,
    hold_path: Path | None = None,
) -> bool:
    """Stop the active Vast.ai instance if `VAST_AUTO_STOP` (or override) + credentials are set."""
    cfg = settings or EnvSettings()
    should_stop = cfg.vast_auto_stop if enabled_override is None else bool(enabled_override)
    if not should_stop:
        return False
    holder_pid = active_auto_stop_hold_pid(hold_path=hold_path)
    if holder_pid is not None:
        logger.info(
            "Deferring Vast.ai auto-stop: queued pipeline PID %d is still active (%s).",
            holder_pid,
            hold_path or AUTO_STOP_HOLD_RELPATH,
        )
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


def normalize_gpu_name(name: str) -> str:
    """Normalize Vast.ai GPU names (`RTX_4090` -> `RTX 4090`) to REST API format."""
    return " ".join(name.replace("_", " ").split())


def build_vast_search_query(spec: VastOfferSpec, *, limit: int = 10) -> dict[str, Any]:
    """Translate a `VastOfferSpec` into the JSON payload for `POST /api/v0/bundles/`."""
    query: dict[str, Any] = {
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "num_gpus": {"eq": int(spec.num_gpus)},
        "gpu_ram": {"gte": round(spec.min_vram_gb * 1024)},
        "disk_space": {"gte": int(spec.min_disk_gb)},
        "allocated_storage": int(spec.min_disk_gb),
        "inet_down": {"gte": float(spec.min_inet_down)},
        "reliability2": {"gte": float(spec.min_reliability)},
        "cuda_max_good": {"gte": float(spec.min_cuda)},
        "order": [["dph_total", "asc"]],
        "limit": max(1, int(limit)),
        "type": "ondemand",
    }
    if spec.verified_only:
        query["verified"] = {"eq": True}
    if spec.gpu_names:
        normalized = [normalize_gpu_name(g) for g in spec.gpu_names]
        query["gpu_name"] = {"eq": normalized[0]} if len(normalized) == 1 else {"in": normalized}
    if spec.max_dph is not None:
        query["dph_total"] = {"lte": float(spec.max_dph)}
    return query


def search_vast_offers(
    spec: VastOfferSpec,
    api_key: str,
    *,
    limit: int = 10,
) -> list[VastOffer]:
    """Query Vast.ai marketplace for rentable GPU offers matching `spec`, cheapest first."""
    payload = build_vast_search_query(spec, limit=limit)
    data = _vast_api_request("POST", "bundles/", api_key=api_key, payload=payload)
    raw_offers = data.get("offers", [])
    if not isinstance(raw_offers, list):
        return []
    offers = [VastOffer.model_validate(item) for item in raw_offers if isinstance(item, dict)]
    return sorted(offers, key=lambda o: o.dph_total if o.dph_total is not None else float("inf"))


def list_vast_instances(api_key: str) -> list[VastInstanceInfo]:
    """List all Vast.ai instances belonging to this account."""
    data = _vast_api_request("GET", "instances/", api_key=api_key)
    raw = data.get("instances", [])
    if not isinstance(raw, list):
        return []
    out: list[VastInstanceInfo] = []
    for item in raw:
        if isinstance(item, dict) and item.get("id") is not None:
            out.append(VastInstanceInfo.from_api(int(item["id"]), item))
    return sorted(out, key=lambda i: i.instance_id)


def build_vast_create_payload(
    *,
    image: str = VAST_DEFAULT_IMAGE,
    disk_gb: int = 80,
    label: str = VAST_DEFAULT_LABEL,
) -> dict[str, Any]:
    """Build the `PUT /api/v0/asks/{offer_id}/` contract-creation payload."""
    return {
        "image": str(image),
        "disk": int(disk_gb),
        "runtype": VAST_RUNTYPE_SSH,
        "label": str(label),
    }


def create_vast_instance(
    offer_id: int,
    api_key: str,
    *,
    image: str = VAST_DEFAULT_IMAGE,
    disk_gb: int = 80,
    label: str = VAST_DEFAULT_LABEL,
) -> int:
    """Rent Vast.ai offer `offer_id` and return the new contract (`instance_id`)."""
    payload = build_vast_create_payload(image=image, disk_gb=disk_gb, label=label)
    data = _vast_api_request("PUT", f"asks/{int(offer_id)}/", api_key=api_key, payload=payload)
    contract_id = data.get("new_contract")
    if contract_id is None:
        raise RuntimeError(f"Vast.ai offer {offer_id} did not return new_contract: {data}")
    logger.info("Created Vast.ai instance %d from offer %d.", int(contract_id), int(offer_id))
    return int(contract_id)


def start_vast_instance(instance_id: int, api_key: str) -> bool:
    """Resume a stopped Vast.ai instance."""
    _vast_api_request(
        "PUT",
        f"instances/{int(instance_id)}/",
        api_key=api_key,
        payload={"state": VastInstanceStatus.RUNNING.value},
    )
    logger.info("Sent START request to Vast.ai instance %d.", int(instance_id))
    return True


def fix_remote_cuda_compat(info: VastInstanceInfo) -> None:
    """Clear regenerated `/etc/ld.so.conf.d/*compat*.conf` shadowing host libcuda after Vast restart."""
    guard_cmd = (
        'if grep -rl "/compat" /etc/ld.so.conf.d/ >/dev/null 2>&1 '
        "&& [ -f /usr/lib/x86_64-linux-gnu/libcuda.so.1 ]; then "
        'if ! python3 -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then '
        "rm -f /etc/ld.so.conf.d/*compat*.conf 2>/dev/null || true; "
        "sed -i '/\\/compat/d' /etc/ld.so.conf.d/*.conf 2>/dev/null || true; "
        "ldconfig || true; "
        "fi; fi"
    )
    subprocess.run([*_ssh_base_args(info), guard_cmd], check=False)


def destroy_vast_instance(instance_id: int, api_key: str) -> bool:
    """Permanently destroy a Vast.ai instance (halts storage billing and deletes disk)."""
    _vast_api_request("DELETE", f"instances/{int(instance_id)}/", api_key=api_key)
    logger.info("Destroyed Vast.ai instance %d.", int(instance_id))
    return True


def ensure_vast_ssh_key(
    api_key: str,
    *,
    pubkey_candidates: tuple[Path, ...] = (
        Path.home() / ".ssh" / "id_ed25519.pub",
        Path.home() / ".ssh" / "id_rsa.pub",
    ),
) -> bool:
    """Ensure the Vast.ai account has at least one SSH public key registered before renting."""
    existing = _vast_api_request("GET", "ssh/", api_key=api_key)
    if isinstance(existing, list) and existing:
        return True
    if isinstance(existing, dict) and existing.get("keys"):
        return True

    for candidate in pubkey_candidates:
        if candidate.exists():
            pubkey = candidate.read_text(encoding=TEXT_ENCODING).strip()
            if pubkey:
                _vast_api_request("POST", "ssh/", api_key=api_key, payload={"ssh_key": pubkey})
                logger.info("Registered local SSH public key %s on Vast.ai account.", candidate)
                return True
    logger.warning("No SSH public key registered on Vast.ai and no local ~/.ssh/id_*.pub found.")
    return False


_ENV_VAST_ID_RE = re.compile(r"^\s*VAST_INSTANCE_ID\s*=")
_ENV_CACHE_ROOT_SET_RE = re.compile(r"^\s*CACHE_ROOT\s*=\s*\S+")
_ENV_CACHE_ROOT_COMMENT_RE = re.compile(r"^\s*#?\s*CACHE_ROOT\s*=")


def render_remote_env_text(
    local_env_text: str,
    *,
    cache_root: str = VAST_REMOTE_CACHE_ROOT,
) -> str:
    """Sanitize a local `.env` for upload to Vast.ai (drop `VAST_INSTANCE_ID`, set `CACHE_ROOT`)."""
    has_active_cache_root = any(
        _ENV_CACHE_ROOT_SET_RE.match(ln) for ln in local_env_text.splitlines()
    )
    rendered: list[str] = []
    cache_written = has_active_cache_root
    for line in local_env_text.splitlines():
        if _ENV_VAST_ID_RE.match(line):
            rendered.append("# VAST_INSTANCE_ID=  # omitted on remote so CONTAINER_ID is used")
            continue
        if not cache_written and _ENV_CACHE_ROOT_COMMENT_RE.match(line):
            rendered.append(f"CACHE_ROOT={cache_root}")
            cache_written = True
            continue
        rendered.append(line)
    if not cache_written:
        rendered.append(f"CACHE_ROOT={cache_root}")
    return "\n".join(rendered) + "\n"


def _require_ssh_endpoint(info: VastInstanceInfo) -> tuple[str, int]:
    if not info.ssh_target or info.ssh_port is None:
        raise RuntimeError(
            f"Vast.ai instance {info.instance_id} (status={info.status}) has no SSH endpoint yet."
        )
    return info.ssh_target, int(info.ssh_port)


def _ssh_base_args(
    info: VastInstanceInfo,
    *,
    batch: bool = True,
    timeout_sec: int = 15,
) -> list[str]:
    target, port = _require_ssh_endpoint(info)
    opts = [
        "ssh",
        "-o",
        f"ConnectTimeout={int(timeout_sec)}",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=4",
    ]
    if batch:
        opts.extend(["-o", "BatchMode=yes"])
    opts.extend(["-p", str(port), target])
    return opts


def wait_for_vast_ssh(
    instance_id: int,
    api_key: str,
    *,
    timeout_sec: float = 600.0,
    poll_interval_sec: float = 10.0,
) -> VastInstanceInfo:
    """Wait until Vast.ai instance `instance_id` is running and responds to SSH."""
    deadline = time.monotonic() + float(timeout_sec)
    last_status = VastInstanceStatus.UNKNOWN.value
    while time.monotonic() <= deadline:
        info = fetch_vast_instance(instance_id, api_key)
        last_status = info.status
        if info.is_running and info.ssh_target and info.ssh_port is not None:
            probe = subprocess.run(
                [*_ssh_base_args(info, batch=True, timeout_sec=10), "echo ready"],
                capture_output=True,
                text=True,
                check=False,
            )
            if probe.returncode == 0 and "ready" in probe.stdout:
                return info
        time.sleep(max(1.0, float(poll_interval_sec)))
    raise TimeoutError(
        f"Timed out after {timeout_sec:.0f}s waiting for Vast.ai instance {instance_id} "
        f"(last status={last_status}) to accept SSH."
    )


def upload_remote_env(
    info: VastInstanceInfo,
    *,
    local_env_path: Path,
    remote_dir: str = DEFAULT_REMOTE_DIR,
) -> None:
    """Upload a remote-sanitized copy of `.env` via `scp` with `0600` permissions."""
    if not local_env_path.exists():
        raise FileNotFoundError(f"Local env file not found: {local_env_path}")
    target, port = _require_ssh_endpoint(info)
    rendered = render_remote_env_text(local_env_path.read_text(encoding=TEXT_ENCODING))

    subprocess.run(
        [*_ssh_base_args(info), f"mkdir -p {shlex.quote(remote_dir)}"],
        check=True,
    )
    fd, tmp_name = tempfile.mkstemp(prefix="rlvr_vast_env_", suffix=".env")
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "w", encoding=TEXT_ENCODING) as fh:
            fh.write(rendered)
        remote_env = f"{remote_dir.rstrip('/')}/.env"
        subprocess.run(
            [
                "scp",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=15",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-P",
                str(port),
                str(tmp_path),
                f"{target}:{remote_env}",
            ],
            check=True,
        )
        subprocess.run(
            [*_ssh_base_args(info), f"chmod 600 {shlex.quote(remote_env)}"],
            check=True,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def sync_local_repo_to_vast(
    info: VastInstanceInfo,
    *,
    remote_dir: str = DEFAULT_REMOTE_DIR,
    ref: str = "HEAD",
) -> None:
    """Push the local git repo to Vast.ai via `git bundle` over `scp` (works for private repos)."""
    target, port = _require_ssh_endpoint(info)
    parent_dir = str(Path(remote_dir).parent)
    q_dir = shlex.quote(remote_dir)
    q_parent = shlex.quote(parent_dir)
    remote_bundle = "/tmp/rlvr_analysis_sync.bundle"
    q_bundle = shlex.quote(remote_bundle)

    with tempfile.TemporaryDirectory(prefix="rlvr_bundle_") as tmp_dir:
        bundle_path = Path(tmp_dir) / "repo.bundle"
        subprocess.run(["git", "bundle", "create", str(bundle_path), ref], check=True)
        subprocess.run(
            [
                "scp",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=15",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-P",
                str(port),
                str(bundle_path),
                f"{target}:{remote_bundle}",
            ],
            check=True,
        )

    unpack = (
        f"set -euo pipefail; mkdir -p {q_parent}; "
        f"if [ -d {q_dir}/.git ]; then "
        f"cd {q_dir} && git fetch {q_bundle} HEAD && git checkout --detach FETCH_HEAD; "
        f"else git clone {q_bundle} {q_dir}; fi; "
        f"rm -f {q_bundle}"
    )
    subprocess.run([*_ssh_base_args(info), unpack], check=True)


def bootstrap_vast_instance(
    info: VastInstanceInfo,
    *,
    repo_url: str = VAST_DEFAULT_REPO_URL,
    branch: str = VAST_DEFAULT_BRANCH,
    remote_dir: str = DEFAULT_REMOTE_DIR,
    local_env_path: Path | None = None,
    sync_local: bool = True,
) -> None:
    """Sync repo to Vast.ai (via local `git bundle` or `git clone`), upload `.env`, and run `setup_vast.sh`."""
    q_dir = shlex.quote(remote_dir)
    if sync_local:
        sync_local_repo_to_vast(info, remote_dir=remote_dir)
    else:
        parent_dir = str(Path(remote_dir).parent)
        q_parent = shlex.quote(parent_dir)
        q_repo = shlex.quote(repo_url)
        q_branch = shlex.quote(branch)
        clone_or_update = (
            f"set -euo pipefail; mkdir -p {q_parent}; "
            f"if [ -d {q_dir}/.git ]; then "
            f"cd {q_dir} && git fetch origin && git checkout {q_branch} && git pull --ff-only origin {q_branch}; "
            f"else git clone --branch {q_branch} {q_repo} {q_dir}; fi"
        )
        subprocess.run([*_ssh_base_args(info), clone_or_update], check=True)

    if local_env_path is not None and local_env_path.exists():
        upload_remote_env(info, local_env_path=local_env_path, remote_dir=remote_dir)

    subprocess.run(
        [*_ssh_base_args(info), f"cd {q_dir} && bash scripts/setup_vast.sh"],
        check=True,
    )


def wrap_remote_command_with_auto_stop(cmd: str, *, instance_id: int | None = None) -> str:
    """Wrap a remote job command so it pushes HF artifacts and stops the Vast instance when done."""
    id_flag = f" --id {int(instance_id)}" if instance_id is not None else ""
    return (
        f"( {cmd} ); rc=$?; "
        "python3 -m rlvr_analysis.cli sync --mode push || true; "
        f"python3 -m rlvr_analysis.cli vast stop{id_flag} || true; "
        "exit $rc"
    )


def launch_remote_tmux_job(
    info: VastInstanceInfo,
    *,
    name: str,
    cmd: str,
    remote_dir: str = DEFAULT_REMOTE_DIR,
    sync_code: bool = False,
    git_pull: bool = False,
    local_env_path: Path | None = None,
    auto_stop: bool = False,
) -> None:
    """Start `cmd` inside a detached remote `tmux` session on Vast.ai via `rlvr tmux`."""
    if sync_code:
        sync_local_repo_to_vast(info, remote_dir=remote_dir)
    if local_env_path is not None and local_env_path.exists():
        upload_remote_env(info, local_env_path=local_env_path, remote_dir=remote_dir)

    q_dir = shlex.quote(remote_dir)
    if git_pull and not sync_code:
        subprocess.run(
            [*_ssh_base_args(info), f"cd {q_dir} && git pull --ff-only"],
            check=True,
        )

    effective_cmd = (
        wrap_remote_command_with_auto_stop(cmd, instance_id=info.instance_id) if auto_stop else cmd
    )
    remote_launch = (
        f"cd {q_dir} && python3 -m rlvr_analysis.cli tmux "
        f"--name {shlex.quote(name)} --cmd {shlex.quote(effective_cmd)}"
    )
    subprocess.run([*_ssh_base_args(info), remote_launch], check=True)


def pull_remote_path(
    info: VastInstanceInfo,
    *,
    remote_path: str,
    local_path: Path,
    remote_dir: str = DEFAULT_REMOTE_DIR,
) -> None:
    """Copy a file or directory down from Vast.ai via `scp -r`."""
    target, port = _require_ssh_endpoint(info)
    full_remote = (
        remote_path
        if remote_path.startswith("/")
        else f"{remote_dir.rstrip('/')}/{remote_path.lstrip('/')}"
    )
    local_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "scp",
            "-r",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-P",
            str(port),
            f"{target}:{full_remote}",
            str(local_path),
        ],
        check=True,
    )


def open_vast_ssh(
    info: VastInstanceInfo,
    *,
    remote_dir: str = DEFAULT_REMOTE_DIR,
) -> int:
    """Open an interactive SSH shell in `remote_dir` on Vast.ai."""
    target, port = _require_ssh_endpoint(info)
    q_dir = shlex.quote(remote_dir)
    proc = subprocess.run(
        [
            "ssh",
            "-t",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-p",
            str(port),
            target,
            f"cd {q_dir} 2>/dev/null || true; exec $SHELL -l",
        ],
        check=False,
    )
    return int(proc.returncode)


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
